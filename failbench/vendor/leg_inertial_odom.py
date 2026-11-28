#!/usr/bin/env python3
"""leg_inertial_odom.py -- one leg-inertial odometry for the simulated Go2, built like the real dog's (2026-09-25).

Why: the navigation stack (planner, elevation_grid through TF odom->base_link, the learned models' pose / velocity
history) runs on the dog's own odometry. Until 2026-09-25 the simulators published POSE from drift_odom.DriftOdom
(true increments + an uncalibrated generic drift) and TWIST from leg_odom.LegOdom (leg kinematics): two unrelated
models, pose was not the integral of twist, and /imu/data was the truth. The real Go2 publishes pose and twist from
ONE onboard estimator; per its users /utlidar/robot_odom is the L1 lidar-inertial odometry, and sportmodestate the
proprioceptive one (odom_fix_0925/README.md section 1). This module is such an estimator plus the sensor models that
feed it -- profile("leg_inertial"): body IMU + leg kinematics + force-threshold contacts; profile("leg_inertial_lio"):
the same plus one L1 scan-matching pose fix per lidar frame -- and the simulator only hands it TRUE signals.

    sim side (truth -> measurement)            robot side (measurement -> estimate)
    ImuSensor   body IMU at go2.xml site imu   LegInertialOdom
                L1 IMU under the chin            AttitudeFilter  Mahony: gyro integration, gravity corrects roll /
    LegSensor   encoders + foot force                            pitch (yaw is unobservable -> gyro bias drifts it)
                                                 linear KF       Bledt et al. IROS 2018 (MIT Cheetah 3) / Unitree
                                                                 unitree_guide Estimator: state p, v, 4 foot points;
                                                                 IMU acceleration predicts, stance legs correct.
    LioFixSensor  L1 scan-matching fixes         lio_fix       KF position measurement + attitude pull
    SimOdometry = sensors + estimator + rate dividers; the only class a simulator node talks to.

Contract with the simulator node (all arrays numpy, frames stated):
    odo = sim_odometry(NAV_DEFAULT_PROFILE, seed=0)       (or SimOdometry(OdomConfig(...), seed))
    odo.reset(t, p_w, q_wxyz, joint_pos, index=episode)   every base reset / teleport (odom frame := world pose)
    odo.physics_step(t, p_w, q_wxyz, v_base_w, omega_b)   after EVERY physics step (IMUs / LIO fixes sample)
    odo.control_step(t, joint_pos, joint_vel, foot_force) once per control step, before publishing
    odo.pose() -> p (3,), q_wxyz (4,) ; odo.twist() -> v_b (3,), w_b (3,)   (= /odom, TF odom->base_link)
    odo.body_imu() -> (t, gyro_b, acc_b) latest noisy body IMU sample            (= /imu/data)
    odo.pop_l1_imu() -> list of (t, gyro_s, acc_s) since the last call, L1 frame (= /utlidar/imu, 250 Hz)
Joint arrays are in go2_loc CANONICAL order (4 hips FL FR RL RR, 4 thighs, 4 calves); foot_force (4,) FL FR RL RR
normal forces in N. omega_b is the base angular velocity in the BODY frame, v_base_w the base-origin linear velocity
in the WORLD frame (MuJoCo free joint qvel[3:6] / qvel[0:3]); q_wxyz rotates body -> world (free joint qpos[3:7]).
Take them from qpos / qvel right after mj_step (d.xpos / d.xmat still hold the pre-step kinematics then).

The locomotion policy never sees any of this: it keeps reading the simulator state (hard rule 2026-09-25).

numpy + scipy only (no mujoco, no rclpy): the same file serves MuJoCo, the offline replay (replay()), and the
Gazebo / Isaac / Newton nodes. Every stochastic draw comes from numpy Generators seeded by (seed, reset index, stream), never the global RNG.
Parameter sources and the calibration status of every default: odom_fix_0925/README.md.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve

G = 9.81
GRAV_W = np.array([0.0, 0.0, -G])

# ── Go2 geometry (go2.xml == Unitree go2.urdf) ───────────────────────────────────────────────────────────────────────
LEGS = ("FL", "FR", "RL", "RR")
HIP_POS_B = np.array([[0.1934, 0.0465, 0.0], [0.1934, -0.0465, 0.0],
                      [-0.1934, 0.0465, 0.0], [-0.1934, -0.0465, 0.0]])   # hip (abduction) joint in the base frame
THIGH_Y = np.array([0.0955, -0.0955, 0.0955, -0.0955])                      # thigh joint along the hip body's y
CALF_Z = -0.213                                                              # calf joint below the thigh joint
FOOT_IN_CALF = np.array([-0.002, 0.0, -0.213])                               # foot sphere centre (geom FL/FR/RL/RR)
IMU_POS_B = np.array([-0.02557, 0.0, 0.04232])                               # site "imu" == urdf imu_joint
# Head L1 (Unitree go2.urdf radar_joint): parent base, xyz (0.28945, 0, -0.046825), rpy (0, 2.8782, 0) = mounted
# upside down under the chin. The cloud frame is that joint frame.
L1_POS_B = np.array([0.28945, 0.0, -0.046825])
L1_PITCH = 2.8782
# L1 IMU relative to the lidar: Unitree point_lio_unilidar unilidar.yaml "transform from imu to lidar"
# extrinsic_T (0.007698, 0.014655, -0.00667), extrinsic_R = I  -> the IMU origin sits at -T in the lidar frame.
L1_IMU_IN_LIDAR = -np.array([0.007698, 0.014655, -0.00667])


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


R_B_L1CLOUD = _rot_y(L1_PITCH)
# L1 IMU axes. Two readings exist: (a) the L1 manual -- IMU axes parallel to the point-cloud frame O-XYZ;
# (b) CMU autonomy_stack_go2 transform_everything.py, the code that feeds the Go2's /utlidar/imu to Point-LIO:
# body->utlidar_imu = cloud frame turned 180 deg about its z (gyro mapping (x, -y, -z) then 15.1 deg pitch).
# The calibration file recorded on our dog (point_lio_unilidar/config/imu_calib_data.yaml, 2026-07-08) fits (b)
# to within ~7 / 11 deg and contradicts (a) by ~30 deg (odom_fix_0925/README.md, "L1 IMU frame"), so (b) is the
# default; OdomConfig.l1_imu_convention switches.
L1_IMU_CONVENTIONS = {"cmu_go2": R_B_L1CLOUD @ _rot_z(math.pi), "manual_cloud": R_B_L1CLOUD}


def leg_fk(q12):
    """Foot-sphere centres in the base frame and their joint Jacobians, from the 12 CANONICAL joint angles.

    Returns p (4, 3) and J (4, 3, 3): J[k][:, j] = d p_k / d q_(leg k, joint j), joints (hip, thigh, calf);
    q12 (..., 12) -> p (..., 4, 3), J (..., 4, 3, 3).
    Chain (go2.xml, no body rotations): hip joint about x at HIP_POS_B, thigh joint about y at +THIGH_Y, calf joint
    about y at CALF_Z below it, foot at FOOT_IN_CALF. Checked against mujoco mj_kinematics / mj_jacGeom (test file).
    """
    q = np.asarray(q12, dtype=np.float64)
    q1, q2, q3 = q[..., 0:4], q[..., 4:8], q[..., 8:12]             # (..., 4) each: any leading batch shape
    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c23, s23 = np.cos(q2 + q3), np.sin(q2 + q3)
    fx, fz = FOOT_IN_CALF[0], FOOT_IN_CALF[2]
    # in the hip frame after the abduction rotation is removed (thigh+calf plane): x forward, z down the leg
    kx = CALF_Z * s2 + fx * c23 + fz * s23           # Ry(q2) (c + Ry(q3) f), x
    kz = CALF_Z * c2 - fx * s23 + fz * c23           # z
    ky = THIGH_Y                                     # thigh offset (the foot has no y offset in its calf)
    # rotate (kx, ky, kz) about x by q1
    p = np.empty(q1.shape + (3,))
    p[..., 0] = HIP_POS_B[:, 0] + kx
    p[..., 1] = HIP_POS_B[:, 1] + c1 * ky - s1 * kz
    p[..., 2] = HIP_POS_B[:, 2] + s1 * ky + c1 * kz
    J = np.empty(q1.shape + (3, 3))
    # hip: axis x through the hip joint -> d p = e_x x (p - hip)
    J[..., 0, 0] = 0.0
    J[..., 1, 0] = -(p[..., 2] - HIP_POS_B[:, 2])
    J[..., 2, 0] = p[..., 1] - HIP_POS_B[:, 1]
    # thigh / calf: axis Rx(q1) e_y through the thigh / calf joint
    dkx2 = CALF_Z * c2 - fx * s23 + fz * c23          # d kx / d q2
    dkz2 = -CALF_Z * s2 - fx * c23 - fz * s23         # d kz / d q2
    dkx3 = -fx * s23 + fz * c23                       # d kx / d q3
    dkz3 = -fx * c23 - fz * s23                       # d kz / d q3
    J[..., 0, 1] = dkx2
    J[..., 1, 1] = -s1 * dkz2
    J[..., 2, 1] = c1 * dkz2
    J[..., 0, 2] = dkx3
    J[..., 1, 2] = -s1 * dkz3
    J[..., 2, 2] = c1 * dkz3
    return p, J


def leg_joint_index(k: int):
    return (k, k + 4, k + 8)


_LEG_IDX = np.array([leg_joint_index(k) for k in range(4)])     # (4, 3) canonical indices, leg-major


# ── quaternion helpers (w, x, y, z; body -> world) ───────────────────────────────────────────────────────────────────
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_to_mat_batch(q):
    """(K, 4) w x y z -> (K, 3, 3), the same entries as quat_to_mat."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_exp(rv):
    """Unit quaternion of the rotation vector rv (rad)."""
    a = math.sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
    if a < 1e-12:
        return np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]])
    s = math.sin(0.5 * a) / a
    return np.array([math.cos(0.5 * a), s * rv[0], s * rv[1], s * rv[2]])


def rpy_of(q):
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _small_rot(rv):
    return quat_to_mat(quat_exp(rv))


_clip = np.core.umath.clip        # the ufunc: np.clip's wrapper costs ~5 us per call at 500 Hz


# ── configuration ────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class ImuNoise:
    """One MEMS IMU. Densities are continuous-time (per sqrt(Hz)); the discrete sample sigma is density / sqrt(dt).
    Turn-on terms are drawn once per reset (per episode): bias ~ N(bias_mean, bias_sigma), scale ~ N(0, scale_sigma),
    axis misalignment ~ small rotation N(0, misalign_sigma) per axis on top of misalign_mean_rpy."""
    rate_hz: float = 500.0
    gyro_noise_density: float = math.radians(0.014)       # rad/s/sqrt(Hz)
    gyro_bias_mean: tuple = (0.0, 0.0, 0.0)               # rad/s, sensor axes
    gyro_bias_sigma: float = math.radians(0.1)            # rad/s per axis, left after the boot calibration
    gyro_bias_rw: float = math.radians(2.0) / 3600.0      # rad/s/sqrt(s): bias instability-scale random walk
    gyro_scale_sigma: float = 0.003                       # fraction
    accel_noise_density: float = 175e-6 * G               # m/s^2/sqrt(Hz)
    accel_bias_mean: tuple = (0.0, 0.0, 0.0)              # m/s^2
    accel_bias_sigma: float = 0.02 * G                    # m/s^2 per axis
    accel_bias_rw: float = 40e-6 * G                      # m/s^2/sqrt(s)
    accel_scale_sigma: float = 0.003
    misalign_mean_rpy: tuple = (0.0, 0.0, 0.0)            # rad, fixed sensor-frame rotation (mount error)
    misalign_sigma: float = math.radians(0.3)             # rad per axis, drawn per reset
    gyro_range: float = math.radians(2000.0)              # rad/s saturation
    accel_range: float = 16.0 * G                         # m/s^2 saturation
    # The chip's internal digital low-pass (3 dB cut-off, Hz) on each physics-step value, Butterworth of lpf_order,
    # white noise and bias added BEFORE it (analog front end), the output taken at rate_hz. 0 on both = the pre-filter
    # model: the mean acceleration over the sample interval, noise at the sample rate (configs saved before this
    # field existed load as 0, so their recorded runs replay unchanged). A cut-off at or above the physics Nyquist
    # (250 Hz at dt 2 ms) cannot be represented: the one-step physics average is then the only filter.
    # Defaults (2026-09-25): Bosch BMI088 data sheet BST-BMI088-DS001-13 -- accel ODR 800 Hz, OSR4 -> 80 Hz (table 8),
    # gyro ODR 1000 Hz, bandwidth 116 Hz (register 0x10 = 0x02). Neither Go2 chip is documented; the L1 samples at
    # 1 kHz internally (L1 manual). Among the BMI088 settings at that rate, 80 Hz is the one whose walking spectrum
    # matches the real L1 bag in the 60-125 Hz band (odom_fix_0925/README "IMU spikes"); the body IMU assumes the same.
    accel_lpf_hz: float = 80.0
    gyro_lpf_hz: float = 116.0
    lpf_order: int = 2
    # A compliant mount between the body and the chip (rubber isolator / housing), before the chip: the base-excitation
    # transmissibility of a spring-damper, H(s) = (2 z wn s + wn^2) / (s^2 + 2 z wn s + wn^2), on the specific force
    # and the rate. 0 = rigid (the default). A knob, fitted not sourced: no setting matches both the real bag's spike
    # tail and its spectrum (odom_fix_0925/README "IMU spikes"), so it stays off.
    mount_fn_hz: float = 0.0
    mount_zeta: float = 0.5


def _lpf_str(n: ImuNoise) -> str:
    if not (n.accel_lpf_hz > 0.0 or n.gyro_lpf_hz > 0.0 or n.mount_fn_hz > 0.0):
        return "off"
    return (f"acc {n.accel_lpf_hz:g}/gyro {n.gyro_lpf_hz:g} Hz order {n.lpf_order}"
            + (f" mount {n.mount_fn_hz:g} Hz z {n.mount_zeta:g}" if n.mount_fn_hz > 0.0 else ""))


# Our dog's L1 IMU gyro offset: point_lio_unilidar/config/imu_calib_data.yaml (CMU calibrate_imu, 2026-07-08),
# ang_bias (-0.00454725, -0.00148242, -0.00251132) rad/s in CMU's transformed (body-like) axes = Ry(-15.1 deg) diag(1,
# -1, -1) applied to the raw /utlidar/imu, so raw = diag(1, -1, -1) Ry(15.1 deg) b. transform_everything subtracts
# the file's value on the real dog; the sim part carries the same mean, the day-to-day spread goes into the sigma.
_L1_GYRO_BIAS_CAL = np.array([-0.00454725, -0.00148242, -0.00251132])
L1_GYRO_BIAS_OURDOG = tuple(float(v) for v in np.diag([1.0, -1.0, -1.0]) @ np.array(
    [[math.cos(math.radians(15.1)), 0.0, math.sin(math.radians(15.1))], [0.0, 1.0, 0.0],
     [-math.sin(math.radians(15.1)), 0.0, math.cos(math.radians(15.1))]]) @ _L1_GYRO_BIAS_CAL)


# The residual the calibration leaves (2026-09-25 audit): the public CMU Go2 bag at standstill, after CMU's own
# imu_calib_data.yaml is subtracted, still shows (+0.36, +0.36, -0.06) deg/s (rms 0.30 deg/s per axis) -- calibration
# day-to-day / temperature drift. The turn-on spread around our dog's calibrated offset is therefore 0.3 deg/s per axis
# (was 0.05, 6x below the real residual); RANDOMISATION widens it to 0.09-0.6 deg/s.
L1_GYRO_RESIDUAL_SIGMA = math.radians(0.3)


def l1_imu_default() -> ImuNoise:
    """The head L1's IMU: 250 Hz reports (1 kHz internal, L1 manual); MEMS magnitudes and chip filter as the body IMU
    (chip unknown); gyro offset = our dog's calibration, turn-on spread L1_GYRO_RESIDUAL_SIGMA (0.3 deg/s) around it."""
    return ImuNoise(rate_hz=250.0, gyro_bias_mean=L1_GYRO_BIAS_OURDOG, gyro_bias_sigma=L1_GYRO_RESIDUAL_SIGMA)


@dataclass
class LegNoise:
    """Joint encoders and the foot force sensors the real dog reads (never the simulator's contact flags)."""
    q_sigma: float = 0.001                                # rad, white per control step
    dq_sigma: float = 0.02                                # rad/s, white per control step
    force_sigma: float = 2.0                              # N, white per control step
    force_offset_sigma: float = 2.0                       # N per foot, drawn per reset (uncalibrated zero)


@dataclass
class LioNoise:
    """Lidar-inertial aiding, i.e. what /utlidar/robot_odom is according to its users (odom_fix_0925/README.md,
    "What robot_odom is"): the leg-inertial propagation above plus one scan-matching pose fix per lidar frame.
    The fix = truth + a slowly drifting error + white noise:
        position drift  random walk pos_rw per sqrt(m travelled) (3D) + a per-episode scale error of the travelled
                        displacement (scale_sigma)
        yaw drift       per-episode constant rate ~ N(0, yaw_rate_sigma) + random walk yaw_rw per sqrt(m)
        per-fix noise   fix_pos_sigma (m, each axis), fix_att_sigma (rad, each axis)
    The estimator fuses a fix as a KF position measurement and pulls the attitude a fraction att_gain toward it."""
    enable: bool = False
    rate_hz: float = 15.0                                 # = the L1 frame rate (lidar_profiles l1: 15 Hz, real Go2)
    pos_rw: float = 0.02                                  # m / sqrt(m travelled)
    scale_sigma: float = 0.005                            # fraction of the travelled displacement
    yaw_rate_sigma: float = math.radians(0.5) / 60.0      # rad/s (0.5 deg/min; one Go2 robot_odom soak: 0.47 deg/min)
    yaw_rw: float = math.radians(0.1)                     # rad / sqrt(m travelled)
    fix_pos_sigma: float = 0.01                           # m
    fix_att_sigma: float = math.radians(0.1)              # rad
    att_gain: float = 0.3                                 # fraction of the attitude error removed per fix
    # With fixes the KF also estimates the leg-kinematics velocity bias (body frame, e.g. the rolling-foot
    # under-estimate of ~8 % at 1 m/s); without fixes it is unobservable and the state is frozen at 0.
    leg_bias_p0: float = 0.1                              # m/s prior sigma
    leg_bias_rw: float = 0.01                             # m/s/sqrt(s)


@dataclass
class OdomConfig:
    body_imu: ImuNoise = field(default_factory=ImuNoise)
    l1_imu: ImuNoise = field(default_factory=lambda: l1_imu_default())
    legs: LegNoise = field(default_factory=LegNoise)
    lio: LioNoise = field(default_factory=LioNoise)
    l1_imu_convention: str = "cmu_go2"                    # key of L1_IMU_CONVENTIONS
    # The L1 IMU's real axes relative to that nominal frame, as a rotation in BODY axes (roll, pitch, yaw) deg.
    # Our dog's calibration file (imu_calib_data.yaml, CMU calibrate_imu) gives acc (-1.32, +1.74, -0.28) m/s^2
    # off gravity standing and yaw-rate leakage (x -0.124, y +0.198) while spinning; Rx(11.4) Ry(7.1) predicts
    # (-1.22, +1.94, -0.27) and (-0.124, +0.198): all five numbers from one rotation (CMU's own default file:
    # 0.15 / -0.28 -> ~16 / 9 deg, same signs). README "L1 IMU frame".
    l1_imu_mount_err_rpy_deg: tuple = (11.4, 7.1, 0.0)
    l1_imu_enable: bool = True
    # attitude filter (Mahony). Gravity reference = the specific force minus the centripetal omega x v_b; the error
    # is LINEAR in it (f x v / g) and ungated: on a trotting Go2 a |f|-near-g gate or f/|f| normalisation both keep
    # a biased subset of gait phases and tilt the mean estimate by -2.5 deg with PERFECT sensors (himloco_v2, flat,
    # 1 m/s; linear + ungated: -0.25 deg). odom_fix_0925/README.md "AHRS".
    # initial roll / pitch after a reset (2026-09-25, pointlio_0925): "truth" = the reset pose's attitude (the default:
    # every recorded run replays unchanged); "accel" = the real estimators' boot alignment: yaw (the odom frame
    # definition) from the reset pose, roll / pitch from the body accelerometer averaged over att_init_s at standstill
    # (spawn settle; its turn-on bias gives the real ~1 deg alignment error). The AHRS and the KF start after it.
    att_init: str = "truth"
    att_init_s: float = 0.5
    ahrs_kp: float = 0.2                                  # rad/s per unit error
    ahrs_ki: float = 0.005
    ahrs_gate: float = 10.0                               # |f| - g within gate * g (10 = off)
    ahrs_centripetal: bool = True
    ahrs_linear: bool = True
    # contacts from foot force: trust 0 below f0, 1 above f1 (linear in between)
    contact_f0: float = 5.0                               # N (the threshold LegOdom used since 2026-08)
    contact_f1: float = 20.0                              # N
    # linear KF (Bledt et al. 2018 / Cheetah-Software PositionVelocityEstimator numbers, made rate-independent:
    # Q entries are densities * dt, R entries are densities / dt with the reference rate 500 Hz folded in)
    kf_q_p: float = 0.02 / 20.0                           # m^2/s   position process
    kf_q_v: float = 0.02 * 9.8 / 20.0                     # m^2/s^3 velocity process (accelerometer)
    kf_q_foot: float = 0.002                              # m^2/s   stance foot point
    kf_r_prel: float = 0.001 * 0.002                      # m^2 s   foot position relative to the body
    kf_r_vel: float = 0.1 * 0.002                         # m^2/s   body velocity from one stance leg
    kf_r_zfoot: float = 0.001 * 0.002                     # m^2 s   foot height = 0 (flat-ground pseudo measurement)
    kf_suspect: float = 100.0                             # swing-foot inflation (1 + (1 - trust) * suspect)
    kf_p0: float = 100.0
    foot_height_meas: bool = False                        # flat-ground assumption; off: BARN terrain is not flat
    # The foot is a 2.2 cm sphere that ROLLS during stance: its centre moves by r * omega_foot x n while the
    # contact point stays put. Off (default) = the plain estimator that treats the sphere centre as fixed and
    # under-reads forward speed by ~6-10 % at 1 m/s (the classic leg-odometry scale bias); on = compensated.
    foot_roll_comp: bool = False
    foot_radius: float = 0.022

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        b, l1 = self.body_imu, self.l1_imu
        return (f"leg_inertial_odom: body IMU {b.rate_hz:g} Hz gyro ND {math.degrees(b.gyro_noise_density):.4f} deg/s/rtHz "
                f"bias {math.degrees(b.gyro_bias_sigma):.3f} deg/s (mean {tuple(round(math.degrees(v), 3) for v in b.gyro_bias_mean)}) "
                f"RW {math.degrees(b.gyro_bias_rw) * 3600:.1f} deg/h/rts scale {b.gyro_scale_sigma:.4f}; "
                f"acc ND {b.accel_noise_density / G * 1e6:.0f} ug/rtHz bias {b.accel_bias_sigma / G * 1e3:.1f} mg; "
                f"chip lpf body {_lpf_str(b)} L1 {_lpf_str(l1)}; "
                f"legs q {self.legs.q_sigma} rad dq {self.legs.dq_sigma} rad/s F {self.legs.force_sigma} N; "
                f"contact {self.contact_f0:g}-{self.contact_f1:g} N; AHRS kp {self.ahrs_kp} ki {self.ahrs_ki}; "
                f"KF MIT-LKF foot_z={'on' if self.foot_height_meas else 'off'} "
                f"roll_comp={'on' if self.foot_roll_comp else 'off'}; "
                f"LIO {'on ' + format(self.lio.rate_hz, 'g') + ' Hz rw ' + format(self.lio.pos_rw, 'g') + ' m/rtm yaw ' + format(math.degrees(self.lio.yaw_rate_sigma) * 60, '.2f') + ' deg/min' if self.lio.enable else 'off'}; "
                f"L1 IMU {'on ' + format(l1.rate_hz, 'g') + ' Hz ' + self.l1_imu_convention + ' mount err ' + str(tuple(self.l1_imu_mount_err_rpy_deg)) + ' deg' if self.l1_imu_enable else 'off'}")


def with_overrides(cfg: OdomConfig, overrides: dict) -> OdomConfig:
    """cfg with a (nested) dict of overrides merged in, e.g. {"lio": {"pos_rw": 0.05}, "foot_roll_comp": true}.
    Unknown keys raise (the dataclass constructors reject them) -- never a silent default."""
    d = cfg.to_dict()
    for k, v in overrides.items():
        if isinstance(v, dict):
            if not isinstance(d.get(k), dict):
                raise KeyError(f"odometry override {k!r} is not a section of OdomConfig")
            d[k].update(v)
        else:
            if k not in d:
                raise KeyError(f"odometry override {k!r} is not a field of OdomConfig")
            d[k] = v
    return config_from_dict(d)


def config_from_dict(d: dict) -> OdomConfig:
    """OdomConfig from its to_dict() form. IMU fields absent from an older dict take their LEGACY value (the chip
    low-pass off), not today's default: a recorded run replays with the model it ran."""
    d = dict(d)

    def imu(x):
        x = dict(x)
        x.setdefault("accel_lpf_hz", 0.0)
        x.setdefault("gyro_lpf_hz", 0.0)
        x.setdefault("mount_fn_hz", 0.0)
        return ImuNoise(**x)
    return OdomConfig(body_imu=imu(d.pop("body_imu", {})), l1_imu=imu(d.pop("l1_imu", {})),
                      legs=LegNoise(**d.pop("legs", {})), lio=LioNoise(**d.pop("lio", {})), **d)


# ── sim side: sensors ────────────────────────────────────────────────────────────────────────────────────────────────
class ImuSensor:
    """A strapdown MEMS IMU rigidly mounted at r_b (base frame) with axes R_bs (sensor -> base).

    Truth: gyro = the base angular velocity in sensor axes; accelerometer = specific force at the mount point,
    f = R^T (a_point - g), with a_point finite-differenced from the point's world velocity between two samples
    (= the mean acceleration over the sample interval, what a MEMS part's decimation filter outputs)."""

    def __init__(self, noise: ImuNoise, R_bs: np.ndarray, r_b: np.ndarray, mount_err_b: np.ndarray | None = None):
        self.n = noise
        self.R_bs = np.asarray(R_bs, dtype=np.float64)
        self.mount_err_b = np.eye(3) if mount_err_b is None else np.asarray(mount_err_b, dtype=np.float64)
        self.r_b = np.asarray(r_b, dtype=np.float64)
        self.rng = np.random.default_rng(0)
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator):
        n = self.n
        self.rng = rng
        self.bg = np.asarray(n.gyro_bias_mean, float) + n.gyro_bias_sigma * rng.standard_normal(3)
        self.ba = np.asarray(n.accel_bias_mean, float) + n.accel_bias_sigma * rng.standard_normal(3)
        self.sg = 1.0 + n.gyro_scale_sigma * rng.standard_normal(3)
        self.sa = 1.0 + n.accel_scale_sigma * rng.standard_normal(3)
        mis = _small_rot(np.asarray(n.misalign_mean_rpy, float) + n.misalign_sigma * rng.standard_normal(3))
        self.R_bs_true = self.mount_err_b @ self.R_bs @ mis    # the part's real axes; consumers assume R_bs
        self._M = tuple(float(v) for v in self.R_bs_true.T.ravel())
        self._sg = tuple(float(v) for v in self.sg)
        self._sa = tuple(float(v) for v in self.sa)
        self._bg = [float(v) for v in self.bg]
        self._ba = [float(v) for v in self.ba]
        self.v_prev = None
        self.t_last = None                                    # time of the latest sample (None: none since reset)
        self.forget_motion()
        self._raw = (np.zeros(3), np.array([0.0, 0.0, G]))    # last (omega_b, f_b) at the mount point, base axes
        self._z = rng.standard_normal((4096, 12))             # normals in blocks (one row per physics step)
        self._zi = 0

    def forget_motion(self):
        """Drop the motion history (a reset, or a teleport the sensor must not see as an acceleration): the next
        physics step primes the finite difference and restarts the chip filter at that step's value."""
        self.v_prev = None
        self.row_v = None                                     # chip-filter path: the previous physics step's
        self.row_t = None                                     # mount-point velocity and time
        self.zi_a = self.zi_g = None                          # its filter states (lpf_order, 3)
        self.zm_a = self.zm_g = None                          # the mount's (2, 3)

    @property
    def truth(self):
        """(omega, f) of the latest sample in the sensor's NOMINAL axes, without any error."""
        w, f = self._raw
        return self.R_bs.T @ np.array(w), self.R_bs.T @ np.array(f)

    @property
    def bias(self):
        """Current (gyro, accel) bias, sensor axes."""
        return np.array(self._bg), np.array(self._ba)

    def take_z(self, n: int) -> np.ndarray:
        """The next n rows of this sensor's normal stream (one row per physics step, sampled or not)."""
        out = []
        while n > 0:
            if self._zi >= len(self._z):
                self._z = self.rng.standard_normal((4096, 12))
                self._zi = 0
            k = min(n, len(self._z) - self._zi)
            out.append(self._z[self._zi:self._zi + k])
            self._zi += k
            n -= k
        return out[0] if len(out) == 1 else np.concatenate(out)

    def measure(self, q_wxyz, v_base_w, omega_b, dt):
        """One sample (tests / tools): ImuBatch of one sensor over one step. Returns (gyro_s, acc_s), sensor axes.
        dt <= 0 = the first sample after a reset: no acceleration history, no white noise (it only primes)."""
        b = ImuBatch([self])
        t0 = 0.0 if (self.v_prev is None or dt <= 0.0) else -float(dt)
        b.t_last[0] = np.nan if (self.v_prev is None or dt <= 0.0) else t0
        if b.lpf:                                       # the chip-filter path keeps its own previous physics row
            if dt <= 0.0 or self.row_v is None:
                b.has_row[0] = False
            else:
                b.row_t[0] = -float(dt)
        X = np.concatenate([np.zeros(3), np.asarray(q_wxyz, float), np.asarray(v_base_w, float),
                            np.asarray(omega_b, float)])[None]
        due, dts, g, a = b.run(np.zeros(1), X[None], self.take_z(1)[:, None], period=0.0)
        b.scatter()
        return tuple(g[0, 0]), tuple(a[0, 0])


_BUTTER = {}


def _uniform_step(T, first_dts):
    """The physics step of a block (the chip filter is designed for one rate): all spacings equal to 1 ns."""
    steps = np.concatenate([np.diff(T), np.asarray(first_dts, float)])
    if len(steps) == 0:
        return None
    dtp = float(np.median(steps))
    if np.abs(steps - dtp).max() > 1e-9:
        raise ValueError(f"IMU chip filter: physics steps not uniform ({steps.min():.6g}..{steps.max():.6g} s)")
    return dtp


def _butter_coeffs(fc, order, dtp):
    """Butterworth low-pass (b, a, zi_unit) at the physics step dtp; None = identity (fc <= 0, no step known, or at /
    above the Nyquist of dtp)."""
    if fc <= 0.0 or dtp is None or fc >= 0.5 / dtp * 0.999:
        return None
    key = ("butter", order, fc, round(dtp, 12))
    if key not in _BUTTER:
        from scipy.signal import butter, lfilter_zi
        b, a = butter(order, fc, btype="low", fs=1.0 / dtp)
        _BUTTER[key] = (b, a, lfilter_zi(b, a))
    return _BUTTER[key]


def _mount_coeffs(fn, zeta, dtp):
    """Base-excitation transmissibility of a spring-damper mount, (2 z wn s + wn^2) / (s^2 + 2 z wn s + wn^2),
    bilinear transform prewarped at fn. None = rigid."""
    if fn <= 0.0 or dtp is None or fn >= 0.5 / dtp * 0.999:
        return None
    key = ("mount", fn, zeta, round(dtp, 12))
    if key not in _BUTTER:
        from scipy.signal import bilinear, lfilter_zi
        wn = 2.0 * math.pi * fn
        fs = 1.0 / dtp
        wp = 2.0 * fs * math.tan(wn / (2.0 * fs))                # prewarped
        b, a = bilinear([2.0 * zeta * wp, wp * wp], [1.0, 2.0 * zeta * wp, wp * wp], fs)
        _BUTTER[key] = (b, a, lfilter_zi(b, a))
    return _BUTTER[key]


def _iir(x, zi, start_new, coeffs):
    """x (m, G, 3) through the filter along the rows, state zi (G, order, 3); a sensor starting now (start_new)
    begins in steady state at its first value. coeffs None: identity."""
    if coeffs is None:
        return x, zi
    from scipy.signal import lfilter
    b, a, z0 = coeffs
    zi = zi.copy()
    if start_new.any():
        zi[start_new] = z0[None, :, None] * x[0, start_new][:, None, :]
    y, zf = lfilter(b, a, x, axis=0, zi=np.transpose(zi, (1, 0, 2)))
    return y, np.transpose(zf, (1, 0, 2))


class ImuBatch:
    """K ImuSensors sampled together, vectorised (a dyn_collect worker's dogs; K = 1 in a node). gather in __init__,
    run() over the buffered physics steps, scatter() writes the state back. The arithmetic of one sensor:
      v_point = v_base + R (omega x r);  a = (v_point - v_point_prev) / dt;  f_b = R^T (a - g)
      gyro = (1 + s_g) M omega + b_g + n_g z,  acc = (1 + s_a) M f_b + b_a + n_a z,  M = the part's real axes^T
      b <- b + rw sqrt(dt) z (bias random walk);  n = density / sqrt(dt);  clipped to the range
    A sensor samples when its period has elapsed since its previous sample; its first sample after a reset (no
    velocity history) primes it: f_b = R^T (-g), no white noise, no bias step."""

    def __init__(self, sensors):
        self.sensors = sensors
        self.bg = np.array([s._bg for s in sensors], float)
        self.ba = np.array([s._ba for s in sensors], float)
        self.sg = np.array([s._sg for s in sensors], float)
        self.sa = np.array([s._sa for s in sensors], float)
        self.M = np.array([np.reshape(s._M, (3, 3)) for s in sensors])
        self.r = np.array([s.r_b for s in sensors], float)
        self.has_prev = np.array([s.v_prev is not None for s in sensors])
        self.v_prev = np.array([s.v_prev if s.v_prev is not None else (0.0, 0.0, 0.0) for s in sensors], float)
        self.t_last = np.array([np.nan if s.t_last is None else s.t_last for s in sensors], float)
        self.nd_g = np.array([s.n.gyro_noise_density for s in sensors])[:, None]
        self.nd_a = np.array([s.n.accel_noise_density for s in sensors])[:, None]
        self.rw_g = np.array([s.n.gyro_bias_rw for s in sensors])[:, None]
        self.rw_a = np.array([s.n.accel_bias_rw for s in sensors])[:, None]
        self.rg = np.array([s.n.gyro_range for s in sensors])[:, None]
        self.ra = np.array([s.n.accel_range for s in sensors])[:, None]
        self.sg, self.sa = self.sg[None], self.sa[None]           # broadcast over rows (n, K, 3)
        self.raw_w = self.raw_f = None
        n0 = sensors[0].n
        self.f_acc, self.f_gyro, self.order = float(n0.accel_lpf_hz), float(n0.gyro_lpf_hz), int(n0.lpf_order)
        self.mount = (float(n0.mount_fn_hz), float(n0.mount_zeta))
        self.lpf = self.f_acc > 0.0 or self.f_gyro > 0.0 or self.mount[0] > 0.0
        if self.lpf:
            if any((s.n.accel_lpf_hz, s.n.gyro_lpf_hz, s.n.lpf_order, s.n.mount_fn_hz, s.n.mount_zeta)
                   != (self.f_acc, self.f_gyro, self.order) + self.mount for s in sensors):
                raise ValueError("ImuBatch: sensors with different chip / mount filters")
            self.zm_a = np.array([s.zm_a if s.zm_a is not None else np.zeros((2, 3)) for s in sensors], float)
            self.zm_g = np.array([s.zm_g if s.zm_g is not None else np.zeros((2, 3)) for s in sensors], float)
            self.has_row = np.array([s.row_v is not None for s in sensors])
            self.row_v = np.array([s.row_v if s.row_v is not None else (0.0, 0.0, 0.0) for s in sensors], float)
            self.row_t = np.array([s.row_t if s.row_t is not None else np.nan for s in sensors], float)
            o = self.order
            self.zi_a = np.array([s.zi_a if s.zi_a is not None else np.zeros((o, 3)) for s in sensors], float)
            self.zi_g = np.array([s.zi_g if s.zi_g is not None else np.zeros((o, 3)) for s in sensors], float)
            self.has_zi = np.array([s.zi_a is not None for s in sensors])

    def run(self, T, X, Z, period, active=None):
        """n physics steps at once: T (n,), X (n, K, 13) true p, q (w x y z), v_world, omega_body, Z (n, K, 12)
        normals, active (n, K) bool (None = all). Returns due (n, K), dts (n, K) (0 = priming), gyro (n, K, 3),
        acc (n, K, 3). Only the due pattern and the finite difference walk the rows; the rest is one array pass."""
        if self.lpf:
            return self._run_lpf(T, X, Z, period, active)
        n, K = X.shape[0], X.shape[1]
        qw, qx, qy, qz = X[..., 3], X[..., 4], X[..., 5], X[..., 6]
        r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qz * qw); r02 = 2 * (qx * qz + qy * qw)
        r10 = 2 * (qx * qy + qz * qw); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qx * qw)
        r20 = 2 * (qx * qz - qy * qw); r21 = 2 * (qy * qz + qx * qw); r22 = 1 - 2 * (qx * qx + qy * qy)
        wx, wy, wz = X[..., 10], X[..., 11], X[..., 12]
        rx, ry, rz = self.r[:, 0], self.r[:, 1], self.r[:, 2]
        cx, cy, cz = wy * rz - wz * ry, wz * rx - wx * rz, wx * ry - wy * rx      # omega x r
        vp = np.stack([X[..., 7] + r00 * cx + r01 * cy + r02 * cz, X[..., 8] + r10 * cx + r11 * cy + r12 * cz,
                       X[..., 9] + r20 * cx + r21 * cy + r22 * cz], axis=-1)    # (n, K, 3) mount-point velocity
        due = np.zeros((n, K), bool)
        dts = np.zeros((n, K))
        acc_w = np.zeros((n, K, 3))
        prime = np.zeros((n, K), bool)
        t_last, has_prev, v_prev = self.t_last, self.has_prev, self.v_prev
        for j in range(n):
            first = np.isnan(t_last)
            since = np.where(first, 0.0, T[j] - np.nan_to_num(t_last))
            d_j = first | (since >= period - 1e-9)
            if active is not None:
                d_j &= active[j]
            dt_j = np.where(d_j, since, 0.0)
            p_j = ~has_prev | (dt_j <= 0.0)
            ok = d_j & ~p_j
            acc_w[j] = np.where(ok[:, None], (vp[j] - v_prev) / np.where(ok, dt_j, 1.0)[:, None], 0.0)
            v_prev = np.where(d_j[:, None], vp[j], v_prev)
            has_prev = has_prev | d_j
            t_last = np.where(d_j, T[j], t_last)
            due[j], dts[j], prime[j] = d_j, dt_j, p_j
        self.t_last, self.has_prev, self.v_prev = t_last, has_prev, v_prev
        ax, ay, az = acc_w[..., 0], acc_w[..., 1], acc_w[..., 2] + G             # a - g
        fx = r00 * ax + r10 * ay + r20 * az                                      # f_b = R^T (a - g)
        fy = r01 * ax + r11 * ay + r21 * az
        fz = r02 * ax + r12 * ay + r22 * az
        M = self.M
        ws = np.stack([M[:, i, 0] * wx + M[:, i, 1] * wy + M[:, i, 2] * wz for i in range(3)], axis=-1)
        fs = np.stack([M[:, i, 0] * fx + M[:, i, 1] * fy + M[:, i, 2] * fz for i in range(3)], axis=-1)
        noisy = (due & ~prime)[..., None]
        sq = np.sqrt(dts)[..., None]
        bg = self.bg + np.cumsum(np.where(noisy, self.rw_g * sq * Z[..., 0:3], 0.0), axis=0)   # bias walk, row by row
        ba = self.ba + np.cumsum(np.where(noisy, self.rw_a * sq * Z[..., 3:6], 0.0), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ng = np.where(noisy, self.nd_g / sq, 0.0)
            na = np.where(noisy, self.nd_a / sq, 0.0)
        gyro = np.clip(self.sg * ws + bg + ng * Z[..., 6:9], -self.rg, self.rg)
        acc = np.clip(self.sa * fs + ba + na * Z[..., 9:12], -self.ra, self.ra)
        self.bg, self.ba = bg[-1], ba[-1]
        self.raw_w = X[-1, :, 10:13]
        self.raw_f = np.stack([fx[-1], fy[-1], fz[-1]], axis=-1)
        return due, dts, gyro, acc

    def _schedule(self, T, period, active):
        """The sample pattern alone: due (n, K), dts (n, K) since each one's previous sample (0 = priming)."""
        n, K = len(T), len(self.sensors)
        due = np.zeros((n, K), bool)
        dts = np.zeros((n, K))
        t_last, has_prev = self.t_last, self.has_prev
        for j in range(n):
            first = np.isnan(t_last)
            since = np.where(first, 0.0, T[j] - np.nan_to_num(t_last))
            d_j = first | (since >= period - 1e-9)
            if active is not None:
                d_j &= active[j]
            p_j = ~has_prev | (since <= 0.0)
            dts[j] = np.where(d_j & ~p_j, since, 0.0)
            due[j] = d_j
            has_prev = has_prev | d_j
            t_last = np.where(d_j, T[j], t_last)
        self.t_last, self.has_prev = t_last, has_prev
        return due, dts

    def _run_lpf(self, T, X, Z, period, active):
        """The chip-filter model: every physics step is a raw sample (its own one-step finite difference), noise and
        bias are added there, the Butterworth low-pass (scipy lfilter, all dogs and steps in one call per group of
        dogs sharing a start row) smooths it, and the output is the filtered value at each due step."""
        n, K = X.shape[0], X.shape[1]
        due, dts = self._schedule(T, period, active)
        gyro = np.zeros((n, K, 3))
        acc = np.zeros((n, K, 3))
        s0 = np.zeros(K, dtype=np.int64) if active is None else np.where(active.any(0), np.argmax(active, 0), n)
        for s in np.unique(s0[s0 < n]):
            idx = np.flatnonzero(s0 == s)
            g, a = self._lpf_group(idx, T[s:], X[s:, idx], Z[s:, idx])
            gyro[s:, idx], acc[s:, idx] = g, a
        return due, dts, gyro, acc

    def _lpf_group(self, idx, T, X, Z):
        m, Gn = X.shape[0], X.shape[1]
        qw, qx, qy, qz = X[..., 3], X[..., 4], X[..., 5], X[..., 6]
        r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qz * qw); r02 = 2 * (qx * qz + qy * qw)
        r10 = 2 * (qx * qy + qz * qw); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qx * qw)
        r20 = 2 * (qx * qz - qy * qw); r21 = 2 * (qy * qz + qx * qw); r22 = 1 - 2 * (qx * qx + qy * qy)
        wx, wy, wz = X[..., 10], X[..., 11], X[..., 12]
        r = self.r[idx]
        rx, ry, rz = r[:, 0], r[:, 1], r[:, 2]
        cx, cy, cz = wy * rz - wz * ry, wz * rx - wx * rz, wx * ry - wy * rx
        vp = np.stack([X[..., 7] + r00 * cx + r01 * cy + r02 * cz, X[..., 8] + r10 * cx + r11 * cy + r12 * cz,
                       X[..., 9] + r20 * cx + r21 * cy + r22 * cz], axis=-1)            # (m, G, 3)
        has = self.has_row[idx]
        dt_rows = np.empty((m, Gn))
        dt_rows[0] = np.where(has, T[0] - np.nan_to_num(self.row_t[idx]), 0.0)
        dt_rows[1:] = np.diff(T)[:, None]
        acc_w = np.zeros((m, Gn, 3))
        ok0 = has & (dt_rows[0] > 0.0)
        acc_w[0] = np.where(ok0[:, None], (vp[0] - self.row_v[idx]) / np.where(ok0, dt_rows[0], 1.0)[:, None], 0.0)
        if m > 1:
            acc_w[1:] = np.diff(vp, axis=0) / dt_rows[1:, :, None]
        ax, ay, az = acc_w[..., 0], acc_w[..., 1], acc_w[..., 2] + G
        fx = r00 * ax + r10 * ay + r20 * az                                              # f_b = R^T (a - g)
        fy = r01 * ax + r11 * ay + r21 * az
        fz = r02 * ax + r12 * ay + r22 * az
        M = self.M[idx]
        ws = np.stack([M[:, i, 0] * wx + M[:, i, 1] * wy + M[:, i, 2] * wz for i in range(3)], axis=-1)
        fs = np.stack([M[:, i, 0] * fx + M[:, i, 1] * fy + M[:, i, 2] * fz for i in range(3)], axis=-1)
        dtp = _uniform_step(T, dt_rows[0][has])
        start_new = ~self.has_zi[idx]
        if self.mount[0] > 0.0:                                  # the mount moves the chip, before its front end
            co = _mount_coeffs(self.mount[0], self.mount[1], dtp)
            ws, self.zm_g[idx] = _iir(ws, self.zm_g[idx], start_new, co)
            fs, self.zm_a[idx] = _iir(fs, self.zm_a[idx], start_new, co)
        noisy = (dt_rows > 0.0)[..., None]
        sq = np.sqrt(dt_rows)[..., None]
        bg = self.bg[idx] + np.cumsum(np.where(noisy, self.rw_g[idx] * sq * Z[..., 0:3], 0.0), axis=0)
        ba = self.ba[idx] + np.cumsum(np.where(noisy, self.rw_a[idx] * sq * Z[..., 3:6], 0.0), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ng = np.where(noisy, self.nd_g[idx] / sq, 0.0)
            na = np.where(noisy, self.nd_a[idx] / sq, 0.0)
        xg = self.sg[:, idx] * ws + bg + ng * Z[..., 6:9]
        xa = self.sa[:, idx] * fs + ba + na * Z[..., 9:12]
        yg, self.zi_g[idx] = _iir(xg, self.zi_g[idx], start_new, _butter_coeffs(self.f_gyro, self.order, dtp))
        ya, self.zi_a[idx] = _iir(xa, self.zi_a[idx], start_new, _butter_coeffs(self.f_acc, self.order, dtp))
        self.has_zi[idx] = True
        self.bg[idx], self.ba[idx] = bg[-1], ba[-1]
        self.row_v[idx], self.row_t[idx], self.has_row[idx] = vp[-1], T[-1], True
        if self.raw_w is None:
            self.raw_w, self.raw_f = np.zeros((len(self.sensors), 3)), np.zeros((len(self.sensors), 3))
        self.raw_w[idx] = X[-1, :, 10:13]
        self.raw_f[idx] = np.stack([fx[-1], fy[-1], fz[-1]], axis=-1)
        return (np.clip(yg, -self.rg[idx], self.rg[idx]), np.clip(ya, -self.ra[idx], self.ra[idx]))

    def scatter(self):
        for k, s in enumerate(self.sensors):
            s._bg = self.bg[k].tolist()
            s._ba = self.ba[k].tolist()
            s.v_prev = tuple(self.v_prev[k].tolist()) if self.has_prev[k] else None
            s.t_last = None if np.isnan(self.t_last[k]) else float(self.t_last[k])
            if self.raw_w is not None:
                s._raw = (tuple(self.raw_w[k].tolist()), tuple(self.raw_f[k].tolist()))
            if self.lpf:
                s.row_v = tuple(self.row_v[k].tolist()) if self.has_row[k] else None
                s.row_t = float(self.row_t[k]) if self.has_row[k] else None
                s.zi_a = self.zi_a[k].copy() if self.has_zi[k] else None
                s.zi_g = self.zi_g[k].copy() if self.has_zi[k] else None
                s.zm_a = self.zm_a[k].copy() if self.has_zi[k] else None
                s.zm_g = self.zm_g[k].copy() if self.has_zi[k] else None


class LegSensor:
    def __init__(self, noise: LegNoise):
        self.n = noise
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator):
        self.rng = rng
        self.f_off = self.n.force_offset_sigma * rng.standard_normal(4)

    def measure(self, q, dq, force):
        n = self.n
        z = self.rng.standard_normal(28)
        return (np.asarray(q, float) + n.q_sigma * z[0:12], np.asarray(dq, float) + n.dq_sigma * z[12:24],
                np.asarray(force, float) + self.f_off + n.force_sigma * z[24:28])


class LioFixSensor:
    """Scan-matching pose fixes of an onboard LIO: truth + drift (see LioNoise)."""

    def __init__(self, noise: LioNoise):
        self.n = noise
        self.reset(np.random.default_rng(0), np.zeros(3), 0.0)

    def reset(self, rng: np.random.Generator, p_w, yaw):
        self.rng = rng
        n = self.n
        self.d_p = np.zeros(3)
        self.d_yaw = 0.0
        self.scale = n.scale_sigma * rng.standard_normal()
        self.yaw_rate = n.yaw_rate_sigma * rng.standard_normal()
        self.p_prev = np.asarray(p_w, float).copy()
        self.t_prev = None

    def fix(self, t, p_w, R_wb):
        """Measured (p, R) at time t."""
        n = self.n
        z = self.rng.standard_normal(10)
        dp = np.asarray(p_w, float) - self.p_prev
        ds = float(np.linalg.norm(dp))
        self.p_prev = np.asarray(p_w, float).copy()
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        self.t_prev = t
        self.d_p = self.d_p + self.scale * dp + n.pos_rw * math.sqrt(ds) * z[0:3]
        self.d_yaw += self.yaw_rate * dt + n.yaw_rw * math.sqrt(ds) * z[3]
        p_m = np.asarray(p_w, float) + self.d_p + n.fix_pos_sigma * z[4:7]
        R_m = _rot_z(self.d_yaw) @ R_wb @ _small_rot(n.fix_att_sigma * z[7:10])
        return p_m, R_m


def _log_rot(R):
    """Rotation vector of R (rad)."""
    c = max(-1.0, min(1.0, 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)))
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-9:
        return 0.5 * v
    return v * (a / (2.0 * math.sin(a)))


# ── robot side: the estimator ────────────────────────────────────────────────────────────────────────────────────────
class LegInertialOdom:
    """What the dog computes from its sensors: attitude (Mahony) + linear KF on p, v, the four foot points and (LIO
    only) the leg-velocity bias b_v: state [p (3), v (3), foot points (12), b_v (3)], leg velocity measures v + R b_v.

    The body IMU is at IMU_POS_B with base-aligned axes; the KF tracks the BASE ORIGIN (the frame /odom reports):
    the accelerometer is moved to it with the centripetal term omega x (omega x r) (angular acceleration ignored)."""

    NX = 21

    def __init__(self, cfg: OdomConfig):
        self.cfg = cfg
        # equal configurations batch together in legs_batch (each dog builds its own, equal, OdomConfig object)
        import json
        self.cfg_key = json.dumps(cfg.to_dict(), sort_keys=True)
        n = self.NX
        H = np.zeros((28, n))
        for i in range(4):
            H[3 * i:3 * i + 3, 0:3] = -np.eye(3)                     # p_rel_i = p_foot_i - p
            H[3 * i:3 * i + 3, 6 + 3 * i:9 + 3 * i] = np.eye(3)
            H[12 + 3 * i:15 + 3 * i, 3:6] = np.eye(3)                # v measured by stance leg i
            H[24 + i, 8 + 3 * i] = 1.0                               # foot height
        self.H_all = H
        self.H = H if cfg.foot_height_meas else H[:24]
        self._Hw = H.copy()                        # work copy: the velocity rows get R in the b_v columns
        self._y, self._rd, self._qd = np.empty(28), np.empty(28), np.empty(n)
        self._di_x = np.diag_indices(n)
        self._di_m = {24: np.diag_indices(24), 28: np.diag_indices(28)}
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.reset(np.zeros(3), self.q, np.zeros(12))

    def reset(self, p_w, q_wxyz, joint_pos):
        """Align with the given pose (the odom frame starts on the true spawn pose, as the nav batch assumes)."""
        q = np.asarray(q_wxyz, dtype=np.float64)
        q = q / np.linalg.norm(q)
        if self.cfg.att_init == "accel":        # keep the yaw, roll / pitch from the accelerometer (AhrsBatch)
            yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
            q = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
            self.align = (float(self.cfg.att_init_s), 0.0, 0.0, 0.0, 0, float(yaw))   # left s, acc sum xyz, n, yaw
        elif self.cfg.att_init == "truth":
            self.align = (0.0, 0.0, 0.0, 0.0, 0, 0.0)
        else:
            raise ValueError(f"att_init {self.cfg.att_init!r}: truth | accel")
        self.q = tuple(float(v) for v in q)
        self.bhat = (0.0, 0.0, 0.0)
        R = quat_to_mat(self.q)
        pf, _ = leg_fk(joint_pos)
        self.x = np.zeros(self.NX)
        self.x[0:3] = p_w
        self.x[6:18] = (np.asarray(p_w, float) + pf @ R.T).reshape(-1)
        self.P = np.eye(self.NX) * self.cfg.kf_p0
        self.P[18:21, 18:21] = np.eye(3) * (self.cfg.lio.leg_bias_p0 ** 2 if self.cfg.lio.enable else 0.0)
        self.dv_acc = [0.0, 0.0, 0.0]      # IMU-integrated delta-v since the last KF step (world)
        self.dt_acc = 0.0
        self.w_last = (0.0, 0.0, 0.0)      # bias-compensated gyro of the latest sample
        self.a_lin_b = (0.0, 0.0, 0.0)     # linear acceleration the AHRS removes (centripetal)
        self.trust = np.ones(4)

    # IMU rate (scalar arithmetic: this runs at 500 Hz inside the physics loop)
    def imu(self, gyro_b, acc_b, dt):
        """One IMU sample into the attitude filter and the delta-v integral: AhrsBatch of one."""
        b = AhrsBatch([self])
        b.step(np.array([float(dt)]), np.asarray(gyro_b, float)[None], np.asarray(acc_b, float)[None])
        b.scatter()

    # leg (control) rate
    def legs(self, joint_pos, joint_vel, foot_force):
        """One KF step (predict with the IMU since the last step, correct with the legs): legs_batch of one."""
        legs_batch([self], np.asarray(joint_pos, float)[None], np.asarray(joint_vel, float)[None],
                   np.asarray(foot_force, float)[None])

    # lidar-inertial pose fix (LioNoise)
    def lio_fix(self, p_meas, R_meas):
        c = self.cfg.lio
        # attitude: move a fraction of the way to the fix (a rotation about the body axes)
        err = _log_rot(quat_to_mat(self.q).T @ R_meas)
        q = quat_mul(self.q, quat_exp(c.att_gain * err))
        self.q = tuple(float(v) for v in q / math.sqrt(float(q @ q)))
        # position: KF measurement of p
        H = np.zeros((3, self.NX))
        H[:, 0:3] = np.eye(3)
        P = self.P
        S = P[0:3, 0:3] + np.eye(3) * c.fix_pos_sigma ** 2
        K = cho_solve(cho_factor(S, check_finite=False), P[0:3, :], check_finite=False).T
        self.x = self.x + K @ (np.asarray(p_meas, float) - self.x[0:3])
        P = P - K @ P[0:3, :]
        self.P = 0.5 * (P + P.T)

    def transform(self, Rz, yaw, t):
        """A rigid motion of the whole scene (x -> Rz x + t, Rz = a turn about z by yaw): the estimate moves with it
        -- position, velocity, foot points and their covariance, the attitude, the pending delta-v, the yaw of a boot
        alignment still running. Body-frame quantities (leg-velocity bias, gyro bias, rates) are unchanged. Its ERROR
        relative to the truth is therefore unchanged, and nothing is reset or re-aligned."""
        Rz = np.asarray(Rz, float)
        t = np.asarray(t, float)
        x = self.x
        x[0:3] = Rz @ x[0:3] + t
        x[3:6] = Rz @ x[3:6]
        for i in range(4):
            x[6 + 3 * i:9 + 3 * i] = Rz @ x[6 + 3 * i:9 + 3 * i] + t
        T = np.eye(self.NX)
        for i in range(6):                                  # p, v, four feet: world vectors; b_v (18:21) body
            T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = Rz
        P = T @ self.P @ T.T
        self.P = 0.5 * (P + P.T)
        q = quat_mul(np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]), np.asarray(self.q, float))
        self.q = tuple(float(v) for v in q / math.sqrt(float(q @ q)))
        self.dv_acc = [float(v) for v in Rz @ np.asarray(self.dv_acc, float)]
        if self.align[0] > 0.0:
            al = list(self.align)
            al[5] = float(al[5]) + float(yaw)
            self.align = tuple(al)

    # outputs
    def pose(self):
        return self.x[0:3].copy(), np.array(self.q)

    def twist(self):
        R = quat_to_mat(self.q)
        return R.T @ self.x[3:6], np.array(self.w_last)


class _FloatMath:
    """The numpy calls _ahrs_update uses, on Python floats."""
    sqrt, cos, sin = staticmethod(math.sqrt), staticmethod(math.cos), staticmethod(math.sin)
    abs = staticmethod(abs)

    @staticmethod
    def where(c, a, b):
        return a if c else b


_FLOAT_MATH = _FloatMath()


def _ahrs_update(xp, dt, qw, qx, qy, qz, bx, by, bz, gx, gy, gz, ax, ay, az, lx, ly, lz, kp, ki, gate, linear):
    """One IMU sample through the attitude filter (see AhrsBatch), elementwise: every argument a float or a (K,)
    array, xp = numpy or _FLOAT_MATH. Returns (mask, q, b_hat, w_last, dv, dt) -- the new values where mask."""
    m = dt > 0.0
    fx, fy, fz = ax - lx, ay - ly, az - lz
    wx, wy, wz = gx - bx, gy - by, gz - bz
    nf = xp.sqrt(fx * fx + fy * fy + fz * fz)
    gated = m & (nf > 1e-6) & (xp.abs(nf - G) < gate * G)
    # up direction the estimate predicts in the body frame = R^T e_z
    vx = 2.0 * (qx * qz - qw * qy)
    vy = 2.0 * (qw * qx + qy * qz)
    vz = qw * qw - qx * qx - qy * qy + qz * qz
    k = xp.where(gated, (1.0 / G) if linear else 1.0 / xp.where(nf > 1e-6, nf, 1.0), 0.0)
    ex, ey, ez = (fy * vz - fz * vy) * k, (fz * vx - fx * vz) * k, (fx * vy - fy * vx) * k
    wx, wy, wz = wx + kp * ex, wy + kp * ey, wz + kp * ez
    kd = ki * dt
    bx, by, bz = bx - kd * ex, by - kd * ey, bz - kd * ez
    # q <- q (x) exp(w dt / 2), normalised
    hx, hy, hz = 0.5 * wx * dt, 0.5 * wy * dt, 0.5 * wz * dt
    a = xp.sqrt(hx * hx + hy * hy + hz * hz)
    small = a < 1e-12
    cw = xp.where(small, 1.0, xp.cos(a))
    sk = xp.where(small, 1.0, xp.sin(a) / xp.where(small, 1.0, a))
    dx, dy, dz = sk * hx, sk * hy, sk * hz
    nw = qw * cw - qx * dx - qy * dy - qz * dz
    nx = qw * dx + qx * cw + qy * dz - qz * dy
    ny = qw * dy - qx * dz + qy * cw + qz * dx
    nz = qw * dz + qx * dy - qy * dx + qz * cw
    inv = 1.0 / xp.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
    qw, qx, qy, qz = nw * inv, nx * inv, ny * inv, nz * inv
    # bias-compensated rate; the specific force moved to the base origin: f - w x (w x r)
    ox, oy, oz = gx - bx, gy - by, gz - bz
    rx, ry, rz = IMU_POS_B
    cx, cy, cz = oy * rz - oz * ry, oz * rx - ox * rz, ox * ry - oy * rx
    ax = ax - (oy * cz - oz * cy)
    ay = ay - (oz * cx - ox * cz)
    az = az - (ox * cy - oy * cx)
    r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qz * qw); r02 = 2 * (qx * qz + qy * qw)
    r10 = 2 * (qx * qy + qz * qw); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qx * qw)
    r20 = 2 * (qx * qz - qy * qw); r21 = 2 * (qy * qz + qx * qw); r22 = 1 - 2 * (qx * qx + qy * qy)
    dv = ((r00 * ax + r01 * ay + r02 * az) * dt, (r10 * ax + r11 * ay + r12 * az) * dt,
          (r20 * ax + r21 * ay + r22 * az - G) * dt)
    return m, (qw, qx, qy, qz), (bx, by, bz), (ox, oy, oz), dv, dt


class AhrsBatch:
    """The attitude filter + delta-v integration of K estimators, vectorised (gather / step per IMU sample / scatter).
    Per sample with dt > 0 (dt = 0: that estimator is left untouched):
      w = gyro - b_hat;  f = acc - a_lin (centripetal omega x v_b of the last leg step)
      gravity correction (|f| within gate of g): e = f x (R^T e_z) / g  (linear) or f/|f| x R^T e_z;
          w += kp e;  b_hat -= ki e dt
      q <- q (x) exp(w dt / 2), normalised
      w_last = gyro - b_hat;  f_base = acc - w_last x (w_last x r_imu);  dv += (R f_base + g) dt;  dt_acc += dt"""

    def __init__(self, ests):
        self.ests = ests
        c = ests[0].cfg
        self.kp, self.ki, self.gate = c.ahrs_kp, c.ahrs_ki, c.ahrs_gate
        self.linear = bool(c.ahrs_linear)
        if any(e.cfg_key != ests[0].cfg_key for e in ests[1:]):
            raise ValueError("AhrsBatch: estimators with different configurations")
        self.q = np.array([e.q for e in ests], float)
        self.bhat = np.array([e.bhat for e in ests], float)
        self.alin = np.array([e.a_lin_b for e in ests], float)
        self.dv = np.array([e.dv_acc for e in ests], float)
        self.dt_acc = np.array([e.dt_acc for e in ests], float)
        self.w_last = np.array([e.w_last for e in ests], float)
        self.align = [list(e.align) for e in ests]       # att_init "accel": (left s, acc sum xyz, n, yaw)

    def _align_step(self, dt, acc):
        """Boot alignment of the estimators still aligning: accumulate the accelerometer, and once att_init_s has
        passed set roll / pitch from the mean specific force (yaw kept). Returns the mask of estimators that took this
        sample for alignment (the AHRS / delta-v skip it)."""
        taken = np.zeros(len(self.ests), bool)
        for k, al in enumerate(self.align):
            if al[0] <= 0.0 or dt[k] <= 0.0:
                continue
            taken[k] = True
            al[1] += float(acc[k, 0]); al[2] += float(acc[k, 1]); al[3] += float(acc[k, 2]); al[4] += 1
            al[0] -= float(dt[k])
            if al[0] <= 0.0:
                fx, fy, fz = al[1] / al[4], al[2] / al[4], al[3] / al[4]
                roll, pitch, yaw = math.atan2(fy, fz), math.atan2(-fx, math.hypot(fy, fz)), al[5]
                cr, sr, cp, sp = math.cos(0.5 * roll), math.sin(0.5 * roll), math.cos(0.5 * pitch), math.sin(0.5 * pitch)
                cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
                self.q[k] = (cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                             cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr)   # Rz(yaw) Ry(pitch) Rx(roll)
                al[0] = 0.0
        return taken

    def step(self, dt, gyro, acc):
        """One IMU sample per estimator: dt (K,) (0 = none for that one), gyro / acc (K, 3), sensor = base axes.
        The same arithmetic (_ahrs_update) on numpy arrays, or on Python floats when K = 1 (a node: ~10x cheaper
        than numpy on length-1 arrays; sqrt is exact either way, cos / sin agree to the last bit or two)."""
        if any(al[0] > 0.0 for al in self.align):
            taken = self._align_step(np.asarray(dt, float), np.asarray(acc, float))
            if taken.all():
                return
            dt = np.where(taken, 0.0, dt)                # dt = 0: the regular update leaves that estimator alone
        if len(self.ests) == 1:
            if float(dt[0]) <= 0.0:
                return
            st = _ahrs_update(_FLOAT_MATH, float(dt[0]), *self.q[0].tolist(), *self.bhat[0].tolist(),
                              *gyro[0].tolist(), *acc[0].tolist(), *self.alin[0].tolist(), self.kp, self.ki,
                              self.gate, self.linear)
            m, q, b, wl, dv, d = st
            if m:
                self.q[0], self.bhat[0], self.w_last[0] = q, b, wl
                self.dv[0] += dv
                self.dt_acc[0] += d
            return
        m, q, b, wl, dv, d = _ahrs_update(np, dt, *self.q.T, *self.bhat.T, *gyro.T, *acc.T, *self.alin.T,
                                         self.kp, self.ki, self.gate, self.linear)
        mk = m[:, None]
        self.q = np.where(mk, np.stack(q, axis=1), self.q)
        self.bhat = np.where(mk, np.stack(b, axis=1), self.bhat)
        self.w_last = np.where(mk, np.stack(wl, axis=1), self.w_last)
        self.dv = self.dv + np.where(mk, np.stack(dv, axis=1), 0.0)
        self.dt_acc = self.dt_acc + np.where(m, d, 0.0)

    def scatter(self):
        for k, e in enumerate(self.ests):
            e.q = tuple(self.q[k].tolist())
            e.bhat = tuple(self.bhat[k].tolist())
            e.dv_acc = self.dv[k].tolist()
            e.dt_acc = float(self.dt_acc[k])
            e.w_last = tuple(self.w_last[k].tolist())
            e.align = tuple(self.align[k])


def legs_batch(ests, joint_pos, joint_vel, foot_force):
    """The KF step of LegInertialOdom for K estimators at once (K dogs of one dyn_collect worker; K = 1 in a node):
    predict with each one's IMU delta-v since its last step, correct with its stance legs. joint_pos / joint_vel
    (K, 12) canonical order, foot_force (K, 4) N (measured). Estimators whose IMU has not ticked since their last
    step (a reset in between) are skipped. Estimators with different configurations (cfg_key) go in separate batches."""
    by_cfg = {}
    for i, e in enumerate(ests):
        by_cfg.setdefault(e.cfg_key, []).append(i)
    if len(by_cfg) > 1:
        for idx in by_cfg.values():
            legs_batch([ests[i] for i in idx], joint_pos[idx], joint_vel[idx], foot_force[idx])
        return
    dt = np.array([e.dt_acc for e in ests])
    if not (dt > 0.0).all():
        idx = np.flatnonzero(dt > 0.0)
        if len(idx) == 0:
            return
        ests, joint_pos, joint_vel, foot_force, dt = ([ests[i] for i in idx], joint_pos[idx], joint_vel[idx],
                                                      foot_force[idx], dt[idx])
    c = ests[0].cfg
    NX = LegInertialOdom.NX
    K = len(ests)
    a_w = np.array([e.dv_acc for e in ests]) / dt[:, None]
    for e in ests:
        e.dv_acc = [0.0, 0.0, 0.0]
        e.dt_acc = 0.0
    x = np.stack([e.x for e in ests])
    P = np.stack([e.P for e in ests])
    d1 = dt[:, None]
    # predict
    x[:, 0:3] += x[:, 3:6] * d1 + 0.5 * a_w * d1 * d1
    x[:, 3:6] += a_w * d1
    trust = np.clip((np.asarray(foot_force, float) - c.contact_f0) / max(1e-6, c.contact_f1 - c.contact_f0), 0.0, 1.0)
    infl = 1.0 + (1.0 - trust) * c.kf_suspect
    # P = A P A^T + Q with A = [[I, dt I, 0], [0, I, 0], [0, 0, I]]
    d3 = dt[:, None, None]
    P[:, 0:3, :] += d3 * P[:, 3:6, :]
    P[:, :, 0:3] += d3 * P[:, :, 3:6]
    qd = np.empty((K, NX))
    qd[:, 0:3] = c.kf_q_p * d1
    qd[:, 3:6] = c.kf_q_v * d1
    qd[:, 6:18] = np.repeat(c.kf_q_foot * d1 * infl, 3, axis=1)
    qd[:, 18:21] = c.lio.leg_bias_rw ** 2 * d1 if c.lio.enable else 0.0
    di = np.arange(NX)
    P[:, di, di] += qd
    # measurements, 4 legs x K dogs at once
    R = quat_to_mat_batch(np.array([e.q for e in ests]))
    RT = R.transpose(0, 2, 1)
    pf_b, J = leg_fk(joint_pos)                                    # (K, 4, 3), (K, 4, 3, 3)
    dq_leg = np.asarray(joint_vel, float)[:, _LEG_IDX]             # (K, 4, 3): hip, thigh, calf of each leg
    w = np.array([e.w_last for e in ests])                         # (K, 3)
    v_rel_b = np.matmul(J, dq_leg[..., None])[..., 0]              # J dq
    v_rel_b += np.cross(w[:, None, :], pf_b)                        # + w x p_foot
    if c.foot_roll_comp:
        # foot angular velocity (body frame): base rate + hip about x + (thigh + calf) about Rx(q_hip) e_y
        qh = np.asarray(joint_pos, float)[:, 0:4]
        wf = np.empty((K, 4, 3))
        wf[..., 0] = w[:, 0:1] + dq_leg[..., 0]
        wf[..., 1] = w[:, 1:2] + (dq_leg[..., 1] + dq_leg[..., 2]) * np.cos(qh)
        wf[..., 2] = w[:, 2:3] + (dq_leg[..., 1] + dq_leg[..., 2]) * np.sin(qh)
        v_rel_b -= c.foot_radius * np.cross(wf, R[:, 2, None, :])   # the contact point, not the centre, is fixed
    p_rel_w = np.matmul(pf_b, RT)                                   # (K, 4, 3)
    v_leg_w = -np.matmul(v_rel_b, RT)
    v_est = x[:, 3:6] + np.matmul(R, x[:, 18:21, None])[..., 0]    # what a leg would measure given the state
    t4 = trust[:, :, None]
    m = 28 if c.foot_height_meas else 24
    y = np.empty((K, 28))
    rd = np.empty((K, 28))
    y[:, 0:12] = p_rel_w.reshape(K, 12)
    y[:, 12:24] = ((1.0 - t4) * v_est[:, None, :] + t4 * v_leg_w).reshape(K, 12)
    y[:, 24:28] = (1.0 - trust) * (x[:, 2:3] + p_rel_w[:, :, 2])     # MIT: swing feet pull nothing
    rd[:, 0:12] = np.repeat((c.kf_r_prel / d1) * infl, 3, axis=1)
    rd[:, 12:24] = np.repeat((c.kf_r_vel / d1) * infl, 3, axis=1)
    rd[:, 24:28] = (c.kf_r_zfoot / d1) * infl
    H = np.repeat(ests[0].H_all[None, :m], K, axis=0)
    for i in range(4):
        H[:, 12 + 3 * i:15 + 3 * i, 18:21] = R
    innov = y[:, :m] - np.matmul(H, x[..., None])[..., 0]
    PHt = np.matmul(P, H.transpose(0, 2, 1))                       # (K, NX, m)
    S = np.matmul(H, PHt)
    dm = np.arange(m)
    S[:, dm, dm] += rd[:, :m]
    for k, e in enumerate(ests):
        # S is SPD: Cholesky (numpy's np.linalg.solve wakes OpenBLAS threads, ~0.5 ms per call between physics steps)
        Kk = cho_solve(cho_factor(S[k], check_finite=False), PHt[k].T, check_finite=False).T
        e.x = x[k] + Kk @ innov[k]
        Pk = P[k] - Kk @ PHt[k].T
        e.P = 0.5 * (Pk + Pk.T)
        # centripetal acceleration seen by the AHRS until the next leg step
        if c.ahrs_centripetal:
            vx, vy, vz = (RT[k] @ e.x[3:6]).tolist()
            wx, wy, wz = w[k]
            e.a_lin_b = (wy * vz - wz * vy, wz * vx - wx * vz, wx * vy - wy * vx)
        else:
            e.a_lin_b = (0.0, 0.0, 0.0)
        e.trust = trust[k]


# ── the facade a simulator node uses ─────────────────────────────────────────────────────────────────────────────────
class SimOdometry:
    """Sensors + estimator + sample-rate dividers. See the module docstring for the call contract.

    record=True keeps every input the estimator consumed (the TRUE base state of each physics step, the joint
    angles / rates and foot forces of each control step, the resets); dump(path) writes them as one npz and clears
    the buffers. replay(np.load(path), cfg, seed) reproduces the live odometry bit for bit, and with another seed or
    config gives a fresh realisation on the same trajectory (training-time augmentation)."""

    STREAM_BODY, STREAM_L1, STREAM_LEGS, STREAM_LIO, STREAM_MIX = 1, 2, 3, 4, 5

    def __init__(self, cfg: OdomConfig | None = None, seed: int = 0, record: bool = False, mix: dict | None = None,
                 overrides: dict | None = None):
        """mix = {profile name: probability}: a new configuration is DRAWN at every reset (training data only,
        training_config); cfg is then ignored. overrides (with_overrides layout) apply on top of cfg / every draw."""
        self.base_cfg = cfg if cfg is not None else OdomConfig()
        self.mix = dict(mix) if mix else None
        self.overrides = dict(overrides) if overrides else None
        self.seed = int(seed)
        self.record = bool(record)
        self._rec_phys, self._rec_ctrl, self._rec_resets = [], [], []
        self.n_resets = -1
        self.cfg = None
        self._batch, self._slot = None, None      # set by OdomBatch: the physics steps are buffered there
        self._buf = []                            # physics steps since the last control step (t + 13 truth values)
        self._reset(0.0, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(12), None, log=False)

    def _build(self, cfg: OdomConfig):
        if self.overrides:
            cfg = with_overrides(cfg, self.overrides)
        self.cfg = cfg
        self.body = ImuSensor(cfg.body_imu, np.eye(3), IMU_POS_B)
        R_l1 = L1_IMU_CONVENTIONS[cfg.l1_imu_convention]
        er, ep, ey = (math.radians(v) for v in cfg.l1_imu_mount_err_rpy_deg)
        self.l1 = ImuSensor(cfg.l1_imu, R_l1, L1_POS_B + R_B_L1CLOUD @ L1_IMU_IN_LIDAR,
                            mount_err_b=_rot_z(ey) @ _rot_x(er) @ _rot_y(ep))
        self.legsens = LegSensor(cfg.legs)
        self.lio = LioFixSensor(cfg.lio)
        self.est = LegInertialOdom(cfg)
        self._l1_on = bool(cfg.l1_imu_enable)

    def rngs(self, stream: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.n_resets, stream]))

    def reset(self, t, p_w, q_wxyz, joint_pos, index: int | None = None):
        """Every base reset / teleport: estimate := the given pose, turn-on sensor errors (and, with mix, the
        configuration) drawn from (seed, index, stream). index None = the previous index + 1; a node passes its
        EPISODE number so a fall reset inside an episode redraws the same sensor (same dog) and the draws of an
        episode do not depend on what happened in earlier ones."""
        self._reset(t, p_w, q_wxyz, joint_pos, index, log=True)

    def _reset(self, t, p_w, q_wxyz, joint_pos, index, log):
        self.n_resets = self.n_resets + 1 if index is None else int(index)
        if log and self.record:
            self._rec_resets.append(np.concatenate([[t, len(self._rec_phys), len(self._rec_ctrl), self.n_resets],
                                                    np.asarray(p_w, float), np.asarray(q_wxyz, float),
                                                    np.asarray(joint_pos, float)]))
        if self.mix is not None:
            self._build(training_config(self.rngs(self.STREAM_MIX), self.mix))
        elif self.cfg is None:
            self._build(self.base_cfg)
        self.body.reset(self.rngs(self.STREAM_BODY))
        self.l1.reset(self.rngs(self.STREAM_L1))
        self.legsens.reset(self.rngs(self.STREAM_LEGS))
        self.lio.reset(self.rngs(self.STREAM_LIO), p_w, rpy_of(q_wxyz)[2])
        self.est.reset(p_w, q_wxyz, joint_pos)
        self._t_lio = None
        self._truth = None
        self._lio_fix = None
        self._body_sample = (float(t), np.zeros(3), np.array([0.0, 0.0, G]))
        self._l1_out = []
        self._discard_buffered()

    def realign(self, t, p_w, q_wxyz, joint_pos):
        """A teleport the dog itself does not notice (dyn_collect's Probe A relocate: mid-stride, velocities kept, the
        whole dog turned about z and moved). 2026-09-25 (audit): the SAME rigid motion is applied to the estimate
        (LegInertialOdom.transform): its error carries on, the KF / attitude filter run on, no re-alignment. (Before:
        the estimate was reset to the new TRUE pose at every relocate -- a truth fix per Probe A segment -- and under
        att_init "accel" the 0.5 s standstill alignment re-ran mid-stride with the KF stopped.) The motion = the new
        true pose times the inverse of the latest true pose seen before it (buffered physics step, else the last
        flushed one), reduced to its yaw (the relocate turns about z only). The SENSORS go on (turn-on errors, bias
        walks, noise streams unchanged); the IMUs' acceleration history is dropped (the jump is not an acceleration);
        the LIO fix sensor's accumulated drift moves with the scene. With no pose seen since the last reset (nothing
        to carry): the estimate is reset to the new pose, as before. Not recordable: replay has no realign event."""
        if self.record:
            raise RuntimeError("SimOdometry.realign with record=True: the inputs format has no realign event")
        old = self._latest_truth()
        if old is None:
            self.est.reset(p_w, q_wxyz, joint_pos)
            self.lio.d_p = np.zeros(3)
            self.lio.d_yaw = 0.0
        else:
            p0, q0 = old
            Rt = quat_to_mat(np.asarray(q_wxyz, float)) @ quat_to_mat(np.asarray(q0, float)).T
            yaw = math.atan2(Rt[1, 0], Rt[0, 0])
            Rz = _rot_z(yaw)
            self.est.transform(Rz, yaw, np.asarray(p_w, float) - Rz @ np.asarray(p0, float))
            self.lio.d_p = Rz @ self.lio.d_p
        self.body.forget_motion()
        self.l1.forget_motion()
        self.lio.p_prev = np.asarray(p_w, float).copy()
        self._truth = None
        self._discard_buffered()

    def _latest_truth(self):
        """(p_w, q_wxyz) of the latest physics step this estimator has seen since its last reset / realign: a buffered
        one (own buffer or its OdomBatch slot), else the last flushed one; None if none."""
        if self._batch is not None:
            b, k = self._batch, self._slot
            if b.n > b.start[k]:
                x = b.X[b.n - 1, k]
                return x[0:3].copy(), x[3:7].copy()
        elif self._buf:
            r = self._buf[-1]
            return np.array(r[1:4], float), np.array(r[4:8], float)
        if self._truth is not None:
            return np.asarray(self._truth[1], float), np.asarray(self._truth[2], float)
        return None

    def _discard_buffered(self):
        """Physics steps buffered before a reset / realign are not samples of what follows."""
        if self._batch is not None:
            self._batch.discard(self._slot)
        self._buf = []

    def physics_step(self, t, p_w, q_wxyz, v_base_w, omega_b):
        """Call after EVERY physics step with the TRUE base state (world position, body->world quaternion w x y z,
        world linear velocity of the base origin, body angular velocity). Buffered; the IMUs sample the buffered
        steps (vectorised, imu_flush) at the next control_step. In an OdomBatch the batch buffers instead."""
        if self._batch is not None:
            raise RuntimeError("SimOdometry in an OdomBatch: step the batch")
        row = (float(t), *(float(v) for v in p_w), *(float(v) for v in q_wxyz), *(float(v) for v in v_base_w),
               *(float(v) for v in omega_b))
        self._buf.append(row)
        if self.record:
            self._rec_phys.append(row)

    def control_step(self, t, joint_pos, joint_vel, foot_force):
        """The IMU samples of the buffered physics steps (attitude filter, delta-v), the leg update (KF predict +
        correct), then, when due, the LIO pose fix at this instant (the truth of the latest physics step, which is
        this control step's state). OdomBatch.control_step = the same for K dogs, vectorised."""
        if self._batch is not None:
            raise RuntimeError("SimOdometry in an OdomBatch: step the batch")
        if self._buf:
            B = np.asarray(self._buf, float)
            self._buf = []
            imu_flush([self], B[:, 0], B[:, None, 1:])
        qm, dqm, fm = self._measure_legs(t, joint_pos, joint_vel, foot_force)
        self.est.legs(qm, dqm, fm)
        self._lio_step()

    def _measure_legs(self, t, joint_pos, joint_vel, foot_force):
        if self.record:
            self._rec_ctrl.append(np.concatenate([[t, len(self._rec_phys)], np.asarray(joint_pos, float),
                                                  np.asarray(joint_vel, float), np.asarray(foot_force, float)]))
        self._leg_meas = self.legsens.measure(joint_pos, joint_vel, foot_force)
        return self._leg_meas

    def _lio_step(self):
        lio = self.cfg.lio
        if lio.enable and self._truth is not None:
            tt, p_w, q_w = self._truth                      # set by imu_flush: the latest physics step
            if self._t_lio is None:
                self._t_lio = tt
                self.lio.t_prev = tt
            elif tt - self._t_lio >= 1.0 / lio.rate_hz - 1e-9:
                self._t_lio = tt
                self._lio_fix = self.lio.fix(tt, np.array(p_w), quat_to_mat(q_w))
                self.est.lio_fix(*self._lio_fix)

    def pose(self):
        return self.est.pose()

    def twist(self):
        return self.est.twist()

    def body_imu(self):
        """(t, gyro_b, acc_b) of the latest body-IMU sample (noisy), base axes."""
        t, g, a = self._body_sample
        return t, np.array(g), np.array(a)

    def attitude(self):
        """The onboard attitude estimate (w, x, y, z) -- what the real imu_state quaternion reports."""
        return np.array(self.est.q)

    def pop_l1_imu(self):
        out, self._l1_out = self._l1_out, []
        return [(t, np.array(g), np.array(a)) for t, g, a in out]

    def describe(self) -> str:
        mix = f"; mix {self.mix} (drawn per reset)" if self.mix else ""
        return f"{self.cfg.describe()}; seed {self.seed}{mix}"

    def dump(self, path, **meta) -> int:
        """Write the recorded inputs (INPUTS_FORMAT) to `path` (.npz) and clear the buffers; returns the rows.
        `config` = the configuration in force (with mix: the one drawn at the latest reset -- one file per episode)."""
        import json
        phys = np.array(self._rec_phys, dtype=np.float64).reshape(-1, 14)
        ctrl = np.array(self._rec_ctrl, dtype=np.float64).reshape(-1, 30)
        resets = np.array(self._rec_resets, dtype=np.float64).reshape(-1, 23)
        np.savez_compressed(path, phys=phys, ctrl=ctrl, resets=resets, seed=self.seed,
                            config=json.dumps(self.cfg.to_dict()), mix=json.dumps(self.mix),
                            format=INPUTS_FORMAT, meta=json.dumps(meta))
        self._rec_phys, self._rec_ctrl, self._rec_resets = [], [], []
        return len(phys)


def imu_flush(odos, T, X, start=None):
    """The IMU part of K SimOdometry instances over n buffered physics steps, vectorised over the instances: T (n,)
    times, X (n, K, 13) true p, q (w x y z), v_world, omega_body; start (K,) = each one's first row of the current
    episode (earlier rows precede its reset / realign). Body IMU -> attitude filter + delta-v (AhrsBatch); L1 IMU ->
    pop_l1_imu; the latest row's pose -> the LIO fix. Instances with different configurations run in separate
    batches."""
    keys = [o.est.cfg_key for o in odos]
    if len(set(keys)) > 1:
        for key in dict.fromkeys(keys):
            idx = [k for k, kk in enumerate(keys) if kk == key]
            imu_flush([odos[k] for k in idx], T, X[:, idx], None if start is None else start[idx])
        return
    n, K = len(T), len(odos)
    c = odos[0].cfg
    body = ImuBatch([o.body for o in odos])
    ahrs = AhrsBatch([o.est for o in odos])
    s0 = np.zeros(K, dtype=np.int64) if start is None else np.asarray(start, dtype=np.int64)

    def rows(sensors):
        """(n, K, 12) normals: each sensor's stream advances by ITS rows of the current episode only (a single
        SimOdometry never sees the rows its reset discarded), zeros elsewhere (never used: those rows are inactive)."""
        Z = np.zeros((n, K, 12))
        for k, sn in enumerate(sensors):
            if n > s0[k]:
                Z[s0[k]:, k] = sn.take_z(n - int(s0[k]))
        return Z

    Zb = rows([o.body for o in odos])
    l1 = ImuBatch([o.l1 for o in odos]) if c.l1_imu_enable else None
    Zl = rows([o.l1 for o in odos]) if l1 is not None else None
    Tb, Tl = 1.0 / c.body_imu.rate_hz, 1.0 / c.l1_imu.rate_hz
    act = None if start is None else (np.arange(n)[:, None] >= s0[None, :])
    due, dts, g, a = body.run(T, X, Zb, Tb, act)
    for j in range(n):
        if (dts[j] > 0.0).any():
            ahrs.step(dts[j], g[j], a[j])
    # the latest body sample of each estimator (its /imu/data)
    last = np.where(due.any(0), n - 1 - np.argmax(due[::-1], axis=0), -1)
    if l1 is not None:
        due_l, dts_l, gl, al = l1.run(T, X, Zl, Tl, act)
        for j, k in zip(*np.nonzero(due_l & (dts_l > 0.0))):
            odos[k]._l1_out.append((float(T[j]), gl[j, k].copy(), al[j, k].copy()))
    body.scatter()
    ahrs.scatter()
    if l1 is not None:
        l1.scatter()
    for k, o in enumerate(odos):
        if last[k] >= 0:
            o._body_sample = (float(T[last[k]]), g[last[k], k].copy(), a[last[k], k].copy())
        if start is None or start[k] < n:
            o._truth = (float(T[-1]), X[-1, k, 0:3].copy(), X[-1, k, 3:7].copy())


class OdomBatch:
    """K SimOdometry instances stepped together, the physics steps buffered in one array (dyn_collect: the dogs of a
    worker). physics_step once per physics step with the (K, .) true states, control_step once per control step:
    imu_flush + one legs_batch + each one's LIO fix -- the same computation as K separate SimOdometry calls, a
    fraction of the cost per dog. Per-dog reset / realign stay on the SimOdometry objects (they tell the batch)."""

    def __init__(self, odos, n_max: int = 64):
        self.odos = list(odos)
        if any(o.record for o in self.odos):
            raise ValueError("OdomBatch: recording is per SimOdometry (record=True) only")
        for k, o in enumerate(self.odos):
            o._batch, o._slot = self, k
        self.K = len(self.odos)
        self.T = np.empty(n_max)
        self.X = np.empty((n_max, self.K, 13))
        self.n = 0
        self.start = np.zeros(self.K, dtype=np.int64)

    def discard(self, k: int):
        self.start[k] = self.n

    def physics_step(self, t, P, Q, V, W):
        """P (K, 3) world positions, Q (K, 4) body->world quaternions w x y z, V (K, 3) world linear velocities,
        W (K, 3) body angular velocities -- the TRUE state after the physics step."""
        if self.n == len(self.T):
            self.T = np.concatenate([self.T, np.empty(len(self.T))])
            self.X = np.concatenate([self.X, np.empty_like(self.X)])
        X = self.X[self.n]
        X[:, 0:3], X[:, 3:7], X[:, 7:10], X[:, 10:13] = P, Q, V, W
        self.T[self.n] = t
        self.n += 1

    def control_step(self, t, joint_pos, joint_vel, foot_force):
        """joint_pos / joint_vel (K, 12) canonical order, foot_force (K, 4) N: as SimOdometry.control_step."""
        if self.n:
            imu_flush(self.odos, self.T[:self.n], self.X[:self.n], self.start.copy())
        self.n = 0
        self.start[:] = 0
        meas = [o._measure_legs(t, joint_pos[k], joint_vel[k], foot_force[k]) for k, o in enumerate(self.odos)]
        legs_batch([o.est for o in self.odos], np.array([m[0] for m in meas]), np.array([m[1] for m in meas]),
                   np.array([m[2] for m in meas]))
        for o in self.odos:
            o._lio_step()


INPUTS_FORMAT = ("odom_inputs v2: phys (n, 14) = t, p_w (3), q_wxyz (4), v_base_w (3), omega_b (3) per physics step; "
                 "ctrl (m, 30) = t, index into phys (rows before this step), joint_pos (12 canonical), joint_vel (12), "
                 "foot_force (4 FL FR RL RR, N) per control step; resets (k, 23) = t, phys index, ctrl index, "
                 "reset index (RNG stream key), p_w (3), q_wxyz (4), joint_pos (12); seed; config = OdomConfig JSON "
                 "in force; mix = the training mix or null")


def replay(inputs, cfg: OdomConfig, seed: int):
    """Re-run SimOdometry on recorded inputs (SimOdometry.dump, INPUTS_FORMAT v2). Returns per control step
    p (m, 3), q (m, 4), v_b (m, 3), w_b (m, 3). The file's own config + seed -> identical to the live run, bit for
    bit (also for a mix episode: its drawn config is the file's config); another cfg / seed -> a new realisation."""
    fmt = str(inputs["format"]) if "format" in inputs else "v1 (no format field)"
    if not fmt.startswith("odom_inputs v2"):
        raise ValueError(f"odometry inputs format {fmt[:40]!r}: replay needs odom_inputs v2 (reset index recorded)")
    phys, ctrl, resets = inputs["phys"], inputs["ctrl"], inputs["resets"]
    odo = SimOdometry(cfg, seed=seed)
    out = np.empty((len(ctrl), 13))
    ri = pi = 0

    def do_resets(j):
        nonlocal ri
        while ri < len(resets) and int(resets[ri][1]) == pi and int(resets[ri][2]) <= j:
            r = resets[ri]
            odo.reset(r[0], r[4:7], r[7:11], r[11:23], index=int(r[3]))
            ri += 1

    for j, c in enumerate(ctrl):
        k_phys = int(c[1])
        while pi < k_phys:
            do_resets(j)
            f = phys[pi]
            odo.physics_step(f[0], f[1:4], f[4:8], f[8:11], f[11:14])
            pi += 1
        do_resets(j)
        odo.control_step(c[0], c[2:14], c[14:26], c[26:30])
        p, q = odo.pose()
        v, w = odo.twist()
        out[j, 0:3], out[j, 3:7], out[j, 7:10], out[j, 10:13] = p, q, v, w
    return out[:, 0:3], out[:, 3:7], out[:, 7:10], out[:, 10:13]


# ── named profiles and the training-time randomisation (sim-to-real) ─────────────────────────────────────────────────
# THE navigation default (user question pending 2026-09-25): the real /utlidar/robot_odom is the onboard L1 LIO, so
# navigation runs leg_inertial_lio. Flip here (one place); nodes read it unless odom_model / GO2_ODOM_MODEL names one.
NAV_DEFAULT_PROFILE = "leg_inertial_lio"
# Training-data collection only (odom_model "train_mix"): per episode, LIO 85 % / pure legs 15 % (lidar-degraded
# odometry), every magnitude drawn from RANDOMISATION. Evaluation runs use a nominal profile, never the mix.
TRAINING_MIX = {"leg_inertial_lio": 0.85, "leg_inertial": 0.15}
PROFILES = ("leg_inertial", "leg_inertial_lio")


def sim_odometry(name: str, seed: int = 0, record: bool = False, overrides: dict | None = None) -> SimOdometry:
    """The SimOdometry a node runs for odom_model `name`: a profile (nominal, evaluation) or "train_mix"
    (TRAINING_MIX, drawn per reset). Unknown names raise."""
    if name == "train_mix":
        return SimOdometry(seed=seed, record=record, mix=TRAINING_MIX, overrides=overrides)
    return SimOdometry(profile(name), seed=seed, record=record, overrides=overrides)


def training_config(rng: np.random.Generator, mix: dict | None = None) -> OdomConfig:
    """One training episode's odometry: a profile drawn from `mix`, then randomised() magnitudes."""
    mix = TRAINING_MIX if mix is None else mix
    names = sorted(mix)
    w = np.array([mix[k] for k in names], float)
    name = names[int(rng.choice(len(names), p=w / w.sum()))]
    return randomised(profile(name), rng)


def profile(name: str) -> OdomConfig:
    """Named configurations (README "Profiles"). Unknown names raise.
    leg_inertial      proprioceptive only (body IMU + legs), what a sport-mode estimator can do
    leg_inertial_lio  + one L1 scan-matching pose fix per lidar frame: what /utlidar/robot_odom is per its users"""
    if name == "leg_inertial":
        return OdomConfig(att_init="accel")
    if name == "leg_inertial_lio":
        return OdomConfig(lio=LioNoise(enable=True))
    raise ValueError(f"odometry profile {name!r} unknown; expected one of {PROFILES} (or train_mix via sim_odometry)")


# Multipliers (log-uniform between lo and hi) on the profile's default magnitudes. Evidence per row: README
# "Randomisation"; the one-knob sensitivity table (sensitivity_table.csv) says which knobs matter.
RANDOMISATION = {
    "body_imu.gyro_bias_sigma": (0.3, 12.0),       # yaw drift 2-90 deg/min proprioceptive; covers the 0.66 deg/s
    "body_imu.gyro_noise_density": (0.2, 3.0),     # ICM-42688 0.0028 .. 3x BMI088 0.014 deg/s/rtHz
    "body_imu.gyro_scale_sigma": (0.3, 3.0),
    "body_imu.accel_bias_sigma": (0.25, 3.0),      # 5-60 mg: roll/pitch error 0.6-2.7 deg RMS (DogLegs 0.6-2.8)
    "body_imu.accel_noise_density": (0.4, 1.5),    # 70-260 ug/rtHz
    "legs.force_offset_sigma": (0.5, 5.0),
    "legs.dq_sigma": (0.5, 5.0),
    "contact_f0": (0.6, 3.0),
    "lio.pos_rw": (0.25, 2.5),                     # 3 s window error p95 4-17 cm
    "lio.scale_sigma": (0.2, 4.0),
    "lio.yaw_rate_sigma": (0.2, 4.0),              # 0.1-2 deg/min (one Go2 soak: 0.47)
    "lio.fix_pos_sigma": (0.5, 3.0),
    # last (2026-09-25): an appended key leaves the draws of every key above unchanged for a given rng stream
    "l1_imu.gyro_bias_sigma": (0.3, 2.0),          # 0.09-0.6 deg/s residual after calibration; real bag rms 0.30
}
RANDOMISATION_FLAGS = {"foot_roll_comp": 0.5}      # probability of True


def randomised(cfg: OdomConfig, rng: np.random.Generator, ranges: dict | None = None,
               flags: dict | None = None) -> OdomConfig:
    """A copy of cfg with every magnitude in `ranges` multiplied by a log-uniform draw and every flag in `flags`
    drawn Bernoulli(p). Keys of a disabled block (lio.* while lio.enable is False) are drawn but have no effect."""
    ranges = RANDOMISATION if ranges is None else ranges
    flags = RANDOMISATION_FLAGS if flags is None else flags
    d = cfg.to_dict()
    for key, (lo, hi) in ranges.items():
        node, _, leaf = key.partition(".")
        m = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        if leaf:
            d[node][leaf] = d[node][leaf] * m
        else:
            d[node] = d[node] * m
    for key, pr in flags.items():
        d[key] = bool(rng.uniform() < pr)
    d["contact_f1"] = max(d["contact_f1"], d["contact_f0"] + 5.0)
    return config_from_dict(d)
