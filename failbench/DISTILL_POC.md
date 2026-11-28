# Distilled risk critic (student): proof of concept (2026-11-17)

These are notes for picking the student work back up. Verdict: **distillation works as a
proof of concept.**
- The student keeps most of the teacher's judgement on held-out layouts.
- It costs ~10 ms instead of ~118 ms per robot.
- The remaining gap looks like data coverage, not model capacity.

It isn't paper strength yet (see §7).

Paths: `poc_scripts/` means `benchmark_results/failbench/distill/poc_scripts/`, and
`labels/` means `benchmark_results/failbench/distill/labels/`.

## 1. What the student is

- **Teacher:** `RiskCritic` (`failbench/mppi/risk_critic.py`):
  - for each candidate, it imagines 8 faults and decodes the impact model's throws
    (`impact_v5_p1.pt`);
  - it prices the throws against the severity fields;
  - the full critic costs ~118 ms per robot per cycle, almost all of it the decoder
    (1000 × 8 rows).
- **Student:** `failbench/distill/model.py`, wrapped by `DistilledCritic` in
  `failbench/mppi/distilled_critic.py` and switched on by `run_mppi --distilled-critic CKPT`.
  - **Map:** a U-Net over 4 map layers (`failbench/distill/layers.py`): terrain with objects
    flattened, known, collision cells, severity/50. The grid is robot-centred and yaw-aligned,
    160×160 cells at 0.05 m.
  - **Robot context:** the frozen impact model's encoder memory, mean-pooled.
  - **Per candidate:** features sampled along the commanded path, then a causal dilated
    1D conv. It outputs damage per fault [8], so the weight, prior and measure are applied
    outside, as the teacher does.
- **Trainer:** `failbench/scripts/train_distill.py`.
  - Losses: softmin KL at w ∈ {0.5, 1, 3}, plus log1p regression.
  - TensorBoard only, no W&B.

## 2. Labels (option B, `--distill-cheap`, commit 44ad0de)

- **On recorded cycles** (every 10th), the teacher prices only the 256 candidates that get
  stored: the 64 cheapest and 192 random, picked by `LabelDump.pick`. On other cycles it
  plans as configured:
  - ours: top-128 + clear 0.3;
  - stock: weight 0, no critic.
- **Script:** `poc_scripts/label.sh OUT DUR LAYOUT...` runs both drivers, 64 robots, chunk
  4096, relabel 0.5, seed 1. It skips runs that already have a json.
- **Proof-of-concept set:** `benchmark_results/failbench/distill/labels/train_poc/`.
  - Layouts: severity, severity_person, cluster, clutter, choice, house_apartment,
    house_loft, house_townhouse.
  - 2 drivers × 30 s each = **16 runs, 9,182 cycles, 1.9 GB**.
  - On the 3070, about 3 h total: ours runs took ~1,050 s, stock runs ~570 s.
- **Validation sets** (copied from Hopper): `labels/val` and `labels/val_new`.
  - Both cover lobby, side_crowd and the probes mixed, corridor and door, with the same
    layouts.
  - val uses the true severities; val_new relabels them with held-out severity values.
- **Check** (`poc_scripts/check.py`): keys, dtypes and shapes match val.
  - The `height` maps contain NaN for unknown cells (about 1e-7 of cells). val has them too,
    and `layers.py` handles them.
- **Timing per cycle, 64 robots, recorded / other cycles:**

| GPU | Ours (s) | Stock (s) |
|---|---|---|
| 3070 | 6.0 / 3.0 | 4.3 / 1.3 |
| A100 (Runpod benchmark) | 1.27 / 0.69 | 1.01 / 0.37 |

## 3. Training

- **Pilot:** 300 steps.
  - ~60 s per epoch (287 steps at batch 32 cycles × 256 candidates), plus ~15 s of
    validation.
  - GPU memory peaked at 2.9 GB.
- **Full proof-of-concept run:** `benchmark_results/failbench/distill/models/poc_v1/`
  (`config.json`, `train.log`, `tb/`), 30 epochs in 27 min.
- **Use `last.pt` (epoch 29).** `best.pt` is epoch 0, because selection uses val KL at w 1,
  which a few heavy-tailed cycles dominate. KL got worse while Spearman and regret kept
  improving.
- **Trainer fixes needed before the next run:**
  - select by regret or Spearman, not KL;
  - add cosine learning-rate decay (the rate is constant now, so validation is noisy from
    epoch to epoch).

## 4. Offline results (`poc_scripts/eval_student.py CKPT [sets]`, JSON in `poc_scripts/`)

`eval_student.py` reports the trainer's metrics, plus two of its own:
- **miss:** the share of the teacher's riskiest 10% of candidates that the student ranks in
  its safer half;
- **regret:** the teacher's total cost of the student's pick, minus the teacher's best.

Each set is compared against a "stock only" baseline that ignores risk.

| `last.pt` | train_poc | val | val_new |
|---|---|---|---|
| Spearman (w 1) | 0.958 | 0.932 | 0.964 |
| Top-10 overlap, w 1 (stock only) | 0.78 | 0.54 (0.46) | 0.76 (0.30) |
| Softmin KL w 1 / w 3 | 0.26 / 0.45 | 1.14 / 3.79 | 0.22 / 0.63 |
| Miss | 0.3% | 0.6% | 0.1% |
| Regret w 1 (stock only) | 0.11 (3.78) | 0.30 (1.55) | 0.08 (2.17) |
| Regret w 3 (stock only) | 0.22 | 0.63 (6.49) | 0.21 (9.44) |

- **Overfitting or not:**
  - val_new is as good as the training data, and held-out scores kept improving through all
    30 epochs, so the student isn't memorising.
  - The real gap is on val: fine top-pick precision and sharp high-weight pricing, i.e.
    calibration on rare high-risk cases.
- **Weakest layout:** the corridor probe, Spearman ~0.85.

## 5. Speed (3070)

- **Student, K = 1000 × 8 faults, 1 robot: 10.4 ms.**
  - Pricing 2.8 ms, map U-Net ~5 ms, context encode 2.7 ms.
  - With 64 robots: 173 ms per cycle.
- **Teacher, for comparison:** full 118.5 ms, top-128 29.7 ms.
- **Encoding:** encoding 1 row takes 2.66 ms and 8 rows 2.72 ms
  (`poc_scripts/encode_bench.py`).
  - So "encode once" inside the critic saves nothing. Only the logging encodes are waste:
    `throws()` and `true_pred` in run_mppi, which a deployed robot doesn't need.
- **Stage profile:** `benchmark_results/failbench/distill/profile/` (`prof.py`, `run.sh`).
  - Loft route, 1 robot, real time.
  - Top-128 `planner.step` = 71 ms: critic 30, stock Nav2 critics 16, velocity model 15,
    other 10.
  - Outside the planner: distance field (Nav2 costmap inflation) 24 ms, logging of the
    chosen plan's throws 20 ms, costmap 8 ms.
- **Deployed estimate with the student:** 71 − 30 + 10.4 ≈ **52 ms (~19 Hz)**, but that's a
  sum of measured parts, not measured end to end.
  - Live runs with the student showed ~96–102 ms plan time. That figure includes the
    costmap, context building, the teacher's severity fields (still built when not needed;
    pass `--prebuilt-fields`) and the viewer.

## 6. Closed loop (`poc_scripts/batch.sh`, `compare.py`)

- **Setup:**
  - a `dist_w1` arm with the settings of `failbench/cluster/house_faults.sbatch` (faults
    mode, 64 robots, 40 s, fault at 15–85% of the route);
  - seeds 1 and 2, compared with the Hopper `normal` and `ours_w1` results on the same faults
    and places;
  - ~570 s per run on the 3070;
  - results in `benchmark_results/failbench/distill/closed_loop/house_faults/dist_w1/`.
- **All 5 households were left out of training.** Lobby and side_crowd were validation only;
  garden, crowd and hall the student never saw at all.

| 2 seeds × 64 | Damage stock / teacher / student | Notes |
|---|---|---|
| Crowd | 6.10 / 2.53 / 3.59 | Student's incident severity 4.36 is better than the teacher's 4.88; it reaches the goal most often |
| Garden | 1.70 / 0.61 / 1.31 | Best clearance, but incidents are stock-like. The patio terrain is unseen |
| Hall | 2.98 / 1.66 / 2.75 | Fewer close calls than stock; damage close to stock's |
| Lobby | 0.12 / 0 / 0 | Matches the teacher |
| Side_crowd | 1.86 / 1.30 / 1.20 | Matches or beats the teacher |
| **All 10 runs** | **2.55 / 1.22 / 1.77** | Success and time to goal are the same as the teacher's |

- **Share of the teacher's gain** (stock = 0%, teacher = 100%): damage ~60%, incident
  severity ~70%, close calls ~75%, clearance ~85%.
- **On the never-seen three** (garden, crowd, hall): about half of the teacher's damage
  reduction.
- **Noise:** on some runs even the teacher does worse than stock (hall s1, side_crowd s1).
  The student beat stock on damage in 7 of 10 runs.
- **Plan time per cycle, 64 robots:** student 762 ms on the 3070. The teacher's 2,400 ms was
  measured on Hopper's A100, so the two aren't comparable.

## 7. Next steps (agreed direction, not started)

1. **Trainer fixes:** select by regret or Spearman, and add cosine learning-rate decay.
2. **Full-scale labels.** The 28 train layouts are in `failbench/cluster/distill_labels.sbatch`
   (about 14 distinct scenes plus their `_swap`/`_mirror` variants, and 6 households), 60 s
   each, both drivers.
   - **Decision pending:** the full list includes **garden, crowd and hall**, the
     closed-loop held-out set.
   - Recommended: **(a)** leave them out (25 layouts) so the "unseen layouts" claim stays
     clean.
   - Alternative: **(b)** train on all 28 and test only on lobby, side_crowd and the probes.
   - **Cost:** about 6.5 h serial on an A100 (~$14), or ~$6–8 with 3 parallel runs. The
     Runpod setup and notes are in the earlier session; pod `hs8aop8etahbzg` is stopped and
     its volume holds the repo. It needs `apt-get install libegl1 libgl1 libglvnd0` and the
     venv in `/root/venv`.
3. Retrain, then rerun the closed loop on the held-out households × 4 seeds, with paired
   error bars.
4. Only if a gap remains: one DAgger round (student-driven relabelling).
5. Later:
   - v2 inputs: real-robot-like elevation with holes and noise, and severity from a static
     map plus person detections;
   - a C++ port for `dynamics_nav` (see `REAL_ROBOT_INTEGRATION.md`).

## 8. Code state

- **Committed:** 44ad0de (`--distill-cheap`).
- **Uncommitted** (make check clean, failbench tests 267 passed):
  - `run_mppi --live-map student`, which draws the student's 4 layers in the live viewer.
    Each known cell sits at its terrain height, and collision cells are coloured by severity
    (`_student_tiles`). Its test is in `test_distill.py`.
  - The live label now says "distilled student" instead of "full critic".
  - `context` is bound per cycle.
- **Visuals:** `benchmark_results/failbench/distill/viz/` (made by `poc_scripts/viz_student.py`).
  - One figure per layout: the 4 input layers, candidates coloured by teacher vs student
    risk, and a scatter.
  - One mp4 per layout following one robot.
  - Layouts: door probe, side_crowd, loft (the last one is a training layout, shown for its
    terrain).
- **Live viewer:**

```sh
uv run python -m failbench.scripts.run_mppi --checkpoint-file policies/go2_him_rough_original_7200/model.pt \
  --output OUT --planner nav2 --nav2-profile loose_path --sweep-map oracle --risk-critic \
  --risk.faults FL_hip_joint:limp FR_hip_joint:limp FL_calf_joint:lock FR_calf_joint:lock \
    RL_thigh_joint:limp RR_thigh_joint:limp RL_thigh_joint:lock RR_thigh_joint:lock \
  --model benchmark_results/failbench/models/impact_v5_p1.pt --risk.weight 1 \
  --distilled-critic benchmark_results/failbench/distill/models/poc_v1/last.pt --no-fault-aware \
  --family priced --fault-place-frac 0.15 0.85 --fault-timeout-s 30 --fault-window-s 3.0 \
  --post-fault replan --duration-s 40 --terrain house_crowd --seed 2 --num-envs 1 \
  --map-log-every 0 --live --realtime --live-map student
```

- **Data:** everything under `benchmark_results/` is untracked; never commit it.
- **Scripts:** `poc_scripts/` holds copies of the session's scratch scripts.
  `eval_student.py` and `viz_student.py` need `PYTHONPATH=$PWD`.
