"""FIM-Nav pipeline overview: four panels, Go2, no numbers (paper and project page).

Offline: (1) failure data generation -> (2) the failure-conditioned kinodynamic
model, trained on it (kept compact here; the paper has its own model figure) ->
(3) the teacher (that model, frozen) imagines every failure for every candidate and
the student critic is trained on its damage labels, reusing the model's context
encoder (frozen). Online: (4) FIM-MPPI adds the student's damage cost to MPPI's
own critics. Snowflake = frozen, flame = trained.

Assets (assets/): p1_top.png and p1_strip.png are crops of the earlier overview's
renders; deploy.png is a real student run in the showcase house (render_deploy.py);
robot_top.png is the Go2 top view. The teacher's map, damage labels and the
student's bars come from the student figure's recorded decision
(../student/assets/decision.npz).

  uv run python failbench/paper_figures/pipeline/fig_pipeline.py [out_dir]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import (
  Circle,
  Ellipse,
  FancyArrowPatch,
  FancyBboxPatch,
  PathPatch,
  Polygon,
)
from matplotlib.path import Path as MPath
from scipy.ndimage import rotate

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
S = np.load(HERE.parent / "student/assets/decision.npz")
OBJ = json.loads(str(S["objects"]))
IN_VIEW = set(S["ids"].tolist())

plt.rcParams.update(
  {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "pdf.fonttype": 42,
  }
)

# ----- palette --------------------------------------------------------------------
T1, T2, T3 = "#1a1a1a", "#3d3d3d", "#7a7a7a"
LINE = "#b9b9b9"
P_BG = {1: "#fbf1e8", 2: "#eaf1fa", 3: "#f1eef8", 4: "#eaf5ee"}
ACC = {1: "#d9772b", 2: "#3f74c4", 3: "#7d6bb8", 4: "#3e9c63"}
CTX, CTX_E = "#ececec", "#8f8f8f"
PLAN, PLAN_E = "#d9efe0", "#3e9c63"
FAIL, FAIL_E, FAIL_D = "#fde3cc", "#de7f2e", "#d0342c"
OUT_C, OUT_E = "#dbe7f7", "#3f74c4"
MEM, MEM_E = "#e3def4", "#7d6bb8"
FROZEN, TRAINED = "#2f80c9", "#e8590c"
CLASS = {"person": "#e08a3c", "glass": "#3fa7c9", "box": "#9a6b3f", "wall": "#a3a3a3"}
HEAT = LinearSegmentedColormap.from_list(
  "heat", ["#f7f7f5", "#f6d2a8", "#e8873a", "#c9302c", "#7a1414"]
)
COST = LinearSegmentedColormap.from_list(
  "cost", ["#3e9c63", "#9fd0a8", "#f2d27e", "#e8873a", "#c9302c"]
)

FW, FH = 7.6, 2.2
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, FW * 100)
ax.set_ylim(0, FH * 100)
ax.set_axis_off()


def frac(x0, y0, w, h):
  """Canvas units -> figure fractions for add_axes."""
  return (x0 / (FW * 100), y0 / (FH * 100), w / (FW * 100), h / (FH * 100))


def rbox(x0, y0, w, h, fc="white", ec=LINE, lw=0.6, r=3.0, z=1.0, ls="-"):
  ax.add_patch(
    FancyBboxPatch(
      (x0, y0),
      w,
      h,
      boxstyle=f"round,pad=0,rounding_size={r}",
      fc=fc,
      ec=ec,
      lw=lw,
      ls=ls,
      zorder=z,
    )
  )


def label(x, y, s, fs=5.6, c=T2, ha="center", va="center", w="normal", z=10, **kw):
  return ax.text(
    x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **kw
  )


def arrow(p, q, c=T2, lw=0.6, ms=4.0, z=6, ls="-", rad=0.0):
  ax.add_patch(
    FancyArrowPatch(
      p,
      q,
      arrowstyle="-|>",
      mutation_scale=ms,
      color=c,
      lw=lw,
      ls=ls,
      shrinkA=0,
      shrinkB=0,
      zorder=z,
      connectionstyle=f"arc3,rad={rad}",
    )
  )


def tokens(x0, y, fc, ec, n, w=5.5, h=7.5, gap=2.2):
  fcs = fc if isinstance(fc, list) else [fc] * n
  ecs = ec if isinstance(ec, list) else [ec] * n
  for i in range(n):
    rbox(x0 + i * (w + gap), y - h / 2, w, h, fc=fcs[i], ec=ecs[i], lw=0.6, r=1.5, z=6)
  return x0 + n * (w + gap) - gap


def pill(x, y, s, ec, fc="white", fs=5.0, w=30, h=9.5, c=T1, z=4):
  rbox(x - w / 2, y - h / 2, w, h, fc=fc, ec=ec, lw=0.7, r=h / 2, z=z)
  label(x, y, s, fs=fs, c=c, z=z + 1)
  return x - w / 2, x + w / 2


def tint(c, k=0.18):
  return tuple(k * v + (1 - k) for v in to_rgb(c))


# ----- icons: frozen (snowflake) and trained (flame) ------------------------------
def snowflake(x, y, r=3.0, c=FROZEN, z=12, disc=True):
  if disc:
    ax.add_patch(Circle((x, y), r * 1.35, fc="white", ec=c, lw=0.55, zorder=z))
  for a in np.radians([90, 30, 150]):
    d = np.array([np.cos(a), np.sin(a)]) * r
    ax.plot(
      [x - d[0], x + d[0]],
      [y - d[1], y + d[1]],
      color=c,
      lw=0.7,
      zorder=z + 1,
      solid_capstyle="round",
    )
    for sgn in (1, -1):
      m = np.array([x, y]) + sgn * d * 0.58
      base = np.arctan2(sgn * d[1], sgn * d[0])
      for da in (0.8, -0.8):
        e = m + 0.4 * r * np.array([np.cos(base + da), np.sin(base + da)])
        ax.plot(
          [m[0], e[0]],
          [m[1], e[1]],
          color=c,
          lw=0.55,
          zorder=z + 1,
          solid_capstyle="round",
        )


_FL = np.array(
  [
    (0, -1),
    (-0.85, -1),
    (-0.9, -0.05),
    (-0.38, 0.5),
    (-0.12, 0.78),
    (-0.2, 1.0),
    (0.08, 1.2),
    (0.3, 0.82),
    (0.85, 0.52),
    (0.78, -0.2),
    (0.72, -0.82),
    (0.42, -1),
    (0, -1),
  ]
)
_FC = [MPath.MOVETO] + [MPath.CURVE4] * 12


def flame(x, y, r=3.0, c=TRAINED, z=12, disc=True):
  if disc:
    ax.add_patch(Circle((x, y), r * 1.35, fc="white", ec=c, lw=0.55, zorder=z))
  for k, col in ((0.95, c), (0.5, "#ffb347")):
    v = _FL * [0.8 * r * k, r * k] + [x, y - 0.35 * r * (1 - k) - 0.05 * r]
    ax.add_patch(PathPatch(MPath(v, _FC), fc=col, ec="none", zorder=z + 1))


# ----- pictures and the recorded decision -----------------------------------------
def picture(path, x0, y0, w, z=3, crop=None):
  im = plt.imread(path)
  if crop is not None:
    im = im[crop[1] : crop[3], crop[0] : crop[2]]
  h = w * im.shape[0] / im.shape[1]
  a = fig.add_axes(frac(x0, y0, w, h))
  a.imshow(im, interpolation="lanczos", aspect="auto")
  a.set_xticks([])
  a.set_yticks([])
  a.set_zorder(z)
  for sp in a.spines.values():
    sp.set_edgecolor(LINE)
    sp.set_linewidth(0.6)
  return h


TOP = plt.imread(A / "robot_top.png")


def go2(a, x, y, yaw, length=0.62, z=8):
  pre = TOP.copy()
  pre[..., :3] *= pre[..., 3:]
  im = np.clip(rotate(pre, np.degrees(yaw), reshape=True, order=1, cval=0.0), 0, 1)
  im[..., :3] /= np.maximum(im[..., 3:], 1e-3)
  s = length / TOP.shape[1]
  w, h = np.size(im, 1) * s, np.size(im, 0) * s
  a.imshow(
    np.clip(im, 0, 1),
    extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2),
    zorder=z,
    interpolation="lanczos",
  )


def footprint(o):
  cx, cy = o["center"][:2]
  hx, hy = o["half"][0], o["half"][1]
  if o.get("shape") == "capsule":
    t = np.linspace(0, 2 * np.pi, 40)
    return np.stack([cx + hx * np.cos(t), cy + hx * np.sin(t)], -1)
  c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
  p = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
  return p @ np.array([[c, s], [-s, c]]) + [cx, cy]


def teacher_map(x0, y0, w, h, view):
  """The recorded decision in the robot's frame: objects, the candidate fan by the
  teacher's cost, and a few candidates' imagined throws (grey)."""
  a = fig.add_axes(frac(x0, y0, w, h))
  a.set_zorder(3)
  px, py, yaw = S["pose"]
  rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

  def local(p):
    return (np.asarray(p)[..., :2] - [px, py]) @ rot

  for o in OBJ:
    col = CLASS.get(o["class"], CLASS["box"])
    al = 1.0 if o["id"] in IN_VIEW else 0.35
    fp = local(footprint(o))
    a.add_patch(Polygon(fp, fc=col, ec="none", alpha=0.3 * al, zorder=2))
    a.add_patch(Polygon(fp, fc="none", ec=col, lw=0.6, alpha=al, zorder=3))
  cost = S["cost_ent"]
  rank = np.empty(len(cost))
  rank[np.argsort(cost)] = np.linspace(0, 1, len(cost))
  for j in np.argsort(cost)[::-1][::5]:
    a.plot(*local(S["paths"][j]).T, color=COST(rank[j]), lw=0.4, alpha=0.9, zorder=5)
  for tw in S["throw_world"]:
    for f in range(tw.shape[0]):
      a.plot(*local(tw[f]).T, color="#444444", lw=0.35, alpha=0.45, zorder=6)
  go2(a, 0, 0, 0, length=0.6, z=8)
  a.set_xlim(*view[:2])
  a.set_ylim(*view[2:])
  a.set_xticks([])
  a.set_yticks([])
  a.set_facecolor("white")
  for sp in a.spines.values():
    sp.set_edgecolor(LINE)
    sp.set_linewidth(0.5)


# ===== layout ======================================================================
X = {1: 4, 2: 179, 3: 329, 4: 569}
W = {1: 165, 2: 140, 3: 230, 4: 187}
PY0, PY1 = 4, 199
TY = 189  # title row


def panel(n, title):
  x0, w = X[n], W[n]
  rbox(x0, PY0, w, PY1 - PY0, fc=P_BG[n], ec="none", r=5, z=0.5)
  ax.add_patch(Circle((x0 + 9, TY), 5.0, fc=ACC[n], ec="none", zorder=5))
  label(x0 + 9, TY - 0.2, str(n), fs=5.8, c="white", w="bold")
  label(x0 + 17.5, TY, title, fs=6.6, c=T1, w="bold", ha="left")


def band(xa, xb, text):
  y = 211
  ax.plot([xa, xb], [y, y], color="#a0a0a0", lw=0.6, zorder=2)
  for x in (xa, xb):
    ax.plot([x, x], [y - 3, y], color="#a0a0a0", lw=0.6, zorder=2)
  label(
    (xa + xb) / 2,
    y,
    text,
    fs=5.0,
    c=T3,
    w="bold",
    bbox={"fc": "white", "ec": "none", "pad": 1.8},
  )


band(X[1] + 2, X[3] + W[3] - 2, "OFFLINE  ·  simulation and training")
band(X[4] + 2, X[4] + W[4] - 2, "ONLINE  ·  on the robot")
for n in (1, 2, 3):
  xa, xb = X[n] + W[n], X[n + 1]
  ax.add_patch(
    Polygon(
      [(xa + 2.5, 97), (xb - 2.5, 103), (xa + 2.5, 109)],
      closed=True,
      fc="#5a5a5a",
      ec="none",
      zorder=3,
    )
  )

# ===== (1) Failure data generation =================================================
panel(1, "Failure data generation")
L, R = X[1] + 5, X[1] + W[1] - 5
picture(A / "p1_top.png", L, 97, R - L)
cx = [L + (R - L) * (k + 0.5) / 4 for k in range(4)]
for x, s in zip(cx, ("locked", "weak", "limp", "healthy"), strict=True):
  e = PLAN_E if s == "healthy" else FAIL_D
  pill(x, 87.5, s, e, fc=tint(e), w=33, fs=5.2)
picture(A / "p1_strip.png", L, 37, R - L)
# A dataset glyph and what one sample is.
gx, gy = L + 5, 17
for k in range(3):
  yb = gy + 4.2 * k
  ax.add_patch(
    Polygon(
      [(gx - 4.2, yb), (gx - 4.2, yb + 3.5), (gx + 4.2, yb + 3.5), (gx + 4.2, yb)],
      fc=tint(FAIL_D, 0.22),
      ec="none",
      zorder=4 + k,
    )
  )
  ax.add_patch(
    Ellipse((gx, yb), 8.4, 2.6, fc=tint(FAIL_D, 0.22), ec=FAIL_D, lw=0.55, zorder=4 + k)
  )
  ax.plot([gx - 4.2, gx - 4.2], [yb, yb + 3.5], color=FAIL_D, lw=0.55, zorder=4 + k)
  ax.plot([gx + 4.2, gx + 4.2], [yb, yb + 3.5], color=FAIL_D, lw=0.55, zorder=4 + k)
ax.add_patch(
  Ellipse((gx, gy + 12.6), 8.4, 2.6, fc="white", ec=FAIL_D, lw=0.55, zorder=8)
)
label(
  L + 13, 26, "(context, plan, failure)  →  (drift, velocity)", fs=5.3, c=T1, ha="left"
)
label(L + 13, 16, "simulated failure rollouts", fs=4.8, c=T3, ha="left")

# ===== (2) Failure-conditioned kinodynamic model (compact) =========================
panel(2, "Kinodynamic model")
L, R = X[2] + 6, X[2] + W[2] - 6
label(X[2] + 17.5, TY - 9, "failure-conditioned", fs=5.0, c=T3, ha="left")
# Output: post-failure trunk motion against the plan.
BY0, BY1 = 104, 170
rbox(L, BY0, R - L, BY1 - BY0, fc="white", ec=OUT_E, lw=0.8, r=3, z=2)
label(L + 4, BY1 - 6.5, "post-failure trunk motion", fs=5.2, c=T1, w="bold", ha="left")
ry = 146
ra = fig.add_axes(frac(L + 4, ry - 5, 20, 10))
ra.imshow(TOP, interpolation="lanczos", aspect="auto")
ra.set_axis_off()
ra.set_zorder(4)
x = np.linspace(L + 25, R - 10, 60)
s = (x - x[0]) / (x[-1] - x[0])
ax.plot(
  [x[0], R - 5], [ry, ry + 5], color="#8a8a8a", lw=0.9, ls=(0, (3.5, 2.2)), zorder=4
)
label(R - 8, ry + 9.5, "plan", fs=4.8, c=T3)
dy = ry - 20 * s**1.8 + 2 * s
for k, f in enumerate((0.3, 0.55, 0.78, 1.0)):
  i = int(f * (len(x) - 1))
  ax.add_patch(
    Ellipse(
      (x[i], dy[i]),
      5 + 5.5 * k,
      3.4 + 2.8 * k,
      angle=-20 * f,
      fc=FAIL_D,
      ec="none",
      alpha=0.14,
      zorder=4,
    )
  )
ax.plot(x, dy, color=FAIL_D, lw=1.4, zorder=5, solid_capstyle="round")
for f in (0.3, 0.55, 0.78):
  i = int(f * (len(x) - 1))
  arrow((x[i], dy[i]), (x[i + 4], dy[i + 4]), c=T1, lw=0.5, ms=3.4, z=7)
label(L + 4, BY0 + 8, r"drift $\pm\,\sigma$", fs=5.4, c=FAIL_D, w="bold", ha="left")
label(L + 33, BY0 + 8, "and velocity, per future step", fs=4.6, c=T2, ha="left")
# The model.
MY0, MY1 = 68, 90
rbox(L, MY0, R - L, MY1 - MY0, fc="#f3f3f3", ec="#a9a9a9", lw=0.7, r=3, z=2)
label((L + R) / 2, (MY0 + MY1) / 2 + 3.5, "Transformer", fs=6.4, c=T1, w="bold")
label((L + R) / 2, (MY0 + MY1) / 2 - 4.5, "trained on 1", fs=4.6, c=T3)
flame(R - 1, MY1 - 1, r=2.8)
arrow(((L + R) / 2, MY1), ((L + R) / 2, BY0), lw=0.7, ms=4.5)
# Inputs.
gw = (R - L - 8) / 3
for g, (name, sub, fc, ec) in enumerate(
  (
    ("context", "state\nhistory", CTX, CTX_E),
    ("plan", "future\ncommands", PLAN, PLAN_E),
    ("failure", "joint\nand type", FAIL, FAIL_E),
  )
):
  gx = L + g * (gw + 4)
  rbox(gx, 14, gw, 38, fc=fc, ec=ec, lw=0.7, r=3, z=2)
  label(gx + gw / 2, 42, name, fs=5.6, c=T1, w="bold")
  label(gx + gw / 2, 27, sub, fs=4.7, c=T2, linespacing=1.15)
  arrow((gx + gw / 2, 52), (gx + gw / 2, MY0), lw=0.55, ms=3.6)

# ===== (3) Distilled impact critic ================================================
panel(3, "Distilled impact critic")
L, R = X[3] + 6, X[3] + W[3] - 6
# Teacher: the panel-2 model, frozen, imagines every failure for every candidate.
TX0, TX1, TY0, TY1 = L, L + 128, 108, 180
rbox(TX0, TY0, TX1 - TX0, TY1 - TY0, fc="white", ec="#a9a9a9", lw=0.6, r=3, z=1.5)
label(TX0 + 4, TY1 - 6.5, "teacher", fs=5.8, c=T1, w="bold", ha="left")
label(TX0 + 35, TY1 - 6.5, "model 2 imagines every failure", fs=4.6, c=T3, ha="left")
snowflake(TX1 - 1, TY1 - 1, r=2.6)
teacher_map(TX0 + 3, TY0 + 3, TX1 - TX0 - 6, TY1 - TY0 - 16, (-0.45, 4.02, -1.1, 0.95))
# Damage labels: candidates (rows) x failures (columns).
pf = S["per_fault_ent"]
order = np.argsort(S["cost_ent"])[::-1][::6]
HX0, HX1, HY0, HY1 = R - 66, R - 22, 116, 170
hm = fig.add_axes(frac(HX0, HY0, HX1 - HX0, HY1 - HY0))
hm.imshow(
  pf[order] / pf.max(),
  cmap=HEAT,
  vmin=0,
  vmax=1,
  aspect="auto",
  interpolation="nearest",
)
hm.set_xticks([])
hm.set_yticks([])
for sp in hm.spines.values():
  sp.set_edgecolor(LINE)
  sp.set_linewidth(0.5)
label((HX0 + HX1) / 2, HY1 + 6.5, "damage labels", fs=5.4, c=T1, w="bold")
label(HX1 + 5, (HY0 + HY1) / 2, "candidates", fs=4.6, c=T3, rotation=-90)
label((HX0 + HX1) / 2, HY0 - 4.5, "failures", fs=4.6, c=T3)
arrow((TX1 + 2.5, 143), (HX0 - 2.5, 143), lw=0.7, ms=4.5)
# Student: context (through the frozen encoder), objects, candidates -> attention.
SY0, SY1 = 10, 98
rbox(L, SY0, R - L, SY1 - SY0, fc="white", ec=MEM_E, lw=0.8, r=3, z=1.5)
label(L + 4, SY1 - 7, "student", fs=5.8, c=MEM_E, w="bold", ha="left")
label(
  L + 4,
  SY0 + 6.5,
  "every candidate scored in one pass, no imagining",
  fs=4.6,
  c=T3,
  ha="left",
)
AX0, AX1 = L + 104, L + 146
rows = ((76, "context"), (59, "objects"), (42, "candidates"))
for y, name in rows:
  label(L + 4, y, name, fs=5.2, c=T2, ha="left")
  if name == "context":
    ex0 = L + 45
    ax.add_patch(
      Polygon(
        [(ex0, y - 5.5), (ex0, y + 5.5), (ex0 + 16, y + 3.2), (ex0 + 16, y - 3.2)],
        fc=CTX,
        ec=CTX_E,
        lw=0.6,
        zorder=6,
      )
    )
    label(ex0 + 7.5, y, "enc.", fs=4.4, c=T2, z=7)
    snowflake(ex0 + 16, y + 6, r=2.2)
    arrow((ex0 + 16, y), (ex0 + 23, y), lw=0.45, ms=3)
    x1 = tokens(ex0 + 24, y, MEM, MEM_E, 1)
    label(ex0 + 8, y - 9.5, "from model 2", fs=4.2, c=T3)
  elif name == "objects":
    cls = ("person", "glass", "box", "person")
    x1 = tokens(
      L + 45, y, [tint(CLASS[c], 0.35) for c in cls], [CLASS[c] for c in cls], 4
    )
  else:
    x1 = tokens(L + 45, y, PLAN, PLAN_E, 4)
  arrow((x1 + 1.5, y), (AX0, y), lw=0.45, ms=3)
rbox(AX0, 30, AX1 - AX0, 56, fc=tint(MEM_E, 0.14), ec=MEM_E, lw=0.7, r=3, z=2)
label(
  (AX0 + AX1) / 2,
  58,
  "self- and\ncross-\nattention",
  fs=5.2,
  c=T1,
  linespacing=1.15,
)
flame(AX1 - 1, 85, r=2.6)
# Output: damage per failure for one candidate.
j = int(np.argsort(S["cost_ent"])[-1])
stu = S["per_fault_student"][j]
BX0, BX1, BYb, BYt = AX1 + 9, R - 5, 40, 70
ba = fig.add_axes(frac(BX0, BYb, BX1 - BX0, BYt - BYb))
ba.bar(np.arange(len(stu)), stu, color=OUT_E, alpha=0.8, width=0.72)
ba.set_xticks([])
ba.set_yticks([])
for sp in ("top", "right", "left"):
  ba.spines[sp].set_visible(False)
ba.spines["bottom"].set_linewidth(0.5)
ba.patch.set_alpha(0)
arrow((AX1, 56), (BX0 - 1.5, 56), lw=0.45, ms=3)
label((BX0 + BX1) / 2, 33, "damage per failure", fs=4.8, c=T1)
arrow(
  ((HX0 + HX1) / 2, HY0 - 9),
  ((BX0 + BX1) / 2, BYt + 3),
  c=FAIL_E,
  lw=0.8,
  ls=(0, (3, 2)),
)
label((HX0 + HX1) / 2 + 3, 102.5, "supervises", fs=4.8, c=FAIL_E, ha="left")

# ===== (4) FIM-MPPI ===============================================================
panel(4, "FIM-MPPI")
L, R = X[4] + 6, X[4] + W[4] - 6
# Legend for the whole figure, in the title row.
snowflake(R - 60, TY, r=2.4)
label(R - 54.5, TY, "frozen", fs=5.2, c=T2, ha="left")
flame(R - 25, TY, r=2.4)
label(R - 19.5, TY, "trained", fs=5.2, c=T2, ha="left")
h = picture(A / "deploy.png", L, 64, R - L, crop=(0, 175, 1300, 1000))
lg = fig.add_axes(frac(L + 3, 64 + h - 18, 86, 15))
lg.set_zorder(9)
lg.set_xticks([])
lg.set_yticks([])
for sp in lg.spines.values():
  sp.set_edgecolor(LINE)
  sp.set_linewidth(0.5)
lg.imshow(np.linspace(0, 1, 64)[None], cmap=COST, aspect="auto", extent=(3, 38, 3, 5.6))
lg.text(3, 10.5, "candidates by damage cost", fontsize=4.7, color=T1, va="center")
lg.text(41, 4.3, "low → high", fontsize=4.5, color=T3, va="center")
lg.set_xlim(0, 86)
lg.set_ylim(0, 15)
# Cost: MPPI's own critics plus the student's damage cost.
rbox(L, 10, R - L, 47, fc="white", ec=LINE, lw=0.6, r=3, z=1.5)
label(L + 4, 50.5, "cost of each candidate", fs=4.8, c=T3, ha="left")
a0, a1 = pill(L + 25, 37, "MPPI critics", "#9a9a9a", w=42, fs=5.0)
label(a1 + 4.5, 37, "+", fs=6.6, c=T1)
b0, b1 = pill(a1 + 34, 37, "damage cost", FAIL_D, fc=tint(FAIL_D), w=50, fs=5.0)
snowflake(b1 - 1.5, 42.5, r=2.1)
arrow((b1 + 2.5, 37), (b1 + 11, 37), lw=0.8, ms=4)
pill(
  (b1 + 11 + R - 4) / 2,
  37,
  "update",
  PLAN_E,
  fc=tint(PLAN_E),
  w=R - 4 - b1 - 13,
  fs=5.0,
)
label((L + R) / 2, 20, "the student's damage cost is the only critic", fs=4.8, c=T3)
label((L + R) / 2, 13.5, "added to stock MPPI", fs=4.8, c=T3)

for ext in ("pdf", "png"):
  fig.savefig(OUT / f"fig_pipeline.{ext}", dpi=400 if ext == "png" else None)
print("saved", OUT)
