"""FIM-Nav pipeline overview, four panels, Go2, no numbers (paper and project page).

(1) Failure data generation: failures injected into the walking robot on varied
floors -> (context, plan, failure) -> (drift, velocity) samples.
(2) Failure-conditioned kinodynamic model: state-history context, the plan's
commands and the failure -> a transformer -> per-step drift +/- sigma and velocity.
(3) Distilled impact critic: the teacher imagines each failure's throw for every
candidate (damage labels); the student reads the context, the objects in view and
the candidates and predicts that damage in one pass.
(4) FIM-MPPI: the student's damage cost joins MPPI's own critics (the render is a
real student run in the showcase house, candidates coloured by that cost).

Assets (assets/): p1_top.png, p1_strip.png and teacher_imagine.png are crops of the
earlier overview's renders; deploy.png comes from render_deploy.py; robot_top.png is
the Go2 top view. The damage labels and bars come from the student figure's recorded
decision (../student/assets/decision.npz).

  uv run python failbench/paper_figures/pipeline/fig_pipeline.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
S = np.load(HERE.parent / "student/assets/decision.npz")

plt.rcParams.update(
  {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}
)
plt.rcParams["pdf.fonttype"] = 42

T1, T2, T3 = "#111111", "#333333", "#777777"
ARROW = "#333333"
# Panel tints and the colour of each kind of thing, shared with the student figure.
P_DATA, P_MODEL, P_CRITIC, P_MPPI = "#fde8d7", "#dce8f7", "#ece8f6", "#dff0e5"
CTX, CTX_E = "#e6e6e6", "#8a8a8a"
PLAN, PLAN_E = "#d4ecdc", "#3e9c63"
FAIL, FAIL_E, FAIL_D = "#fde1c8", "#de7f2e", "#d0342c"
OUT_C, OUT_E = "#d6e4f5", "#3f74c4"
MEM, MEM_E = "#e1dcf2", "#7d6bb8"
DEC_E = "#8a7bbd"
CLASS = {"person": "#e08a3c", "glass": "#3fa7c9", "box": "#9a6b3f"}
HEAT = LinearSegmentedColormap.from_list(
  "heat", ["#f7f7f5", "#f6d2a8", "#e8873a", "#c9302c", "#7a1414"]
)
COST = LinearSegmentedColormap.from_list(
  "cost", ["#3e9c63", "#9fd0a8", "#f2d27e", "#e8873a", "#c9302c"]
)

FW, FH = 7.6, 2.05
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, FW * 100)
ax.set_ylim(0, FH * 100)
ax.set_axis_off()


def rbox(x0, y0, w, h, fc="white", ec="#999999", lw=0.8, r=4.0, z=1.0, ls="-"):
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


def label(x, y, s, fs=6.0, c=T2, ha="center", va="center", w="normal", z=10, **kw):
  return ax.text(
    x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **kw
  )


def arrow(p, q, c=ARROW, lw=0.7, ms=5.0, z=6, ls="-", rad=0.0):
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


def pill(x, y, s, ec, fc="white", fs=5.4, w=None, h=10, c=T1):
  """A rounded tag centred at (x, y); its width follows the text unless given."""
  w = w if w is not None else 4.5 + 2.55 * len(s) * fs / 5.4
  rbox(x - w / 2, y - h / 2, w, h, fc=fc, ec=ec, lw=0.7, r=h / 2, z=4)
  label(x, y, s, fs=fs, c=c)
  return x - w / 2, x + w / 2


def tokens(x0, y, fcs, ecs, w=6, h=8, gap=2.5):
  for i, (fc, ec) in enumerate(zip(fcs, ecs, strict=True)):
    rbox(x0 + i * (w + gap), y - h / 2, w, h, fc=fc, ec=ec, lw=0.6, r=1.6, z=6)
  return x0 + len(fcs) * (w + gap) - gap


def picture(path, x0, y0, w, z=3, crop=None):
  """An image at (x0, y0), ``w`` wide, its height from its aspect; framed."""
  im = plt.imread(path)
  if crop is not None:
    im = im[crop[1] : crop[3], crop[0] : crop[2]]
  h = w * im.shape[0] / im.shape[1]
  a = fig.add_axes((x0 / (FW * 100), y0 / (FH * 100), w / (FW * 100), h / (FH * 100)))
  a.imshow(im, interpolation="lanczos", aspect="auto")
  a.set_xticks([])
  a.set_yticks([])
  a.set_zorder(z)
  for sp in a.spines.values():
    sp.set_edgecolor("#9a9a9a")
    sp.set_linewidth(0.6)
  return h


def panel(x0, w, n, title, fc):
  rbox(x0, 4, w, FH * 100 - 8, fc=fc, ec="none", r=6, z=0.5)
  ax.add_patch(Circle((x0 + 9, 192.5), 5.2, fc=T1, ec="none", zorder=5))
  label(x0 + 9, 192.3, str(n), fs=6.2, c="white", w="bold")
  label(x0 + 18, 192.5, title, fs=6.7, c=T1, w="bold", ha="left")


def tint(c, k=0.35):
  return tuple(k * v + (1 - k) for v in to_rgb(c))


X1, W1 = 4, 165
X2, W2 = X1 + W1 + 10, 210
X3, W3 = X2 + W2 + 10, 180
X4, W4 = X3 + W3 + 10, 165
for xa, xb in ((X1 + W1, X2), (X2 + W2, X3), (X3 + W3, X4)):
  arrow((xa + 1.5, 104), (xb - 1.0, 104), c=T1, lw=1.4, ms=7)

# ===== (1) Failure data generation =================================================
panel(X1, W1, 1, "Failure data generation", P_DATA)
h = picture(A / "p1_top.png", X1 + 4, 100, W1 - 8)
cx = [X1 + 4 + (W1 - 8) * (k + 0.5) / 4 for k in range(4)]
for x, s in zip(cx, ("locked", "weak", "limp", "healthy"), strict=True):
  ok = s == "healthy"
  pill(
    x, 90.5, s, PLAN_E if ok else FAIL_D, fc=tint(PLAN_E if ok else FAIL_D, 0.15), w=34
  )
picture(A / "p1_strip.png", X1 + 4, 41, W1 - 8)
rbox(X1 + 4, 10, W1 - 8, 25, fc="white", ec="#b5b5b5", lw=0.6, r=3, z=2)
label(X1 + W1 / 2, 27, "simulated failure rollouts", fs=5.0, c=T3)
label(X1 + W1 / 2, 17, "(context, plan, failure)  →  (drift, velocity)", fs=5.6, c=T1)

# ===== (2) Failure-conditioned kinodynamic model ==================================
panel(X2, W2, 2, "Failure-conditioned kinodynamic model", P_MODEL)
L, R = X2 + 6, X2 + W2 - 6
# Output: the post-failure trunk motion against the plan.
BY0, BY1 = 132, 182
rbox(L, BY0, R - L, BY1 - BY0, fc=OUT_C, ec=OUT_E, lw=0.9, r=4, z=2)
label(L + 5, BY1 - 7, "post-failure trunk motion", fs=5.8, c=T1, w="bold", ha="left")
ry = 156
top = plt.imread(A / "robot_top.png")
ra = fig.add_axes(
  ((L + 5) / (FW * 100), (ry - 6) / (FH * 100), 26 / (FW * 100), 12 / (FH * 100))
)
ra.imshow(top, interpolation="lanczos", aspect="auto")
ra.set_axis_off()
ra.set_zorder(4)
x = np.linspace(L + 31, R - 40, 60)
s = (x - x[0]) / (x[-1] - x[0])
ax.plot(
  [x[0], R - 22], [ry, ry + 6], color="#666666", lw=1.0, ls=(0, (4, 2.5)), zorder=4
)
label(R - 18, ry + 9, "plan", fs=5.2, c=T3)
dy = ry - 18 * s**1.8 + 2.5 * s
ax.plot(x, dy, color=FAIL_D, lw=1.5, zorder=5, solid_capstyle="round")
for k, f in enumerate((0.3, 0.55, 0.78, 1.0)):
  i = int(f * (len(x) - 1))
  ax.add_patch(
    Ellipse(
      (x[i], dy[i]),
      7 + 7 * k,
      4 + 3.2 * k,
      angle=-18 * f,
      fc=FAIL_D,
      ec="none",
      alpha=0.16,
      zorder=4,
    )
  )
  if k < 3:
    j = min(i + 4, len(x) - 1)
    arrow((x[i], dy[i]), (x[j], dy[j]), c=T1, lw=0.6, ms=4, z=7)
label(R - 37, ry - 7, r"drift $\pm\,\sigma$", fs=6.0, c=FAIL_D, w="bold", ha="left")
label(R - 37, ry - 15, "velocity", fs=6.0, c=T1, ha="left")
# Output tokens, one per future step.
TY = 121
xs = np.linspace(L + 40, R - 50, 5)
for xk in xs:
  rbox(xk - 4, TY - 3.5, 8, 7, fc=OUT_C, ec=OUT_E, lw=0.6, r=1.6, z=6)
  arrow((xk, 113), (xk, TY - 3.5), lw=0.5, ms=3.5)
  arrow((xk, TY + 3.5), (xk, BY0), lw=0.5, ms=3.5)
label(R - 3, TY, r"$k = 1 \ldots H$", fs=5.2, c=T3, ha="right")
# Transformer.
rbox(L, 91, R - L, 22, fc="#eeeeee", ec="#a5a5a5", lw=0.8, r=4, z=2)
label((L + R) / 2, 105, "Transformer", fs=7.2, c=T1, w="bold")
label((L + R) / 2, 96, "all future steps in one pass", fs=5.2, c=T3)
# Inputs.
gw = (R - L - 12) / 3
for g, (name, sub, fc, ec) in enumerate(
  (
    ("Context", "state history", CTX, CTX_E),
    ("Plan", "future commands", PLAN, PLAN_E),
    ("Failure", "joint and type", FAIL, FAIL_E),
  )
):
  gx = L + g * (gw + 6)
  rbox(gx, 12, gw, 40, fc=fc, ec=ec, lw=0.8, r=3, z=2)
  label(gx + gw / 2, 39, name, fs=6.6, c=T1)
  label(gx + gw / 2, 27, sub, fs=5.0, c=T2)
  if name == "Plan":
    label(gx + gw / 2, 19, r"$(v_x, v_y, \omega_z)$", fs=5.0, c=T2)
  tx0 = gx + gw / 2 - 12.5
  tokens(tx0, 72, [fc] * 3, [ec] * 3, w=6, h=7, gap=3.5)
  for k in range(3):
    xk = tx0 + 3 + k * 9.5
    arrow((xk, 52), (xk, 68.5), lw=0.5, ms=3.5)
    arrow((xk, 75.5), (xk, 91), lw=0.5, ms=3.5)

# ===== (3) Distilled impact critic ================================================
panel(X3, W3, 3, "Distilled impact critic", P_CRITIC)
L, R = X3 + 5, X3 + W3 - 5
h = picture(A / "teacher_imagine.png", L, 118, 84)
label(
  L + 42,
  110,
  "teacher: imagines each failure\nfor every candidate",
  fs=4.9,
  c=T2,
  linespacing=1.1,
)
# Damage labels: candidates (rows) x failures (columns), dearest first.
pf = S["per_fault_ent"]
order = np.argsort(S["cost_ent"])[::-1][::6]
HX0, HX1, HY0, HY1 = R - 50, R - 14, 120, 176
ha_ = fig.add_axes(
  (
    HX0 / (FW * 100),
    HY0 / (FH * 100),
    (HX1 - HX0) / (FW * 100),
    (HY1 - HY0) / (FH * 100),
  )
)
ha_.imshow(
  pf[order] / pf.max(),
  cmap=HEAT,
  vmin=0,
  vmax=1,
  aspect="auto",
  interpolation="nearest",
)
ha_.set_xticks([])
ha_.set_yticks([])
for sp in ha_.spines.values():
  sp.set_edgecolor("#9a9a9a")
  sp.set_linewidth(0.5)
label((HX0 + HX1) / 2, HY1 + 6, "damage labels", fs=5.4, c=T1)
label(HX1 + 4, (HY0 + HY1) / 2, "candidates", fs=4.6, c=T3, rotation=-90)
label((HX0 + HX1) / 2, HY0 - 5, "failures", fs=4.6, c=T3)
arrow((L + 86, 151), (HX0 - 2, 151), lw=0.7)
# The student: context, objects and candidates -> attention -> damage per failure.
rbox(L, 10, R - L, 88, fc="white", ec=DEC_E, lw=0.8, r=4, z=1.5)
label(L + 5, 91, "student", fs=6.0, c=MEM_E, w="bold", ha="left")
label(L + 5, 16, "no imagining at run time", fs=5.0, c=T3, ha="left")
rows = (
  (78, "context", [MEM], [MEM_E]),
  (
    60,
    "objects",
    [tint(CLASS[c]) for c in ("person", "glass", "person")],
    [CLASS[c] for c in ("person", "glass", "person")],
  ),
  (42, "candidates", [PLAN] * 3, [PLAN_E] * 3),
)
AX0, AX1 = L + 84, L + 116
for y, name, fcs, ecs in rows:
  label(L + 5, y, name, fs=5.0, c=T2, ha="left")
  x1 = tokens(L + 42, y, fcs, ecs, w=6, h=7, gap=2.5)
  arrow((x1 + 1.5, y), (AX0, y), lw=0.5, ms=3.5)
label(L + 41, 70.5, "frozen encoder", fs=4.2, c=T3, ha="left")
rbox(AX0, 30, AX1 - AX0, 58, fc="#ece8f6", ec=DEC_E, lw=0.7, r=3, z=2)
label(
  (AX0 + AX1) / 2, 63, "self- and\ncross-\nattention", fs=5.2, c=T1, linespacing=1.1
)
# Damage per failure for one candidate: student bars.
j = int(np.argsort(S["cost_ent"])[-1])
stu = S["per_fault_student"][j]
BX0, BX1, BYb, BYt = AX1 + 8, R - 4, 40, 72
ba = fig.add_axes(
  (
    BX0 / (FW * 100),
    BYb / (FH * 100),
    (BX1 - BX0) / (FW * 100),
    (BYt - BYb) / (FH * 100),
  )
)
ba.bar(np.arange(len(stu)), stu, color=OUT_E, alpha=0.75, width=0.7)
ba.set_xticks([])
ba.set_yticks([])
for sp in ("top", "right", "left"):
  ba.spines[sp].set_visible(False)
ba.spines["bottom"].set_linewidth(0.5)
ba.patch.set_alpha(0)
arrow((AX1, 56), (BX0 - 1, 56), lw=0.5, ms=3.5)
label((BX0 + BX1) / 2, 33, "damage per\nfailure", fs=4.9, c=T1, linespacing=1.05)
arrow(
  ((HX0 + HX1) / 2, HY0 - 10),
  ((BX0 + BX1) / 2, BYt + 3),
  c=FAIL_E,
  lw=0.8,
  ls=(0, (3, 2)),
  rad=0.0,
)
label(
  (HX0 + HX1) / 2 - 4,
  103,
  "trained on the labels",
  fs=4.8,
  c=FAIL_E,
  ha="right",
)

# ===== (4) FIM-MPPI ===============================================================
panel(X4, W4, 4, "FIM-MPPI", P_MPPI)
L, R = X4 + 4, X4 + W4 - 4
h = picture(A / "deploy.png", L, 61, R - L)
# Legend: candidates coloured by the student's damage cost.
lg = fig.add_axes(
  ((L + 3) / (FW * 100), (61 + h - 20) / (FH * 100), 84 / (FW * 100), 17 / (FH * 100))
)
lg.set_zorder(9)
lg.set_xlim(0, 84)
lg.set_ylim(0, 17)
lg.set_xticks([])
lg.set_yticks([])
for sp in lg.spines.values():
  sp.set_edgecolor("#b5b5b5")
  sp.set_linewidth(0.5)
lg.text(3, 12, "candidates by damage cost", fontsize=4.6, color=T1, va="center")
lg.imshow(
  np.linspace(0, 1, 64)[None], cmap=COST, aspect="auto", extent=(3, 38, 3.5, 6.5)
)
lg.text(41, 5, "low → high", fontsize=4.4, color=T3, va="center")
lg.set_xlim(0, 84)
lg.set_ylim(0, 17)
rbox(L, 10, R - L, 44, fc="white", ec="#b5b5b5", lw=0.6, r=3, z=2)
a0, a1 = pill(L + 24, 38, "MPPI critics", "#9a9a9a", w=42, fs=4.7)
label(a1 + 4, 38, "+", fs=7, c=T1)
b0, b1 = pill(a1 + 30, 38, "damage cost", FAIL_D, fc=tint(FAIL_D, 0.12), w=44, fs=4.7)
arrow((b1 + 2, 38), (b1 + 11, 38), lw=0.9)
pill(
  (b1 + 11 + R - 3) / 2,
  38,
  "update",
  PLAN_E,
  fc=tint(PLAN_E, 0.15),
  w=R - 3 - b1 - 13,
  fs=4.9,
)
label((L + R) / 2, 20, "only the damage critic is added to MPPI", fs=5.0, c=T3)

for ext in ("pdf", "png"):
  fig.savefig(OUT / f"fig_pipeline.{ext}", dpi=400 if ext == "png" else None)
print("saved", OUT)
