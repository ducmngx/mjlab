"""The student critic: full-width paper figure (one real recorded training decision).

  uv run python failbench/paper_figures/student/fig_student.py [out_dir]
Reads assets/decision.npz (fim-nav sim_ws/tools/explain_student.py: episode ep32 of the
student's training data, request 2) and assets/robot_top.png; writes
fig_student.pdf/png to out_dir (default: ./out next to this file).

(a) How the labels are made: the recorded decision (objects, scan, the planner's
candidates coloured by the teacher's cost, a few candidates' imagined throws) -> the
teacher's damage per candidate and failure (entities only). (b) The student: context,
object and candidate tokens -> attention -> damage and P(touch) per failure; the bars
are the student's and the dots the teacher's for one candidate of this decision.
The prior-weighted damage cost then joins the MPPI planner's critics; the bold
path is the softmin-weighted average under the student's cost, and replanning
draws the next candidates.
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
  FancyArrowPatch,
  FancyBboxPatch,
  Polygon,
)
from scipy.ndimage import rotate

HERE = Path(__file__).parent / "assets"
# --site: the project page's copy, with words in place of counts and timings.
SITE = "--site" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--site"]
OUT = Path(ARGS[0]) if ARGS else Path(__file__).parent / "out"
NAME = "fig_student_site" if SITE else "fig_student"
OUT.mkdir(parents=True, exist_ok=True)
S = np.load(HERE / "decision.npz")
OBJ = json.loads(str(S["objects"]))
IN_VIEW = set(S["ids"].tolist())

T1, T2, T3 = "#111111", "#333333", "#777777"
ARROW = "#444444"
ENC, ENC_E = "#e3eaf5", "#7088b0"
DEC, DEC_E = "#ece8f6", "#8a7bbd"
MEM, MEM_E = "#ddd5f0", "#7a66b5"
FAIL, FAIL_E, FAIL_D = "#fde1c8", "#de7f2e", "#d0342c"
QRY, QRY_E = "#d4ecdc", "#3e9c63"
OBJ_C, OBJ_E = "#fbe3b8", "#c98a1c"
OUT_E, OUT_D = "#3d7cc9", "#1c4a86"
RED = "#d0342c"
CLASS = {"person": "#e08a3c", "glass": "#3fa7c9", "box": "#9a6b3f", "wall": "#9a9a9a"}
COST = LinearSegmentedColormap.from_list(
  "cost", ["#3e9c63", "#9fd0a8", "#f2d27e", "#e8873a", "#c9302c"]
)
HEAT = LinearSegmentedColormap.from_list(
  "heat", ["#f7f7f5", "#f6d2a8", "#e8873a", "#c9302c", "#7a1414"]
)

plt.rcParams.update(
  {
    "font.family": "Arial",
    "font.size": 7,
    "pdf.fonttype": 42,
    "savefig.dpi": 400,
    "text.color": T2,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
  }
)
FW, FH = 4.86, 4.2
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, FW * 100)
ax.set_ylim(0, FH * 100)
ax.set_axis_off()


def rbox(x0, y0, w, h, fc="white", ec="#999999", lw=0.8, r=4.0, z=1.0, ls="-"):
  p = FancyBboxPatch(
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
  ax.add_patch(p)
  return p


def label(x, y, s, fs=7.0, c=T2, ha="center", va="center", w="normal", z=10, **kw):
  return ax.text(
    x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **kw
  )


def arrow(p, q, c=ARROW, lw=0.8, ms=5.5, z=4, ls="-", rad=0.0):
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


def tokens(x0, y, fcs, ec, w=8, h=11, gap=3):
  for i, fc in enumerate(fcs):
    rbox(x0 + i * (w + gap), y - h / 2, w, h, fc=fc, ec=ec, lw=0.6, r=1.8, z=6)
  return x0 + len(fcs) * (w + gap) - gap


def inset(x0, y0, w, h):
  """An axes over the canvas box (x0, y0, w, h), in metres, equal aspect."""
  a = fig.add_axes((x0 / (FW * 100), y0 / (FH * 100), w / (FW * 100), h / (FH * 100)))
  a.set_axis_off()
  a.set_aspect("equal")
  return a


TOP = plt.imread(HERE / "robot_top.png")


def go2(a, x, y, yaw, length=0.62, z=8, tint=None):
  """The Go2 top render at (x, y) metres, heading ``yaw`` (rad), on inset ``a``."""
  pre = TOP.copy()
  pre[..., :3] *= pre[..., 3:]
  im = np.clip(rotate(pre, np.degrees(yaw), reshape=True, order=1, cval=0.0), 0, 1)
  im[..., :3] /= np.maximum(im[..., 3:], 1e-3)
  im = np.clip(im, 0, 1)
  if tint is not None:
    lum = im[..., :3].mean(-1, keepdims=True)
    col = np.array(to_rgb(tint)) * (0.45 + 0.7 * lum)
    im[..., :3] = np.clip(0.45 * im[..., :3] + 0.55 * col, 0, 1)
  s = length / TOP.shape[1]
  w, h = np.size(im, 1) * s, np.size(im, 0) * s
  a.imshow(
    im,
    extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2),
    zorder=z,
    interpolation="lanczos",
  )


def footprint(o, pad=0.0):
  """An object's footprint outline ``[n, 2]`` (map frame)."""
  cx, cy = o["center"][:2]
  hx, hy = o["half"][0] + pad, o["half"][1] + pad
  if o.get("shape") == "capsule":
    t = np.linspace(0, 2 * np.pi, 40)
    return np.stack([cx + hx * np.cos(t), cy + hx * np.sin(t)], -1)
  c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
  p = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
  return p @ np.array([[c, s], [-s, c]]) + [cx, cy]


def scene(a, view, fan=True, throws=True, boxes=False, cost_key="cost_ent"):
  """The recorded decision on inset ``a``: objects (in view solid, others faint),
  the scan, the candidate fan coloured by the teacher's cost rank (green cheapest),
  a few candidates' imagined throws (grey) and, if ``boxes``, the student's boxes."""
  pose = S["pose"]
  for o in OBJ:
    seen = o["id"] in IN_VIEW
    col = CLASS[o["class"]]
    alpha = 1.0 if seen else 0.35
    fp = footprint(o)
    a.add_patch(Polygon(fp, fc=col, ec="none", alpha=0.35 * alpha, zorder=2))
    a.add_patch(Polygon(fp, fc="none", ec=col, lw=0.6, alpha=alpha, zorder=3))
    if boxes and seen:
      a.add_patch(
        Polygon(
          footprint(o, pad=0.08),
          fc="none",
          ec=OBJ_E,
          lw=0.7,
          ls=(0, (2, 1.2)),
          zorder=4,
        )
      )
  if fan:
    cost = S[cost_key]
    rank = np.empty(len(cost))
    rank[np.argsort(cost)] = np.linspace(0, 1, len(cost))
    for j in np.argsort(cost)[::-1][::4]:  # dearest first: the cheap ones on top
      a.plot(*S["paths"][j].T, color=COST(rank[j]), lw=0.35, alpha=0.85, zorder=5)
  if throws:
    for tw in S["throw_world"]:  # [F, T, 3] per picked candidate
      for f in range(tw.shape[0]):
        a.plot(tw[f, :, 0], tw[f, :, 1], color="#333333", lw=0.3, alpha=0.3, zorder=6)
  a.scatter(*S["scan"].T, s=0.25, c="#222222", zorder=7, lw=0)
  go2(a, pose[0], pose[1], pose[2])
  a.set_xlim(pose[0] + view[0], pose[0] + view[1])
  a.set_ylim(pose[1] + view[2], pose[1] + view[3])


def framed(x0, y0, w, h, view, **kw):
  a = inset(x0, y0, w, h)
  scene(a, view, **kw)
  rbox(x0, y0, w, h, fc="none", ec="#a0a0a0", lw=0.6, r=3, z=20)


# ===== (a) Labels from the teacher's imagination ===================================
label(
  10,
  408,
  "(a)  Labels: the teacher's imagination, recorded",
  fs=7.5,
  c=T1,
  ha="left",
  w="bold",
)
framed(10, 256, 140, 136, (-0.9, 2.6, -1.6, 1.8))

arrow((154, 324), (174, 324))
rbox(176, 294, 74, 60, fc=FAIL, ec=FAIL_E, lw=0.8, r=5, z=2)
label(213, 336, "Teacher", fs=7.5, c=T1, w="bold")
label(
  213,
  316,
  "imagines each\nfailure for each\ncandidate"
  if SITE
  else "imagines each of\n8 failures for each\nof 600 candidates",
  fs=6.0,
  c=T2,
  linespacing=1.15,
)
arrow((250, 324), (272, 324))

pf = S["per_fault_ent"]
order = np.argsort(S["cost_ent"])[::-1]
rows = order[np.linspace(0, len(order) - 1, 48).round().astype(int)]
la = inset(290, 268, 72, 112)
la.set_aspect("auto")
la.imshow(
  np.log1p(pf[rows]),
  cmap=HEAT,
  vmin=0,
  vmax=np.log1p(40),
  aspect="auto",
  interpolation="nearest",
)
rbox(290, 268, 72, 112, fc="none", ec="#a0a0a0", lw=0.6, r=1, z=20)
label(326, 388, "damage labels", fs=7, c=T1)
label(326, 258, "failures" if SITE else "8 failures", fs=6.0, c=T3)
label(282, 324, "candidates" if SITE else "600 candidates", fs=5.8, c=T3, rotation=90)
label(
  374,
  352,
  "x many decisions" if SITE else "x 85,835 decisions",
  fs=6.6,
  c=T1,
  ha="left",
)
label(
  374,
  341,
  "in random homes" if SITE else "in 991 random homes",
  fs=6.1,
  c=T3,
  ha="left",
)

# ===== (b) The student ==============================================================
ax.plot([10, 476], [226, 226], color="#dddddd", lw=0.6, zorder=1)
label(
  10,
  214,
  "(b)  The student: no imagining at run time"
  if SITE
  else "(b)  The student: no imagining at run time (4 ms vs the teacher's 22 to 25 ms)",
  fs=7.5,
  c=T1,
  ha="left",
  w="bold",
)
YC, YO, YP = 172, 116, 46
IX, TX = 10, 150

label(IX, YC + 24, "robot's recent motion", fs=6.6, c=T1, ha="left")
hist = S["history"]
z = (hist - hist.mean(0)) / (hist.std(0) + 1e-3)
DIV = LinearSegmentedColormap.from_list(
  "div", ["#2f6db5", "#9cc3ea", "#f7f7f5", "#f2b27e", "#d0612a"]
)
hx = inset(IX + 4, YC - 12, 50, 22)
hx.set_aspect("auto")
hx.imshow(
  z.T[::-1], cmap=DIV, vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest"
)
EX0, EX1 = 80, 106
ax.add_patch(
  Polygon(
    [(EX0, YC - 17), (EX1, YC - 10), (EX1, YC + 10), (EX0, YC + 17)],
    fc=ENC,
    ec=ENC_E,
    lw=0.8,
    joinstyle="round",
    zorder=3,
  )
)
label((EX0 + EX1) / 2, YC, "frozen", fs=5.8, c=T2, rotation=90)
label((EX1 + TX) / 2 - 1, YC + 12, "teacher's\nencoder", fs=5.6, c=T3, linespacing=1.0)
arrow((IX + 58, YC), (EX0 - 1, YC))
arrow((EX1, YC), (TX - 3, YC))
cx1 = tokens(TX, YC, [MEM], MEM_E)
label(TX - 2, YC + 12, "context", fs=6.3, c=MEM_E, ha="left")

label(IX, YO + 27, "objects in view", fs=6.6, c=T1, ha="left")
framed(
  IX + 4, YO - 20, 72, 40, (-0.9, 3.4, -1.6, 1.8), fan=False, throws=False, boxes=True
)
arrow((IX + 80, YO), (TX - 3, YO))
# Object tokens tinted by class as in the scene (classes stay unnamed): a mix
# of the classes in view, alternating so the variety shows.
_by = {}
for o in OBJ:
  if o["id"] in IN_VIEW and o["class"] in CLASS:
    _by.setdefault(o["class"], []).append(o)
_order = sorted(_by, key=lambda c: -len(_by[c]))
SEEN = [_order[k % len(_order)] for k in range(5)]


def tint(c):
  return tuple(0.35 * v + 0.65 for v in to_rgb(CLASS[c]))


ox1 = TX
for k, c in enumerate(SEEN):
  ox1 = tokens(TX + k * 11, YO, [tint(c)], CLASS[c])
label(
  (TX + ox1) / 2,
  YO + 12,
  "objects" if SITE else f"objects ({len(IN_VIEW)})",
  fs=6.3,
  c=OBJ_E,
)

label(IX, YP + 27, "planner's candidates", fs=6.6, c=T1, ha="left")
framed(IX + 4, YP - 20, 72, 40, (-0.3, 2.1, -0.95, 1.05), throws=False)
arrow((IX + 80, YP), (TX - 3, YP))
qx1 = tokens(TX, YP, [QRY] * 5, QRY_E)
label(
  (TX + qx1) / 2, YP + 12, "candidates" if SITE else "candidates (600)", fs=6.3, c=QRY_E
)

DX0, DX1, DY0, DY1 = 212, 306, 12, 198
rbox(DX0, DY0, DX1 - DX0, DY1 - DY0, fc=DEC, ec=DEC_E, lw=0.9, r=6, z=2)
rbox(DX0 + 6, 112, DX1 - DX0 - 12, 80, fc="white", ec=DEC_E, lw=0.6, r=4, z=3)
label((DX0 + DX1) / 2, 160, "self-attention", fs=7, c=T1, w="bold")
label(
  (DX0 + DX1) / 2,
  144,
  "context + objects" if SITE else "context + objects (x2)",
  fs=5.8,
  c=T3,
)
rbox(DX0 + 6, 18, DX1 - DX0 - 12, 72, fc="white", ec=DEC_E, lw=0.6, r=4, z=3)
label((DX0 + DX1) / 2, 68, "cross-attention", fs=7, c=T1, w="bold")
label(
  (DX0 + DX1) / 2,
  47,
  "each candidate to\nthe scene" if SITE else "each candidate to\nthe scene (x2)",
  fs=5.8,
  c=T3,
  linespacing=1.1,
)
arrow(((DX0 + DX1) / 2, 112), ((DX0 + DX1) / 2, 90), c=DEC_E)
for y, x1 in ((YC, cx1), (YO, ox1), (YP, qx1)):
  arrow((x1 + 2, y), (DX0 + 6, y))

OX0, OY0, OW, OH = 318, 118, 158, 86
arrow((DX1 - 6, 54), (OX0, OY0 + 26))
rbox(OX0, OY0, OW, OH, fc="white", ec="#9a9a9a", lw=0.7, r=4, z=1.5)
label(
  OX0 + 6, OY0 + OH - 9, "per candidate: damage per failure", fs=6.4, c=T1, ha="left"
)
j = int(np.argsort(S["cost_ent"])[-1])  # the dearest candidate: bars show something
stu, tea = S["per_fault_student"][j], S["per_fault_ent"][j]
names = [str(n) for n in S["names"]]
ba = fig.add_axes(
  (
    (OX0 + 16) / (FW * 100),
    (OY0 + 17) / (FH * 100),
    (OW - 22) / (FW * 100),
    (OH - 48) / (FH * 100),
  )
)
xs = np.arange(len(names))
ba.bar(xs, stu, color=OUT_E, alpha=0.75, width=0.65, label="student")
ba.scatter(xs, tea, s=6, color=FAIL_D, zorder=3, label="teacher (label)")
ba.set_ylim(0, 1.12 * max(stu.max(), tea.max()))
ba.set_xticks(xs)
ba.set_xticklabels([])
ba.set_xlabel("failures", fontsize=5.8, color=T3, labelpad=2)
ba.tick_params(axis="y", labelsize=4.6, length=1.5, pad=1)
ba.tick_params(axis="x", length=0, pad=1)
if SITE:
  ba.set_yticklabels([])
for sp in ("top", "right"):
  ba.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
  ba.spines[sp].set_linewidth(0.5)
ba.legend(
  fontsize=5.2,
  frameon=False,
  loc="lower left",
  bbox_to_anchor=(0, 1.0),
  ncol=2,
  handlelength=1,
  borderpad=0,
  columnspacing=1,
)

arrow((366, 276), (446, OY0 + OH + 2), c=FAIL_E, lw=0.8, ls=(0, (3, 2)), rad=-0.2)
label(
  428,
  244,
  "trained on the labels",
  fs=6.4,
  c=FAIL_E,
  bbox={"fc": "white", "ec": "none", "pad": 1.0},
)

# ----- the cost, and its use inside the MPPI planner -------------------------------
MX = OX0 + OW / 2
arrow((MX, OY0), (MX, 109))
rbox(OX0 + 22, 95, OW - 44, 14, fc="#fbeee6", ec=FAIL_E, lw=0.7, r=7, z=3)
label(MX, 102, r"damage cost $= \Sigma_f\; p(f)\, d_f$", fs=6.0, c=T1)
arrow((MX, 95), (MX, 86))
PX0, PY0, PW, PH = OX0, 10, OW, 76
rbox(PX0, PY0, PW, PH, fc="#eef6f0", ec=QRY_E, lw=0.8, r=4, z=1.5)
framed(
  PX0 + 4,
  PY0 + 4,
  58,
  PH - 8,
  (-0.3, 2.0, -0.85, 1.0),
  throws=False,
  cost_key="cost_student",
)
pa = fig.axes[-1]
mean = np.einsum("c,ctk->tk", S["w_student"], S["paths"])
pa.plot(*mean.T, color="#111111", lw=1.1, zorder=9, solid_capstyle="round")
TXT = PX0 + 68
label(TXT, PY0 + PH - 10, "MPPI planner", fs=7, c=T1, w="bold", ha="left")
label(
  TXT,
  PY0 + 38,
  "adds the damage cost to\nits own critics, then\naverages the samples,\nlow cost weighted most",
  fs=5.4,
  c=T3,
  ha="left",
  linespacing=1.15,
)
label(TXT, PY0 + 10, "bold: the plan it runs", fs=5.4, c=T1, ha="left")
# Replanning closes the loop: the planner draws the next candidates.
ax.plot([PX0, 41, 41], [5, 5, 5], color=QRY_E, lw=0.7, ls=(0, (3, 2)), zorder=4)
ax.plot([PX0, PX0], [5, PY0], color=QRY_E, lw=0.7, ls=(0, (3, 2)), zorder=4)
arrow((41, 5), (41, YP - 20), c=QRY_E, lw=0.7, ls=(0, (3, 2)))
label(150, 11, "replan: next candidates", fs=5.8, c=QRY_E)

for ext in ("pdf", "png"):
  fig.savefig(OUT / f"{NAME}.{ext}", pad_inches=0.0)
print("saved", OUT)
