"""Render assets/deploy.png: the Go2 in the showcase house mid-run, its candidate fan
coloured by the student critic's cost (green cheapest), no overlays.

Reuses the student video's scene helpers (fim-nav sim_g1_ws/tools/student_video.py).
Run from mjlab-humanoid:
  MUJOCO_GL=egl PYTHONPATH=$PWD uv run python \
    ../mjlab/failbench/paper_figures/pipeline/render_deploy.py [t_seconds]
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "fim-nav/sim_g1_ws/tools"))
import student_video as V  # noqa: E402

T = float(sys.argv[1]) if len(sys.argv) > 1 else 6.5  # s into the run
W, H = 1300, 1000

with tempfile.TemporaryDirectory() as tmp:
  sc = V.Scene(
    V.MJCF / f"{V.DEPLOY_LAYOUT}.xml", V.DEPLOY / "pose.npz", W, H, Path(tmp)
  )
  ov = dict(np.load(V.DEPLOY / "overlay.npz"))
  tr = np.genfromtxt(V.DEPLOY / "track.csv", delimiter=",", names=True)
  i = int(np.abs(tr["t"] - T).argmin())
  wall = tr["wall"][i]
  p = sc.at_wall(wall)
  q = max(int(np.searchsorted(ov["t"], wall)) - 1, 0)
  j = int(np.abs(tr["t"] - (T - 0.8)).argmin())
  step = p[:2] - np.array([tr["x"][j], tr["y"][j]])
  az = np.degrees(np.arctan2(step[1], step[0]))
  head = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
  sc.look(p[:2] + 0.7 * head, 3.3, -55.0, az)
  cost = ov["cmd_cost"][q]
  rank = np.empty(len(cost))
  rank[np.argsort(cost)] = np.linspace(0, 1, len(cost))

  def draw(dr):
    for k in np.argsort(rank)[::-1]:
      path = V.unicycle(ov["cmd"][q, k], p)
      dr.polyline(path, 0.016, V.rgba(V.cost_rgb(rank[k])), z=0.05)

  img = sc.render(draw)
  sc.r.close()
img.save(HERE / "assets/deploy.png")
print("saved", HERE / "assets/deploy.png")
