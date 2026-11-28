"""Add the robot's own LiDAR map (``map_l1``) to built FailBench shards.

For each shard of ``src`` (``build.py``), the raw rollout it was built from
gives the terrain (rebuilt from its generator seed) and every trial's base
pose and joint angles before the snapshot; ``failbench.l1_grid`` casts the
head L1's beams over those steps and applies ``elevation_grid``'s cell rules,
and the published grid is cropped like the impact model's map (64 x 64 at
0.05 m, yaw frame, heights relative to the base, NaN unknown).

Each trial draws its own L1 shot phase, time-bin phase and 5 Hz publish
phase (``seed``). The raw rollouts hold ``pre_steps`` (2 s) before the
snapshot, so the grid starts empty then; the real grid keeps cells up to
3 s, so these maps are a little sparser than the robot's (about 4 points
of coverage on the fim-nav captures).

Shard dirs already in ``out`` are skipped (resume); each new one gets ``map_l1.npy``, a
``meta.json`` with the grid settings, and symlinks to the source shard's
other arrays (resolved, so no chain of links; nothing is written through
them).

    uv run python -m failbench.data.relabel_l1 --src SAMPLES --out OUT \
      [--index I --count N]
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from failbench import l1_grid as L
from failbench.env_cfg import failbench_env_cfg
from mjlab.terrains.terrain_generator import TerrainGenerator

ELEV_JOINTS = tuple(
  f"{leg}_{j}_joint"
  for j in ("hip", "thigh", "calf")
  for leg in ("FL", "FR", "RL", "RR")
)


@dataclass
class RelabelCfg:
  src: str
  out: str
  index: int = 0
  """This job's share of the shards: every ``count``-th from ``index``."""
  count: int = 1
  robots: int = 1024
  """Trials emulated at once."""
  seed: int = 0
  device: str = "cuda"
  behind: float = 1.0
  """elevation_grid's ``behind`` (m); its launch default is 1.0, the crop
  reaches 1.6 behind the trunk."""
  grid_res: float = 0.10
  raw_dir: str | None = None
  """Read raw rollouts from here (by file name) instead of meta's path."""


def terrain_model(raw) -> mujoco.MjModel:
  seed = int(raw["terrain_seed"])
  torch.manual_seed(seed)
  cfg = failbench_env_cfg(str(raw["config_task"]), str(raw["terrain"]), seed)
  assert cfg.scene.terrain is not None
  gen = cfg.scene.terrain.terrain_generator
  assert gen is not None
  spec = mujoco.MjSpec()
  TerrainGenerator(gen).compile(spec)
  return spec.compile()


def relabel_shard(shard: Path, out: Path, cfg: RelabelCfg) -> dict:
  meta = json.loads((shard / "meta.json").read_text())
  src_raw = Path(meta["source"])
  raw = np.load(Path(cfg.raw_dir) / src_raw.name if cfg.raw_dir else src_raw)
  if len(meta["snapshot_s"]) != 1:
    raise ValueError(f"{shard}: one snapshot per trial expected")
  dev = cfg.device
  trial = np.load(shard / "trial.npy")
  s = int(raw["pre_steps"]) + int(raw["snapshot_steps"][0])
  dt = float(raw["step_dt"])
  pos = raw["dense_base_pos_w"][trial, : s + 1]
  quat = raw["dense_base_quat_w"][trial, : s + 1]
  names = list(raw["joint_names"])
  joints = raw["dense_joint_pos"][trial, : s + 1][
    ..., [names.index(j) for j in ELEV_JOINTS]
  ]
  xy = pos[..., :2].reshape(-1, 2)
  lo, hi = xy.min(0) - 4.0, xy.max(0) + 4.0
  world = L.HeightWorld.from_geoms(
    terrain_model(raw), (lo[0], hi[0]), (lo[1], hi[1]), 0.02, device=dev
  )
  pattern = L.L1Pattern(seconds=s * dt + 10.0, device=dev)
  gcfg = L.GridCfg(behind=cfg.behind, res=cfg.grid_res)
  cells, res = int(meta["map_cells"]), float(meta["map_resolution"])
  rng = np.random.default_rng((cfg.seed, int(raw["terrain_seed"]), len(trial)))
  n = len(trial)
  out_map = np.empty((n, cells, cells), np.float16)
  nf = int(s * dt * L.SHOT_HZ // L.FRAME_SHOTS)

  def T(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)

  for a in range(0, n, cfg.robots):
    b = min(a + cfg.robots, n)
    p, q, j = T(pos[a:b]), T(quat[a:b]), T(joints[a:b])
    shot0 = torch.as_tensor(rng.integers(0, 150, b - a) * L.FRAME_SHOTS, device=dev)
    t0 = torch.as_tensor(rng.uniform(0, 1000, b - a), dtype=torch.float64, device=dev)
    hits = L.cast(world, pattern, p, q, j, t0, dt, shot0)
    win = L.frame_windows(p, q, t0, dt, nf, gcfg)
    pub = t0 + s * dt - torch.as_tensor(rng.uniform(0, 0.2, b - a), device=dev)
    grid, origin = L.grid_at(hits, win, pub, gcfg)
    rm = L.quat_mat(q[:, s])
    yaw = torch.atan2(rm[:, 1, 0], rm[:, 0, 0])
    out_map[a:b] = L.crop(grid, origin, p[:, s], yaw, gcfg, cells, res).cpu().numpy()
    del hits, win, grid
  out.mkdir(parents=True)
  np.save(out / "map_l1.npy", out_map)
  for f in shard.glob("*.npy"):
    (out / f.name).symlink_to(f.resolve())
  known = np.isfinite(out_map)
  meta["l1_grid"] = {
    "grid": asdict(gcfg),
    "seed": cfg.seed,
    "known": float(known.mean()),
  }
  (out / "meta.json").write_text(json.dumps(meta, indent=1))
  return {"shard": shard.name, "trials": n, "known": float(known.mean())}


def main(cfg: RelabelCfg) -> None:
  src, out = Path(cfg.src), Path(cfg.out)
  shards = sorted(p for p in src.iterdir() if (p / "meta.json").exists())
  mine = shards[cfg.index :: cfg.count]
  out.mkdir(parents=True, exist_ok=True)
  for shard in mine:
    dst = out / shard.name
    if dst.exists():
      print(f"{shard.name}: exists, skipped")
      continue
    t = time.time()
    r = relabel_shard(shard, dst, cfg)
    print(json.dumps(r | {"s": round(time.time() - t, 1)}), flush=True)


if __name__ == "__main__":
  main(tyro.cli(RelabelCfg))
