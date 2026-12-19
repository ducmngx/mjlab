# Failure-Conditioned Kinodynamic Model figure

Two layouts of the impact-model figure, drawn from one real dataset sample and
the trained model's prediction on it.

| Script | Output |
|---|---|
| `fig_column.py` | `fig_kinodynamic_col.pdf/png`, single column (3.4 in) |
| `fig_full.py` | `fig_kinodynamic.pdf/png`, wider layout (4.9 in) |

Run from the repo root:

```sh
uv run python failbench/paper_figures/kinodynamic/fig_column.py
uv run python failbench/paper_figures/kinodynamic/fig_full.py
```

Outputs go to `failbench/paper_figures/kinodynamic/out/` (or pass a directory).

## Assets (`assets/`)

Committed, so the figures render without the dataset or a GPU.

- `sample_home.npz`: held-out home sample 13604 (`val + test_terrain + test_fault`
  of `samples_home`, the indexing in `benchmark_results/failbench/home_model/
  home_viz_dump.py`): walking down a ramp, front-right thigh locks, 1.22 m true
  drift at 3 s, predicted within 0.18 m by the final no-map, no-latent model
  (`models/home/nomap_nolat_ft_s0.pt`, the Go2 critic's). The model reads the state
  and the 2 s history only, so the figure has no terrain tile. Regenerate from the
  dataset item (saved on Hopper with `FailBenchDataset(...)[i]` -> `np.savez`):

  ```sh
  PYTHONPATH=$PWD uv run python failbench/paper_figures/kinodynamic/make_sample_home.py \
    <item.npz> failbench/paper_figures/kinodynamic/assets/sample_home.npz
  ```

  The plan is drawn turned so its chord runs left to right.
- `robot_FR.png`: 3/4 Go2 render with the failed leg (front-right) tinted red.
  `MUJOCO_GL=egl AZ=35 EL=-16 uv run python .../render_robot_side.py <out.png> FR`
  (the last argument is the leg: FL, FR, RL, RR).
- `robot_top.png`: top-down Go2 render for the plan and output tiles.
  `MUJOCO_GL=egl uv run python .../render_robot_top.py <out.png>`
