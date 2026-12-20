# Student critic figure

How the student critic is made: (a) the labels, the teacher's imagined damage
recorded on planner decisions; (b) the student, which reads a context token, the
objects in view and the candidate commands and predicts damage per failure
without imagining at run time. The prior-weighted damage cost goes into the
MPPI planner as one more critic, and each replan feeds it new candidates.

Run from the repo root:

```sh
uv run python failbench/paper_figures/student/fig_student.py
```

Output: `failbench/paper_figures/student/out/fig_student.pdf/png` (4.86 in wide),
copied to `fim-nav/paper/fig_student.*`.

`--site` writes `fig_student_site.pdf/png`, the project page's copy
(`fim-nav/docs/static/images/student.png`): the same figure with words in place of
counts and timings and no damage-axis values, since the page stays abstract.

## Assets (`assets/`)

Committed, so the figure renders without the dataset or a GPU.

- `decision.npz`: training episode 32 (scatter home), recorded decision 2 (11
  objects in view; teacher and student both pick candidate 425). Made with
  fim-nav's `sim_ws/tools/explain_student.py` and the Go2 student checkpoint
  (`sim_ws/out/student/runs_runpod/full/best.pt`), from mjlab:

  ```sh
  PYTHONPATH=$PWD:../fim-nav/sim_ws/tools:../fim-nav/critic uv run python \
      ../fim-nav/sim_ws/tools/explain_student.py \
      ../fim-nav/sim_ws/out/student/hopper_train/ep32 2 \
      ../fim-nav/sim_ws/out/student/runs_runpod/full/best.pt \
      failbench/paper_figures/student/assets/decision.npz
  ```

  It is a training decision, so the student's bars show what the outputs look
  like, not accuracy; accuracy is the held-out evaluation's.
- `robot_top.png`: the Go2 top view, copied from `kinodynamic/assets`.

## Numbers on the figure

- 85,835 decisions, 991 homes: the training cache (`explain_student.dataset_size`).
- 4 ms vs 22 to 25 ms: critic time per decision from `tools/eval_report.py` on
  `out/student/runpod_eval/merged` (student 3.98 / 4.23 ms, teacher 25.2 / 21.9
  ms on the corridor / high-severity held-out sets, RTX 4090).
