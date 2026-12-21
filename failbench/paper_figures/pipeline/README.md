# Pipeline overview figure

Four panels, Go2, no numbers (used both in the paper and on the project page):
(1) failure data generation, (2) the failure-conditioned kinodynamic model
(context = state history), (3) the teacher's imagined damage distilled into the
student critic, (4) FIM-MPPI with the student's damage cost as one extra critic.

    uv run python failbench/paper_figures/pipeline/fig_pipeline.py   # -> out/

Assets: `p1_top.png`, `p1_strip.png` and `teacher_imagine.png` are crops of the
earlier overview's renders (their source script is gone); `deploy.png` is a real
student run in the showcase house, rendered by `render_deploy.py` (see its
docstring; it needs the fim-nav checkout next to this repo).
