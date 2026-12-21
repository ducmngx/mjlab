# Pipeline overview figure

Four panels, Go2, no numbers (used both in the paper and on the project page),
under an offline/online band: (1) failure data generation, (2) the
failure-conditioned kinodynamic model, kept compact because the paper has its own
model figure, (3) the teacher (model 2, frozen) imagines every failure and its
damage labels train the student (context encoder reused frozen, attention trained),
(4) FIM-MPPI with the student's damage cost as one extra critic. Snowflake = frozen,
flame = trained.

    uv run python failbench/paper_figures/pipeline/fig_pipeline.py   # -> out/

Assets: `p1_top.png` and `p1_strip.png` are crops of the
earlier overview's renders (their source script is gone); the teacher's map is drawn
from the student figure's recorded decision; `deploy.png` is a real
student run in the showcase house, rendered by `render_deploy.py` (see its
docstring; it needs the fim-nav checkout next to this repo).
