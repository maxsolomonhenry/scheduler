# scheduler

Class project for IFT6162. A GRU-based approximate information state (AIS) is learned from Anki review logs. It is then used as a world model for planning flashcard review schedules with greedy and exact expectimax search. The resulting schedules are compared against FSRS-6 and other srs-benchmark models (GRU, LSTM, DASH, ACT-R), which serve both as planners and as held-out ground-truth learner simulators.

Main files: `ais.py` (model), `precompute.py` and `train.py` (data caching and training), `simulators.py` and `world_models_extra.py` (simulators and baseline world models), `planner.py` (schedulers), `eval_*.py` and `summarize_planning.py` (benchmarks and tables), `plot_curves.py` (figures). Dependencies are managed with `uv` (`uv sync`). The simulators require a local copy of [srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark) in `ext/srs-benchmark`; data, checkpoints and results are not included in this repository.
