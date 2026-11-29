# Group 20 — CS4207 Coding Challenge

Predicting NYC Yellow Taxi trip duration at pickup, with data-parallel cleaning,
task-parallel feature extraction, gradient computation and hyperparameter search.

**Start here:** `Group20_Final_Notebook.ipynb` (Parts A → B → C → D in one notebook, with a
rubric map, run record, non-determinism summary and Rockhill reproduction).

## Layout

| Folder | Part | Main code |
|---|---|---|
| `Group20_ETA_A/` | Data cleaning, data parallelism | `eta_data.py`, `handoff.py` |
| `Group20_ETA_B/` | EDA, task-parallel feature extraction | `b_features.py` |
| `Group20_ETA_C/` | Baselines, gradient all-reduce, hyperparameter search | `c_models.py`, `c_parallel.py` |
| `Group20_ETA_D/` | Random Forest, LightGBM, XGBoost, results | `d_models.py` |

Each folder also has its own notebook, tests (`tests/`), handoff README and `run_rockhill_*.sh`.

## Re-run locally

```bash
pip install -r requirements.txt
# put yellow_tripdata_2026-01.parquet in Group20_ETA_A/data/raw/  (not in GitHub)
jupyter lab Group20_Final_Notebook.ipynb   # Kernel -> Restart and run all
```

## Re-run on Rockhill (cs4207 partition)

```bash
git clone https://github.com/Nujs-0927/cs4207-coding-challenge.git && cd cs4207-coding-challenge
python3 -m venv ~/venv && source ~/venv/bin/activate && pip install -r requirements.txt
bash Group20_ETA_A/run_rockhill.sh                                    # prints its run name
export ETA_RUN=rockhill_full ETA_DATA=../Group20_ETA_A/outputs/<A_run>
bash Group20_ETA_B/run_rockhill_b.sh && bash Group20_ETA_C/run_rockhill_c.sh
ETA_B_RUN=rockhill_full ETA_C_RUN=rockhill_full bash Group20_ETA_D/run_rockhill_d.sh
```

Every `srun` asks for `--mem` (required on the cs4207 partition). The NYC TLC data stays on
Rockhill (`/home/cs4207/data`) and is never committed to this repository.
