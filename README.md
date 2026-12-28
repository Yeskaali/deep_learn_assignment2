# DLC Assignment 2 — Operation Night Shift

Character-level CNN for phishing URLs and LSTM for HDFS log anomalies.
Label convention everywhere: **1 = phishing / anomaly, 0 = legitimate / normal**.

## Setup

Python 3.10+ (tested with 3.12, CPU only).

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Where to put the datasets (not included in the zip)

```
data/
├── PhiUSIIL_Phishing_URL_Dataset.csv          # UCI id 967
└── HDFS_v1/preprocessed/                      # from Loghub HDFS_v1.zip
    ├── Event_traces.csv
    ├── anomaly_label.csv
    └── HDFS.log_templates.csv
```

## Run order

Run the notebooks from the project folder, in this order (each one reads what the previous one saved in `models/` and `outputs/`):

1. `01_urls_baseline.ipynb` — class comparison, domain-grouped split, TF-IDF baseline, format check (Task 1)
2. `02_char_cnn.ipynb` — character-level CNN, test evaluation (Task 2)
3. `03_redteam.ipynb` — writes and scores `redteam_urls.csv` (Task 3)
4. `04_hdfs_rnn.ipynb` — 150,000-block sample, count baseline, LSTM, order test, examples (Task 4)
5. `05_handover.ipynb` — runs `predict.py` on both files, forecast (Task 5)

All seeds are fixed to 42.

## Scoring new data

```
python predict.py input.csv output.csv
```

`input.csv` needs a column `url` (CNN) or `events` (LSTM, event IDs separated by spaces or commas, e.g. `E5 E22 E5 E11 E9`).
The output has the same rows plus `score` (0–1) and `alert` (0/1 at the validation threshold).

## Saved models (`models/`)

| File | Content |
|---|---|
| `cnn.pt` | CNN weights, character vocabulary, L, threshold |
| `rnn.pt` | LSTM weights, event vocabulary, L, threshold |
| `tfidf_baseline.joblib` | TF-IDF + logistic regression pipeline (URLs) |
| `count_baseline.joblib` | event-count vectorizer + logistic regression + threshold (HDFS) |
| `thresholds.json` | validation thresholds (max F1) of all four models |
| `url_splits.npz`, `hdfs_split_blockids.npz` | split indices / BlockIds |
