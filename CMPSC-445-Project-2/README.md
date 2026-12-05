# County Polarization Predictor

CMPSC 445 Project 2 · Theme: Polarization

A web app that predicts how lopsided a U.S. county's 2024 presidential vote was
from its demographics, and shows which factors drive the prediction.

**How we measure polarization:** `abs_margin` = |Republican % − Democratic %| per county.
A *landslide county* is one with `abs_margin` above 20 points.

**Live app:** _add link once deployed_ · **Demo video:** _add link_

## Team

| | Name | Owns |
| --- | --- | --- |
| Person A | _name_ | Election data, targets, merge, model training and evaluation |
| Person B | Sajed Khan | USDA data, feature engineering, web app, hosting, demo video |

## Repo map

```
├── data/
│   ├── raw/                 downloaded files, never edited (see data/raw/README.md)
│   └── processed/           files the scripts make
│       ├── targets.csv      Person A  fips, year, margin, abs_margin, landslide
│       ├── features.csv     Person B  fips + one column per feature
│       └── master.csv       Person A  both joined on fips
├── src/
│   ├── config.py            shared paths and settings (both)
│   ├── utils.py             shared helpers, tested (both)
│   ├── download_data.py     fetches the direct-link files (Person B)
│   ├── election.py          MIT returns -> targets.csv (Person A)
│   ├── features.py          USDA files -> features.csv (Person B)
│   ├── merge.py             targets + features -> master.csv (Person A)
│   └── train.py             trains, evaluates, saves the models (Person A)
├── models/                  model.pkl, metrics.csv, feature_importance.csv (Person A)
├── app/app.py               Streamlit web app (Person B)
├── notebooks/               scratch exploration, one prefix per person
├── report/                  report sections, outline and figures
└── tests/                   tests for src/utils.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the pipeline (in order)

| Step | Command | Owner | Makes |
| --- | --- | --- | --- |
| 1 | `python -m src.download_data` (+ the MIT file by hand) | B / A | `data/raw/*` |
| 2 | `python -m src.election` | A | `data/processed/targets.csv` |
| 3 | `python -m src.features` | B | `data/processed/features.csv` |
| 4 | `python -m src.merge` | A | `data/processed/master.csv` |
| 5 | `python -m src.train` | A | `models/model.pkl`, `metrics.csv`, `feature_importance.csv` |
| 6 | `streamlit run app/app.py` | B | the app at http://localhost:8501 |
| – | `pytest` | both | tests the helpers, the feature build and the app |

Steps 2 and 3 don't depend on each other, so A and B can work at the same time.
Every unfinished part is marked `TODO (Person A)` or `TODO (Person B)`; search for it.

## Data rules (both of us)

- `fips` is always a 5-character string with leading zeros (`"01001"`). Use `normalize_fips()`.
- MIT file: if a county has no `TOTAL` row for a year, add up its vote-mode rows (2020+).
- USDA files are one row per county *per measure*; `pivot_long_to_wide()` fixes that.
- Alaska and Connecticut are dropped (`config.EXCLUDED_STATE_FIPS`).
- No past election margins as features: they inflate accuracy and explain nothing.
- The 2024 target pairs with 2023 USDA values and the 2023 rural-urban codes.

## Git workflow

1. `git pull` before you start, every time.
2. Work on your own branch: `git checkout -b a/election-cleaning` or `b/app-layout`.
3. Edit only your own files. Changes to `config.py`, `utils.py` or this README go
   through a pull request your partner reviews.
4. Commit small and often, with a message that says what changed.
5. Open a pull request into `main`; your partner merges it.

## Deploying the app

Host on [Streamlit Community Cloud](https://streamlit.io/cloud): connect this repo and set
the main file path to `CMPSC-445-Project-2/app/app.py`. Community Cloud installs packages
from `app/requirements.txt` (it only looks at the repo root or next to the app file).
The app reads `data/processed/master.csv`, `models/model.pkl`, `models/feature_importance.csv`
and `models/metrics.csv` from the repo, so commit all four after the final training run.
Pin `scikit-learn` in `app/requirements.txt` to the version used for training.

## Data sources

See [`data/raw/README.md`](data/raw/README.md) for every file, its link and its owner.
