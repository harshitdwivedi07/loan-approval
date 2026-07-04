# Sanction — Loan Approval Prediction App

A loan approval classifier with a Flask web interface, ready to deploy on Render.

**Trained on real data**: 4,269 real loan applicant records (income, CIBIL
score, assets, loan terms).
**Model accuracy: 98.1% test accuracy, 97.75% 5-fold cross-validated accuracy.**
CIBIL score is by far the strongest predictor (~83% of the model's decision
weight), which matches how real lending decisions work.

## What's inside

```
loan-approval-predictor/
├── app.py                     # Flask app (serves UI + /predict API)
├── templates/index.html       # Web interface
├── model/
│   ├── train_model.py         # Training script
│   ├── loan_model.pkl         # Trained sklearn pipeline (pre-trained, included)
│   └── metrics.json           # Saved accuracy metrics, used by the UI's dropdowns
├── data/
│   ├── loan_data_raw.csv      # Original real dataset (Kaggle "Loan Approval Prediction")
│   ├── prepare_data.py        # Cleans loan_data_raw.csv -> loan_data.csv
│   └── loan_data.csv          # Cleaned dataset used for training
├── requirements.txt
├── Dockerfile                   # Docker build definition (primary deploy path)
├── .dockerignore
├── render.yaml                  # Render Blueprint (runtime: docker)
├── Procfile                     # Fallback start command (non-Docker path)
```

## About the data

`data/loan_data_raw.csv` is a real loan-approval dataset (Kaggle) with columns:
`no_of_dependents, education, self_employed, income_annum, loan_amount,
loan_term, cibil_score, residential_assets_value, commercial_assets_value,
luxury_assets_value, bank_asset_value, loan_status`.

The source data had no missing values and no duplicates. `prepare_data.py`
only strips whitespace from text fields (the raw file has values like
`" Graduate"` with a leading space) and clips one implausible negative
asset value to zero.

Re-run the cleaning step any time with:
```bash
python data/prepare_data.py
```

## How the model works

- **Algorithm**: `RandomForestClassifier` (scikit-learn) inside a `Pipeline`
  with `ColumnTransformer` for preprocessing (one-hot encoding for
  `education`/`self_employed`, standard scaling for numeric fields).
- **Target**: `loan_status` (Approved / Rejected), binary classified.
- **Output**: the app returns both the predicted status and a probability
  score, so the UI can show a confidence percentage.

## Run locally with Docker (recommended)

This project is set up to build and run entirely inside Docker — you don't
need a local Python install or virtual environment at all.

**Prerequisite**: [Docker Desktop](https://www.docker.com/products/docker-desktop/)
installed and running.

1. Open a terminal in the project folder (where `Dockerfile` lives).
2. Build the image:
   ```bash
   docker build -t loan-approval-predictor .
   ```
3. Run the container:
   ```bash
   docker run -p 5000:5000 loan-approval-predictor
   ```
4. Visit `http://localhost:5000` in your browser.
5. Stop it with `Ctrl+C`, or find and stop the container with `docker ps` /
   `docker stop <container_id>`.

To rebuild after changing code, just re-run the `docker build` command —
Docker caches the dependency-install layer, so rebuilds after small code
edits are fast.

## Run locally without Docker (alternative)

```bash
pip install -r requirements.txt
python app.py
```
Visit `http://localhost:5000`.

## Deploy to Render (Docker-based)

`render.yaml` is configured to build and run this app from the
`Dockerfile` directly (`runtime: docker`) — Render builds the same image
you tested locally, so there's no separate "production build" to worry
about.

### Option A — Blueprint (easiest)
1. Push this folder to a new GitHub repo (make sure `Dockerfile` is committed).
2. In Render: **New → Blueprint**, connect the repo. Render reads `render.yaml`,
   sees `runtime: docker`, and builds directly from your `Dockerfile`.
3. Click **Apply** / **Deploy**.

### Option B — Manual Web Service
1. Push this folder to GitHub.
2. In Render: **New → Web Service**, connect the repo.
3. Render should auto-detect the `Dockerfile` and offer **Docker** as the
   environment. If not, set it manually under **Environment → Docker**.
4. Leave build/start commands blank — Render uses the `Dockerfile`'s `CMD`.
5. Deploy. Render assigns a public URL automatically.

The trained model (`.pkl`) is baked into the image at build time via
`COPY . .`, so no retraining happens on Render's servers — it just builds
the image and runs it.

## Retraining / tuning

Run `python model/train_model.py` after changing `data/loan_data.csv` or the
model config. It prints test accuracy, 5-fold CV accuracy, precision, recall,
F1, and a confusion matrix, and re-saves the model + metrics used by the UI.
