# Credit scoring 

## What is this project?

A bank must decide whether to give a loan. The risk is that the client **does not pay it back** (this is called a **default**). This project builds a **scoring model**: for each client it returns the **probability of default** (for example 85% = very risky, 2% = very safe) **and explains why**.

The data comes from the Kaggle competition [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk): about 300,000 loan requests with personal information, plus the history of each client (previous loans, late payments, credit cards...). The columns are described in `data/HomeCredit_columns_description.csv` and a data guide is provided in `DATA_GUIDE.md`.

Result: **AUC on the test set = 0.78** (the project asks for at least 0.55, ideally 0.62 or more).

## Important terminology

| Word | Simple meaning |
|---|---|
| Default | The client did not pay the loan back (`TARGET = 1`). About 8% of the clients. |
| Feature | One column of information about the client that the model can use (age, income...). |
| Feature engineering | Creating better columns from the raw ones (e.g. loan amount / income). |
| LightGBM | The model used: many small decision trees, each one fixing the mistakes of the previous ones. |
| AUC | Score from 0.5 (random guessing) to 1.0 (perfect) saying how well the model puts the risky clients above the safe ones. We use it instead of accuracy because only 8% of the clients default (see `results/model/model_report.txt`). |
| Overfitting | The model memorises the training clients and does badly on new ones. We fight it with regularisation and early stopping. |
| Learning curve | A chart of the model's score during / after training. If the training score is great but the validation score is bad, the model overfits. |
| SHAP | A method that splits a prediction into one contribution per feature: "this client's score is high because of X". |
| Force plot | The SHAP chart: red features push the score up, blue features push it down. |

## Project structure

```
Credit-scoring
├── README.md
├── requirements.txt
├── data/                           <- the CSV files (not in git) + features.pkl (cache created by the code)
├── scripts/
│   ├── preprocess.py               <- feature engineering + data split
│   ├── train.py                    <- trains the model, learning curves, feature importance
│   ├── predict.py                  <- AUC on the test set + Kaggle submission
│   ├── explain.py                  <- score + SHAP force plot + Plotly charts for ONE client
│   └── client_reports.py           <- creates the reports of the 3 example clients
└── results/
    ├── model/
    │   ├── model.pkl        <- the trained model (with its list of features)
    │   ├── model_report.txt        <- methodology, overfitting, accuracy vs AUC, limits
    │   ├── learning_curves.png     <- proof that the model does not overfit
    │   ├── feature_importance.png/.csv  <- importance of all 303 features
    │   └── submission.csv          <- predictions for the Kaggle test clients
    ├── feature_engineering/
    │   └── EDA.ipynb               <- exploratory data analysis
    ├── clients_outputs/            <- the 3 client reports (interactive HTML pages)
    └── dashboard/
        └── dashboard.py            <- Streamlit dashboard for client reports and scores
```

## How to run

Python 3.12 is recommended. Put the 10 CSV files of the Kaggle data set in `data/`.

```bash
# 1. Install the libraries
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the scripts
cd scripts
python3 scripts/train.py            # ~3 min the first time: builds features (data/features.pkl), trains, saves the model and charts
python3 scripts/predict.py          # prints: AUC on test set: 0.78   (and writes results/model/submission.csv)
python3 scripts/client_reports.py   # creates the 3 client reports in results/clients_outputs/
python3 scripts/explain.py 100002   # (optional) report for any client id of the data set

# 3. Dashboard: choose an example report or enter a client ID
cd ..
streamlit run results/dashboard/dashboard.py
```

`python3 scripts/preprocess.py` alone only builds the feature table. The notebook `results/feature_engineering/EDA.ipynb` can be opened with Jupyter and run top to bottom.

Streamlit opens the dashboard in your browser (normally at http://localhost:8501).
The example view displays the saved reports directly; run `python scripts/client_reports.py`
from the project root if they are missing. To score another client, first run
`python scripts/train.py` and select **Score a client** in the sidebar. Loading the
model and feature data may take a moment the first time.

## How it works (the steps)

1. **`preprocess.py`**: reads the CSV files and builds ONE table with one row per client. The history files (many rows per client) are summarised with counts, means, maxima... Text columns become 0/1 columns. 
Feature engineering for the Home Credit default risk data.
The goal: turn the 8 raw CSV files into ONE table with one row per client
(SK_ID_CURR) and only numeric columns, so a model can learn from it.
Steps
- Main table (application_train / application_test): clean + create ratios.
- Side tables (bureau, previous loans, instalments...): each client can have
   many rows there, so we summarise them (count, mean, max...) into one row per
   client, then join them to the main table.
- Turn text columns (e.g. education) into 0/1 columns ("one-hot encoding").  
Nothing here uses the target (TARGET) to build features, so using the same code
on train and test data does not leak any information.

2. **Data split**: the labelled clients (`application_train.csv`) are split 80% / 20%. The 80% is used to train the model (inside it, 20% is used as *validation* to stop training in time). The **20% "hold-out" part is the test set**: the model never sees it. We need this because the real answers of Kaggle's `application_test.csv` are secret, so we cannot compute an AUC on it.
3. **`train.py`**: trains LightGBM with early stopping, draws the learning curves and the importance of all features, saves the model.
- Loads the features (see preprocess.py) and keeps only the TRAINING part.
   The hold-out test part is never touched here.
- Splits the training part again: 80% to fit the model, 20% "validation" used
   to decide when to stop training (early stopping).
- Trains a LightGBM model (many small decision trees added one by one).
- Saves the model, the learning curves and the feature importance chart.

4. **`predict.py`**: loads the model, prints the AUC on the hold-out test set and predicts the Kaggle test clients.
5. **`explain.py`**: for one client, computes the score, the SHAP force plot and Plotly charts (16 raw variables of the client, and the comparison with the other clients).  
The result is one interactive HTML page with:
  - the score (probability of default) and the real outcome if it is known
  - the SHAP force plot: which variables push the score up (red) or down (blue)
  - a bar chart of the 10 most important reasons for this client
  - a table of key variables describing the client and the loan (raw values!)
  - the same variables compared with other clients (percentiles + histograms)

## The three example clients

Open the HTML files in `results/clients_outputs/` with a web browser (they work offline).

| File | Client | Score | Real outcome | Comment |
|---|---|---|---|---|
| `client1_correct_train.html` | 304421 (train) | 84.7% | default | Model is **correct**: very low external score, most earlier applications refused, many late instalments. |
| `client2_wrong_train.html` | 136391 (train) | 0.7% | default | Model is **wrong**: excellent external scores, higher education, state servant, high income. Nothing in the data warned about the default. |
| `client_test.html` | 208550 (Kaggle test) | 1.8% | unknown | Low risk: high external scores. |

How they were chosen: among the train clients who really defaulted, the one with the **highest** score (correct) and the one with the **lowest** score (wrong).

Each page contains: the score, the SHAP force plot, the top-10 reasons, a table of 16 raw (unscaled) variables compared with other clients, a percentile chart and histograms with the client marked in red. The force plot ends at the same probability the model returns.

## Key results

- Model: LightGBM, 303 features, stopped by early stopping at 390 trees.
- Train AUC 0.81, validation AUC 0.78, **test AUC 0.78**: small gap, no overfitting (see `results/model/learning_curves.png`).
- Most important features: the external scores (`EXT_SOURCE_*`), the credit term, the credit/goods price ratio and the payment history.

## Notes

- The Streamlit dashboard displays the saved client reports and can also score a client ID using `scripts/explain.py`, showing the same SHAP force plot and Plotly charts.
- The client reports are interactive HTML pages (the project allows any format for these files) because the SHAP force plot is interactive.
- **Kaggle Username:** `ameenax` for Kaggle results

