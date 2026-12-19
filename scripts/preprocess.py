import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_FILE = DATA_DIR / "features.pkl"
RANDOM_STATE = 42

def summarise(df, aggregations, prefix):
    #rows by client and apply the aggregations.
    #{"AMT_CREDIT": ["mean", "max"]}
    result = df.groupby("SK_ID_CURR").agg(aggregations)
    result.columns = [f"{prefix}_{col}_{func}".upper() for col, func in result.columns]
    return result

#Main table
def application_features():
    train = pd.read_csv(DATA_DIR / "application_train.csv")
    test = pd.read_csv(DATA_DIR / "application_test.csv")  # has no TARGET column
    df = pd.concat([train, test], ignore_index=True)

    # 365243 days (= 1000 years) of employment is a placeholder for "not employed"
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, float("nan"))

    # Days are stored as negative numbers (days before the application)
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365

    # Ratios
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]  # ~ 1 / number of payments
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["EMPLOYED_AGE_RATIO"] = df["YEARS_EMPLOYED"] / df["AGE_YEARS"]

    # combine scores from externam agencies + mean and min
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)

    return df.set_index("SK_ID_CURR")

# Side tables (one function per file)
def bureau_features():
    # Loans the client had at OTHER financial institutions (credit bureau)
    bureau = pd.read_csv(DATA_DIR / "bureau.csv")
    balance = pd.read_csv(DATA_DIR / "bureau_balance.csv")

    # bureau_balance has one row per loan per month. STATUS 1-5 means the
    # client was late on that month, so the mean is the "share of late months"
    balance["LATE"] = balance["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int)
    per_loan = balance.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS_BALANCE", "count"), BB_LATE_SHARE=("LATE", "mean")
    )
    bureau = bureau.merge(per_loan, on="SK_ID_BUREAU", how="left")
    bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)

    return summarise(
        bureau,
        {
            "SK_ID_BUREAU": ["count"],
            "IS_ACTIVE": ["mean"],
            "DAYS_CREDIT": ["mean", "min"],
            "CREDIT_DAY_OVERDUE": ["max"],
            "AMT_CREDIT_SUM": ["sum", "mean"],
            "AMT_CREDIT_SUM_DEBT": ["sum"],
            "AMT_CREDIT_SUM_OVERDUE": ["sum"],
            "BB_LATE_SHARE": ["mean", "max"],
            "BB_MONTHS": ["mean"],
        },
        "BUREAU",
    )

# Earlier applications the client made at Home Credit
def previous_application_features():
    prev = pd.read_csv(DATA_DIR / "previous_application.csv")
    prev["IS_APPROVED"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    prev["IS_REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)

    return summarise(
        prev,
        {
            "SK_ID_PREV": ["count"],
            "IS_APPROVED": ["mean"],
            "IS_REFUSED": ["mean"],
            "AMT_APPLICATION": ["mean", "max"],
            "AMT_CREDIT": ["mean", "max"],
            "AMT_ANNUITY": ["mean"],
            "DAYS_DECISION": ["mean", "max"],
            "CNT_PAYMENT": ["mean"],
        },
        "PREV",
    )

# Monthly history of the client's earlier POS / cash loans
def pos_cash_features(): #POS -> point of sale
    pos = pd.read_csv(DATA_DIR / "POS_CASH_balance.csv")
    return summarise(
        pos,
        {
            "SK_ID_PREV": ["nunique"],
            "MONTHS_BALANCE": ["min", "count"],
            "SK_DPD": ["mean", "max"],  # DPD = days past due (days late)
            "SK_DPD_DEF": ["max"],
        },
        "POS",
    )

#Monthly history of the client's credit cards
def credit_card_features():
    card = pd.read_csv(DATA_DIR / "credit_card_balance.csv")
    card["UTILIZATION"] = card["AMT_BALANCE"] / card["AMT_CREDIT_LIMIT_ACTUAL"] #balance/limit
    return summarise(
        card,
        {
            "SK_ID_PREV": ["nunique"],
            "AMT_BALANCE": ["mean", "max"],
            "AMT_CREDIT_LIMIT_ACTUAL": ["mean"],
            "UTILIZATION": ["mean", "max"],
            "AMT_DRAWINGS_CURRENT": ["mean"],
            "AMT_PAYMENT_TOTAL_CURRENT": ["mean"],
            "SK_DPD": ["max", "mean"],
        },
        "CARD",
    )

# Every instalment (Monthly payment) the client had to pay on earlier loans
def installments_features():
    inst = pd.read_csv(DATA_DIR / "installments_payments.csv")
    # Positive = paid after the due date. Negative = paid early.
    inst["DAYS_LATE"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["IS_LATE"] = (inst["DAYS_LATE"] > 0).astype(int)
    
    # Positive = paid less than the instalment amount
    inst["UNDERPAID"] = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]
    inst["PAYMENT_RATIO"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"]
    return summarise(
        inst,
        {
            "SK_ID_PREV": ["nunique"],
            "NUM_INSTALMENT_NUMBER": ["count"],
            "DAYS_LATE": ["mean", "max"],
            "IS_LATE": ["mean"],
            "UNDERPAID": ["mean", "sum"],
            "PAYMENT_RATIO": ["mean", "min"],
            "AMT_PAYMENT": ["sum"],
        },
        "INST",
    )

#Read all CSV files and return one numeric table (one row per client).
def build_features():
    df = application_features()

    for make_features in [
        bureau_features,
        previous_application_features,
        pos_cash_features,
        credit_card_features,
        installments_features,
    ]:
        print(f"  building {make_features.__name__} ...")
        df = df.join(make_features(), how="left")  # clients without history get NaN

    # Text columns -> 0/1 columns, e.g. NAME_EDUCATION_TYPE_Higher_education
    text_columns = df.select_dtypes(exclude="number").columns
    df = pd.get_dummies(df, columns=list(text_columns), dtype=int)

    # replace special characters in column names
    df.columns = [re.sub(r"[^0-9a-zA-Z_]", "_", col) for col in df.columns]
    assert df.columns.is_unique, "two columns got the same name after cleaning"

    return df.astype("float32")

#Return the feature table, building (and saving) it the first time
def load_features():
    if CACHE_FILE.exists():
        return pd.read_pickle(CACHE_FILE)
    print("Building features (this takes a few minutes the first time)...")
    df = build_features()
    df.to_pickle(CACHE_FILE)
    return df

# Splitting the data
def split_data(df):
    """Split the feature table into 3 parts.

    train    : 80% of application_train. The model learns from this only.
    holdout  : 20% of application_train. Never used for training: this is our
               "test set" on which the final AUC is measured, because the real
               labels of application_test are secret (Kaggle only).
    kaggle   : application_test (no TARGET). Used for Kaggle predictions.

    The split uses a fixed random_state, so every script gets the same parts.
    """
    labelled = df[df["TARGET"].notna()]
    kaggle = df[df["TARGET"].isna()]
    train, holdout = train_test_split(
        labelled,
        test_size=0.2,
        stratify=labelled["TARGET"],  # keep the same share of defaulters in both
        random_state=RANDOM_STATE,
    )
    return train, holdout, kaggle

def get_X_y(df):
    #Separate the input columns (X) from the answer (y = TARGET)
    return df.drop(columns=["TARGET"]), df["TARGET"]

if __name__ == "__main__":
    features = load_features()
    print("Feature table:", features.shape)
