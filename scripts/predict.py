import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from preprocess import ROOT, get_X_y, load_features, split_data

MODEL_FILE = ROOT / "results" / "model" / "model.pkl"
SUBMISSION_FILE = ROOT / "results" / "model" / "submission.csv"

def main():
    saved = joblib.load(MODEL_FILE)
    model, feature_names = saved["model"], saved["features"]

    _, holdout, kaggle = split_data(load_features())

    # AUC on the hold-out test set (labels known)
    X_test, y_test = get_X_y(holdout)
    probabilities = model.predict_proba(X_test[feature_names])[:, 1]
    print(f"AUC on test set: {roc_auc_score(y_test, probabilities):.2f}")

    # Probability of default for the Kaggle test clients (labels unknown)
    kaggle_probabilities = model.predict_proba(kaggle.drop(columns=["TARGET"])[feature_names])[:, 1]
    submission = pd.DataFrame({"SK_ID_CURR": kaggle.index.astype(int), "TARGET": kaggle_probabilities})
    submission.to_csv(SUBMISSION_FILE, index=False)
    print("Kaggle submission saved to", SUBMISSION_FILE)

if __name__ == "__main__":
    main()
