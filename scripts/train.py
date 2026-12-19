import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, record_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from preprocess import RANDOM_STATE, ROOT, get_X_y, load_features, split_data

MODEL_DIR = ROOT / "results" / "model"
MODEL_FILE = MODEL_DIR / "model.pkl"

PARAMS = dict(
    n_estimators=3000,       # Maximum number of trees
    learning_rate=0.05,
    num_leaves=12,           # Maximum number of leaves per tree (tree complexity)
    min_child_samples=200,   # Minimum number of samples required in each leaf
    subsample=0.7,           # Percentage of training rows sampled per iteration ****
    subsample_freq=1,        # Perform row sampling at every iteration
    colsample_bytree=0.4,    # Percentage of features randomly selected per tree
    reg_alpha=2.0,           # L1 regularization to reduce model complexity
    reg_lambda=10.0,         # L2 regularization to penalize large leaf weights
    random_state=RANDOM_STATE,
    n_jobs=-1,               # Use all available CPU cores
    verbose=-1,
)

EARLY_STOPPING_ROUNDS = 50
MIN_IMPROVEMENT = 0.0002  # smaller AUC gains than this do not count as progress

def train_model(X_fit, y_fit, X_val, y_val):
    history = {}  #LightGBM AUC after every tree, for both sets
    model = LGBMClassifier(**PARAMS)
    model.fit(
        X_fit,
        y_fit,
        eval_X=(X_fit, X_val),
        eval_y=(y_fit, y_val),
        eval_names=["train", "validation"],
        eval_metric="auc",
        callbacks=[
            early_stopping(EARLY_STOPPING_ROUNDS, min_delta=MIN_IMPROVEMENT, verbose=False),
            record_evaluation(history),
        ],
    )
    return model, history

def learning_curve_by_size(X_fit, y_fit, X_val, y_val, n_trees):
    #Train on 10%, 25%, ... 100% of the data and measure train/validation AUC
    sizes, train_scores, val_scores = [], [], []
    for fraction in [0.1, 0.25, 0.5, 0.75, 1.0]:
        if fraction < 1:
            X_part, _, y_part, _ = train_test_split(
                X_fit, y_fit, train_size=fraction, stratify=y_fit, random_state=RANDOM_STATE
            )
        else:
            X_part, y_part = X_fit, y_fit
        params = {**PARAMS, "n_estimators": n_trees}  # same number of trees every time
        model = LGBMClassifier(**params).fit(X_part, y_part)
        sizes.append(len(X_part))
        train_scores.append(roc_auc_score(y_part, model.predict_proba(X_part)[:, 1]))
        val_scores.append(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
        print(f"  {len(X_part):>7} clients: train AUC {train_scores[-1]:.3f} | validation AUC {val_scores[-1]:.3f}")
    return sizes, train_scores, val_scores


def plot_learning_curves(history, best_iteration, size_curve):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

    left.plot(history["train"]["auc"], label="train")
    left.plot(history["validation"]["auc"], label="validation")
    left.axvline(best_iteration, color="red", linestyle="--", label=f"early stop ({best_iteration} trees)")
    left.set_xlabel("Number of trees (iterations)")
    left.set_ylabel("AUC")
    left.set_title("Learning curve: AUC vs number of trees")
    left.legend()

    sizes, train_scores, val_scores = size_curve
    right.plot(sizes, train_scores, "o-", label="train")
    right.plot(sizes, val_scores, "o-", label="validation")
    right.set_xlabel("Number of training clients")
    right.set_ylabel("AUC")
    right.set_title("Learning curve: AUC vs training set size")
    right.legend()

    fig.tight_layout()
    fig.savefig(MODEL_DIR / "learning_curves.png", dpi=120)
    plt.close(fig)


def save_feature_importance(model, feature_names):
    # Importance = "gain": how much the feature improved the model's splits, shown as a percentage of the total. 
    importance = pd.Series(model.booster_.feature_importance("gain"), index=feature_names)
    importance = (100 * importance / importance.sum()).sort_values(ascending=False)
    importance.rename("importance_percent").to_csv(MODEL_DIR / "feature_importance.csv")

    #FIGURE
    fig, ax = plt.subplots(figsize=(10, 0.2 * len(importance) + 2))
    importance[::-1].plot.barh(ax=ax)  # reversed so the best feature is on top
    ax.set_xlabel("Importance (% of total gain)")
    ax.set_title(f"Importance of all {len(importance)} features used by the model")
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "feature_importance.png", dpi=100)
    plt.close(fig)
    
    print("Top 10 features:\n", importance.head(10).round(2).to_string())


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, _, _ = split_data(load_features())  # the hold-out and Kaggle parts are ignored
    X, y = get_X_y(train)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Fit on {len(X_fit)} clients, validate on {len(X_val)}, {X.shape[1]} features")

    model, history = train_model(X_fit, y_fit, X_val, y_val)
    best = model.best_iteration_
    print(f"Stopped at {best} trees")
    print(f"Train AUC: {history['train']['auc'][best - 1]:.3f}")
    print(f"Validation AUC: {history['validation']['auc'][best - 1]:.3f}")

    print("Learning curve by training set size:")
    size_curve = learning_curve_by_size(X_fit, y_fit, X_val, y_val, best)
    plot_learning_curves(history, best, size_curve)
    save_feature_importance(model, list(X.columns))

    joblib.dump({"model": model, "features": list(X.columns)}, MODEL_FILE)
    print("Model saved to", MODEL_FILE)

if __name__ == "__main__":
    main()
