import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "feature_engineered_data.csv"

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

def load_data_and_model():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["loanStatus"])
    y = df["loanStatus"].map({"current": 0, "default": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    return model, X_test, y_test




def get_default_probabilities(model, X_test):

    y_probabilities = model.predict_proba(X_test)[:, 1]
   # print(y_probabilities)


    return y_probabilities




def evaluate_thresholds(y_test, y_probabilities):

    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    results = []

    for threshold in thresholds:

        y_pred = (y_probabilities >= threshold).astype(int)

      #  print(y_pred)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        })

    results_df = pd.DataFrame(results)
   # print(results_df)

    return results_df




def select_best_threshold(results_df):

    eligible_results = results_df[results_df["Recall"] >= 0.80]

    if eligible_results.empty:
        raise ValueError("No threshold satisfies the minimum recall of 80%.")

    best_result = eligible_results.sort_values(
        by=["Precision", "Recall"],
        ascending=False
    ).iloc[0]

    return best_result



def main():

    model, X_test, y_test = load_data_and_model()

    y_probabilities = get_default_probabilities(model, X_test)

    results_df = evaluate_thresholds(y_test, y_probabilities)

    print("\n--- Threshold Comparison ---")
    print(results_df.round(4).to_string(index=False))

    best_result = select_best_threshold(results_df)

    print("\n--- Best Threshold ---")
    print(best_result)

    best_threshold = best_result["Threshold"]

    y_pred = (y_probabilities >= best_threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Confusion Matrix ---")  
    print(cm)

    tn, fp, fn, tp = cm.ravel()

    print("\nTrue Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)


if __name__ == "__main__":
    main()
    


