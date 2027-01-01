import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Dataset path
DATA_PATH = ROOT_DIR / "data" / "processed" / "feature_engineered_data.csv"

# Model path
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"


def load_data_and_model():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = df.drop(columns=["loanStatus"])
    y = df["loanStatus"].map({"current": 0, "default": 1})

    # Check target values
    if y.isnull().sum() > 0:
        raise ValueError("Unmapped loanStatus values found!")

    # Load trained model
    model = joblib.load(MODEL_PATH)

    return model, X, y



def perform_cross_validation(model, X, y):

    # Create 5-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Perform cross-validation
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
        n_jobs=-1
    )

    return scores


def display_validation_results(scores):

    train_scores = scores["train_score"]
    validation_scores = scores["test_score"]

    print("\n----- Cross Validation Results -----")

    print("\nTraining ROC-AUC Scores:")
    print(train_scores)

    print("\nValidation ROC-AUC Scores:")
    print(validation_scores)

    print("\nAverage Training ROC-AUC:")
    print(round(train_scores.mean(), 4))

    print("\nAverage Validation ROC-AUC:")
    print(round(validation_scores.mean(), 4))

    print("\nValidation Standard Deviation:")
    print(round(validation_scores.std(), 4))



def analyze_generalization(scores):

    train_mean = scores["train_score"].mean()
    validation_mean = scores["test_score"].mean()

    generalization_gap = train_mean - validation_mean

    print("\n----- Generalization Analysis -----")

    print("Training Score:", round(train_mean, 4))
    print("Validation Score:", round(validation_mean, 4))

    print("Generalization Gap:", round(generalization_gap, 4))


if __name__ == "__main__":

    model, X, y = load_data_and_model()

    scores = perform_cross_validation(model, X, y)

    display_validation_results(scores)

    analyze_generalization(scores)