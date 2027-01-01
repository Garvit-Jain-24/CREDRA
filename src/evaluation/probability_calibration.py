import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    log_loss
)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "feature_engineered_data.csv"

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

def load_data_and_model():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["loanStatus"])
    y = df["loanStatus"].map({"current": 0, "default": 1})

    if y.isnull().sum() > 0:
        raise ValueError("Unmapped loanStatus values found!")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    return model, X_train, X_test, y_train, y_test



def evaluate_uncalibrated_model(model, X_test, y_test):

    y_probabilities = model.predict_proba(X_test)[:, 1]

    brier = brier_score_loss(y_test, y_probabilities)

    loss = log_loss(y_test, y_probabilities)

    print("\n--- Uncalibrated Model Results ---")

    print("Brier Score:", round(brier, 4))

    print("Log Loss:", round(loss, 4))

    return y_probabilities



def calibrate_model(model, X_train, y_train):

    calibrated_model = CalibratedClassifierCV(
        estimator=model,
        method="sigmoid",
        cv=5
    )

    calibrated_model.fit(X_train, y_train)

    return calibrated_model


def evaluate_calibrated_model(calibrated_model, X_test, y_test):

    calibrated_probabilities = calibrated_model.predict_proba(X_test)[:, 1]

    brier = brier_score_loss(y_test, calibrated_probabilities)

    loss = log_loss(y_test, calibrated_probabilities)

    print("\n--- Calibrated Model Results ---")

    print("Brier Score:", round(brier, 4))

    print("Log Loss:", round(loss, 4))

    return calibrated_probabilities


def main():

    model, X_train, X_test, y_train, y_test = load_data_and_model()

    # Original model evaluation
    y_probabilities = evaluate_uncalibrated_model(
        model, X_test, y_test
    )

    # Calibrate model
    calibrated_model = calibrate_model(
        model, X_train, y_train
    )

    # Calibrated model evaluation
    calibrated_probabilities = evaluate_calibrated_model(
        calibrated_model, X_test, y_test
    )

    joblib.dump(
    calibrated_model,
    ROOT_DIR / "models" / "calibrated_model.joblib"
    )

    print("\nCalibrated model saved successfully!")


if __name__ == "__main__":
    main()




