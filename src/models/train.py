import joblib
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "processed" / "feature_engineered_data.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"


def load_and_split_data():
    df = pd.read_csv(DATA_PATH)
    print("Loaded dataset shape:", df.shape)

    X = df.drop(columns=["loanStatus"])
    y = df["loanStatus"].map({"current": 0, "default": 1})

    if y.isnull().sum() > 0:
        raise ValueError(f"Found {y.isnull().sum()} unmapped loanStatus values!")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(X_train):
    numerical_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "str"]).columns.tolist()

    print(f"\nNumerical columns ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])
    return preprocessor


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n=== {name} Results ===")
    print("ROC-AUC Score:", round(auc, 4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["current (0)", "default (1)"]))
    return auc


def train_and_compare_models(X_train, X_test, y_train, y_test):
    preprocessor = build_preprocessor(X_train)

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"\nXGBoost scale_pos_weight: {scale_pos_weight:.2f}")

    models = {
        "Logistic Regression (Baseline)": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    trained_pipes = {}
    for name, clf in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ])
        print(f"\nTraining {name}...")
        pipe.fit(X_train, y_train)
        results[name] = evaluate_model(name, pipe, X_test, y_test)
        trained_pipes[name] = pipe

    print("\n--- Model Comparison (ROC-AUC) ---")
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for name, auc in sorted_results:
        print(f"{name}: {auc:.4f}")

    # Save the best model pipeline
    best_name, best_auc = sorted_results[0]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_pipes[best_name], MODEL_PATH)
    print(f"\nSaved best model ({best_name}, ROC-AUC: {best_auc:.4f}) to: {MODEL_PATH}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    train_and_compare_models(X_train, X_test, y_train, y_test)