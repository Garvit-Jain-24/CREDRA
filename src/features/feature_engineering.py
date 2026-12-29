import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "cleaned_data.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "feature_engineered_data.csv"

def save_feature_engineered_data(df):

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature-engineered dataset saved successfully!")
    print("File location:", OUTPUT_PATH)
    print("Final dataset shape:", df.shape)


def load_cleaned_data():

    df = pd.read_csv(INPUT_PATH)

    print("Cleaned dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


def create_basic_features(df):

    print("\n--- Creating Basic Features ---")

    # 1. Monthly Income
    df["monthly_income"] = df["annualIncome"] / 12

    # 2. Loan to Income Ratio
    df["loan_income_ratio"] = (
        df["loanAmount"] / df["annualIncome"]
    )

    # 3. Open Credit Ratio
    df["open_credit_ratio"] = (
        df["numOpenCreditLines"] /
        df["numTotalCreditLines"]
    )

    # EMI to Monthly Income Ratio
    df["emi_income_ratio"] = (
       df["monthlyPayment"] / df["monthly_income"]
     )

    print("New features created successfully!")

    return df





if __name__ == "__main__":

    df = load_cleaned_data()

    df = create_basic_features(df)

    print("\nUpdated Dataset Shape:", df.shape)

    save_feature_engineered_data(df)