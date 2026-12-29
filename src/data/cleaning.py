import pandas as pd
import numpy as np
from pathlib import Path


# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Dataset paths
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Loan_Borrower_Merged.csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

def save_cleaned_data(df):

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "cleaned_data.csv"

    df.to_csv(output_path, index=False)

    print("\nCleaned dataset saved successfully!")
    print("File location:", output_path)
    print("Final shape:", df.shape)


def load_raw_data():

    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)

    return df

def remove_duplicates(df):

    # Check exact duplicate rows
    exact_duplicates = df.duplicated().sum()
    print("Exact Duplicate Rows:", exact_duplicates)

    # Check duplicate loan IDs
    duplicate_loan_ids = df["loanId"].duplicated().sum()
    print("Duplicate Loan IDs:", duplicate_loan_ids)

    # Check duplicate member IDs
    duplicate_member_ids = df["memberId"].duplicated().sum()
    print("Duplicate Member IDs:", duplicate_member_ids)


    print("\nShape after removing exact duplicates:", df.shape)

    return df


def analyze_missing_values(df):

    missing_count = df.isnull().sum()

    missing_percentage = (
        df.isnull().sum() / len(df)
    ) * 100

    missing_report = pd.DataFrame({
        "Missing Count": missing_count,
        "Missing Percentage": missing_percentage
    })

    missing_report = missing_report[
        missing_report["Missing Count"] > 0
    ]

    df.dropna(inplace=True)
    print(df.shape)

    return df



def standardize_categorical_data(df):

    categorical_cols = df.select_dtypes(
        include=["object"]
    ).columns

    for col in categorical_cols:

        df[col] = (
            df[col]
            .str.strip()
            .str.lower()
        )
    return df

def remove_unneccessary_column(df):
    columns=["loanId","memberId","date"]
    df=df.drop(columns=columns)
    print(df.shape)
    return df

def check_invalid_values(df):

    print("\n--- Invalid Value Analysis ---")

    checks = {
        "annualIncome": df["annualIncome"] < 0,
        "loanAmount": df["loanAmount"] <= 0,
        "interestRate": df["interestRate"] < 0,
        "monthlyPayment": df["monthlyPayment"] < 0,
        "dtiRatio": df["dtiRatio"] < 0,
        "revolvingBalance": df["revolvingBalance"] < 0,
        "lengthCreditHistory": df["lengthCreditHistory"] < 0,
        "numTotalCreditLines": df["numTotalCreditLines"] < 0,
        "numOpenCreditLines": df["numOpenCreditLines"] < 0,
        "numDerogatoryRec": df["numDerogatoryRec"] < 0
    }

    for col, condition in checks.items():

        print(f"{col}: {condition.sum()} invalid records")



if __name__ == "__main__":

    df = load_raw_data()

    df = remove_duplicates(df)

    df= analyze_missing_values(df)

    df = standardize_categorical_data(df)

    df=remove_unneccessary_column(df)

    check_invalid_values(df)
    save_cleaned_data(df)