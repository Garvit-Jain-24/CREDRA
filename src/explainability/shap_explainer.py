import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd

# Load trained model
model = joblib.load("models/best_model.joblib")

# Load dataset
df = pd.read_csv("data/processed/feature_engineered_data.csv")

# Separate input features
X = df.drop(columns=["loanStatus"])

# Get preprocessor and XGBoost model
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Select 200 samples
X_sample = X.sample(200, random_state=42)

print("Borrower index:", X_sample.index[0])
print("Borrower details:")
print(X_sample.iloc[0])
print("Default probability:", model.predict_proba(X_sample.iloc[[0]])[0][1])

# Transform data
X_transformed = preprocessor.transform(X_sample)

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Create SHAP explainer
explainer = shap.TreeExplainer(classifier)

# Calculate SHAP values
shap_values = explainer(X_transformed)

# Get SHAP values for first borrower
local_values = shap_values[0].values

# Create feature importance table
import pandas as pd

importance = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Value": local_values
})

# Sort by absolute SHAP value
importance["Impact"] = importance["SHAP Value"].abs()

top_5 = importance.sort_values(
    by="Impact", ascending=False
).head(5)

print("\nTop 5 Risk Factors:")
print(top_5[["Feature", "SHAP Value"]])

# Make feature names readable
top_5["Feature"] = top_5["Feature"].str.replace(
    "num__", "", regex=False
).str.replace(
    "cat__", "", regex=False
)

print("\nUser Friendly Risk Factors:")
print(top_5[["Feature", "SHAP Value"]])

# Convert feature names into business-friendly names

name_mapping = {
    "revolvingBalance": "Revolving Balance",
    "interestRate": "Interest Rate",
    "grade_d2": "Loan Grade D2",
    "numOpenCreditLines1Year": "Credit Lines Opened in Last Year",
    "numOpenCreditLines": "Total Open Credit Lines"
}

top_5["Feature"] = top_5["Feature"].replace(name_mapping)

print("\nBusiness Friendly Risk Factors:")
print(top_5[["Feature", "SHAP Value"]].to_string(index=False))

# Add feature names
shap_values.feature_names = feature_names

# Display feature importance
shap.plots.bar(shap_values, max_display=20)

# Save plot
plt.savefig("reports/figures/shap_feature_importance.png",
            bbox_inches="tight")

print("SHAP analysis completed!")




# Beeswarm plot
shap.plots.beeswarm(shap_values, max_display=20, show=False)

plt.savefig(
    "reports/figures/shap_beeswarm.png",
    bbox_inches="tight"
)

plt.close()

print("Beeswarm plot saved successfully!")

# Explain one borrower
shap.plots.waterfall(shap_values[0], max_display=15, show=False)

plt.savefig(
    "reports/figures/shap_waterfall.png",
    bbox_inches="tight"
)

plt.close()

print("Local explanation saved successfully!")