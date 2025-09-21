import pandas as pd
import joblib
import os

# Load model
model_paths = [
    "models/best_model.pkl",
    "../models/best_model.pkl", 
    "/home/ubuntu/churn-app/models/best_model.pkl"
]

pipeline = None
for path in model_paths:
    try:
        pipeline = joblib.load(path)
        print(f"✅ Model loaded from: {path}")
        break
    except FileNotFoundError:
        continue

if pipeline is None:
    raise FileNotFoundError("Could not find best_model.pkl model file")

# Load new customers dataset  
data_paths = [
    "data/new_customers.csv",
    "../data/new_customers.csv",
    "/home/ubuntu/churn-app/data/new_customers.csv"
]

new_customers = None
for path in data_paths:
    try:
        new_customers = pd.read_csv(path)
        print(f"✅ New customers data loaded from: {path}")
        break
    except FileNotFoundError:
        continue

if new_customers is None:
    raise FileNotFoundError("Could not find new_customers.csv data file")

# Predict churn probabilities
probs = pipeline.predict_proba(new_customers)[:, 1]

# ---- Custom Threshold ----
threshold = 0.35   # lower than default 0.5
y_pred = (probs >= threshold).astype(int)

# Add results to DataFrame
new_customers["Churn_Probability"] = probs.round(3)
new_customers["Predicted_Label"] = y_pred
new_customers["Recommended_Action"] = new_customers["Predicted_Label"].map({
    1: "Offer retention benefits",
    0: "No action needed"
})

# Save output
new_customers.to_csv("predictions_with_actions.csv", index=False)
print("✅ Predictions saved to predictions_with_actions.csv")