import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_excel("dataset.xls")

# Rename known original columns to friendly names for UI and processing
rename_map = {
    "LIMIT_BAL": "Credit_Limit",
    "SEX": "Gender",
    "EDUCATION": "Education_Level",
    "MARRIAGE": "Marital_Status",
    "AGE": "Age",
    "PAY_0": "Last_Payment_Status",
    "BILL_AMT1": "Last_Bill_Amount",
    "PAY_AMT1": "Last_Payment_Amount",
    "default payment next month": "Default",
}
data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

# Drop ID if present
if "ID" in data.columns:
    data = data.drop("ID", axis=1)

# Determine target column
if "Default" in data.columns:
    target = "Default"
else:
    target = data.columns[-1]

# Preferred feature set (matches requested UI); fall back to using all features except target
preferred_features = [
    "Credit_Limit",
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Age",
    "Last_Payment_Status",
    "Last_Bill_Amount",
    "Last_Payment_Amount",
]

if all(f in data.columns for f in preferred_features):
    X = data[preferred_features].copy()
else:
    X = data.drop(target, axis=1).copy()

y = data[target].copy()

# Coerce feature columns to numeric and impute missing values with median
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

# Encode target robustly: try numeric conversion first, else label-encode strings
y_numeric = pd.to_numeric(y, errors="coerce")
if y_numeric.isna().any():
    le = LabelEncoder()
    y = le.fit_transform(y.astype(str))
else:
    y = y_numeric

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model trained successfully")
