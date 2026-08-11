"""
train_model.py
Trains a Random Forest Regressor on the California Housing dataset
to predict median house values based on district features.
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import pandas as pd
import joblib

# 1. Load dataset (20,640 rows, California housing data)
df = pd.read_csv("housing.csv")

# Drop rows with missing values (total_bedrooms has ~200 nulls)
df = df.dropna()

# One-hot encode the categorical column
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# 5. Evaluate
preds = model.predict(X_test_scaled)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)

print(f"Dataset size: {len(df)} rows")
print(f"R2 Score: {r2:.4f}")
print(f"MAE: ${mae:,.2f}")

# 6. Save model + scaler + column order for the Flask app
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "columns.pkl")
print("\nSaved model.pkl, scaler.pkl, columns.pkl")
