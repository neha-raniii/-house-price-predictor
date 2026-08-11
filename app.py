"""
app.py
Flask web app that serves a form for house features and returns
a predicted median house value using the trained Random Forest model.
"""

from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained artifacts
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
COLUMNS = joblib.load("columns.pkl")

OCEAN_OPTIONS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

FORM_FIELDS = [
    ("longitude", "Longitude", -118.5),
    ("latitude", "Latitude", 34.0),
    ("housing_median_age", "Median House Age (years)", 25),
    ("total_rooms", "Total Rooms in Block", 2000),
    ("total_bedrooms", "Total Bedrooms in Block", 400),
    ("population", "Population in Block", 1000),
    ("households", "Number of Households", 400),
    ("median_income", "Median Income (in $10,000s, e.g. 5.5 = $55,000)", 5.0),
]


def build_feature_row(form):
    """Convert form input into a one-hot-encoded row matching training columns."""
    row = {
        "longitude": float(form["longitude"]),
        "latitude": float(form["latitude"]),
        "housing_median_age": float(form["housing_median_age"]),
        "total_rooms": float(form["total_rooms"]),
        "total_bedrooms": float(form["total_bedrooms"]),
        "population": float(form["population"]),
        "households": float(form["households"]),
        "median_income": float(form["median_income"]),
    }

    # one-hot encode ocean_proximity manually (drop_first=True was used in training,
    # so "<1H OCEAN" is the baseline / all-zero category)
    selected_ocean = form["ocean_proximity"]
    for opt in OCEAN_OPTIONS[1:]:  # skip baseline category
        col_name = f"ocean_proximity_{opt}"
        row[col_name] = 1.0 if selected_ocean == opt else 0.0

    # Ensure correct column order, fill any missing with 0
    ordered = [row.get(col, 0.0) for col in COLUMNS]
    return pd.DataFrame([ordered], columns=COLUMNS)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            X = build_feature_row(request.form)
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)[0]
            prediction = f"${pred:,.2f}"
        except Exception as e:
            error = f"Something went wrong: {e}"

    return render_template(
        "index.html",
        fields=FORM_FIELDS,
        ocean_options=OCEAN_OPTIONS,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
