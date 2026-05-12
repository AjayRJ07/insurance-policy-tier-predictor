from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ---------------- LOAD ARTIFACTS ----------------
model = joblib.load("policy_tier_model_tuned.pkl")
label_encoder = joblib.load("policy_tier_encoder.pkl")
selected_features = joblib.load("selected_features.pkl")

# ---------------- HOME ROUTE ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICTION ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():

    # input from form
    input_data = {
        "charges": float(request.form["charges"]),
        "Annual_Income": float(request.form["Annual_Income"]),
        "Monthly_Premium": float(request.form["Monthly_Premium"]),
        "children": int(request.form["children"]),
        "smoker": request.form["smoker"].lower(),
        "region": request.form["region"].lower(),
        "age_group": request.form["age_group"].lower(),
        "sex": request.form["sex"].lower()
    }

    # Convert to DataFrame
    df_input = pd.DataFrame([input_data])

    # One-hot encode input
    df_input = pd.get_dummies(df_input)

    # ALIGN COLUMNS ( MOST IMPORTANT FIX )
    for col in selected_features:
        if col not in df_input.columns:
            df_input[col] = 0

    # Drop extra columns (if any)
    df_input = df_input[selected_features]

    # Prediction
    prediction_encoded = model.predict(df_input)
    prediction_label = label_encoder.inverse_transform(prediction_encoded)[0]

    return render_template(
        "index.html",
        prediction=prediction_label
    )

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
