from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

# Initialize Flask application
app = Flask(__name__)

# Load the trained machine learning model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "best_house_price_model.pkl"
model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    """Render the house price prediction form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Collect house details from the form and return the predicted price."""
    try:
        input_data = {
            "area": float(request.form["area"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "stories": int(request.form["stories"]),
            "mainroad": request.form["mainroad"],
            "guestroom": request.form["guestroom"],
            "basement": request.form["basement"],
            "hotwaterheating": request.form["hotwaterheating"],
            "airconditioning": request.form["airconditioning"],
            "parking": int(request.form["parking"]),
            "prefarea": request.form["prefarea"],
            "furnishingstatus": request.form["furnishingstatus"],
        }

        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)[0]

        return render_template(
            "index.html",
            prediction=round(float(prediction), 2),
        )
    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid house details.",
        )


if __name__ == "__main__":
    app.run(debug=True)
