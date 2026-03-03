from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load only model
model = pickle.load(open("churn_model.pkl", "rb"))

def safe_float(value):
    try:
        if value is None or value.strip() == "":
            return 0.0
        return float(value)
    except:
        return 0.0

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            safe_float(request.form.get("Account_length")),
            safe_float(request.form.get("Area_code")),
            safe_float(request.form.get("International_plan")),
            safe_float(request.form.get("Voice_mail_plan")),
            safe_float(request.form.get("Number_vmail_messages")),
            safe_float(request.form.get("Total_day_minutes")),
            safe_float(request.form.get("Total_day_calls")),
            safe_float(request.form.get("Total_day_charge")),
            safe_float(request.form.get("Total_eve_minutes")),
            safe_float(request.form.get("Total_eve_calls")),
            safe_float(request.form.get("Total_eve_charge")),
            safe_float(request.form.get("Total_night_minutes")),
            safe_float(request.form.get("Total_night_calls")),
            safe_float(request.form.get("Total_night_charge")),
            safe_float(request.form.get("Total_intl_minutes")),
            safe_float(request.form.get("Total_intl_calls")),
            safe_float(request.form.get("Total_intl_charge")),
            safe_float(request.form.get("Customer_service_calls"))
        ]

        final_features = np.array([features])
        prediction = model.predict(final_features)

        if prediction[0] == 1:
            result = "Customer Will Churn ❌"
        else:
            result = "Customer Will Not Churn ✅"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)