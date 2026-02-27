from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load saved ML model
model = joblib.load('sales_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    TV = data['TV']
    prediction = model.predict(np.array([[TV]]))
    return jsonify({'Predicted_Sales': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)
