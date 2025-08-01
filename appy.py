# Courtesy OpenAI | Compiled on Shankar AI | Aleiman Shankar Rao - System Base Labs

from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model/risk_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract values from form
    values = [float(x) for x in request.form.values()]
    input_data = np.array([values])  # shape: (1, 8)

    # Get prediction
    prediction = model.predict(input_data)[0]

    result = "High Risk (Positive)" if prediction == 1 else "Low Risk (Negative)"

    return render_template('index.html', prediction_text=f"Prediction: {result}")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

