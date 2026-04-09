from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model and scaler if they exist
MODEL_PATH = 'alz_rf_model.pkl'
SCALER_PATH = 'alz_scaler.pkl'

model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

# Feature list (same order as training)
FEATURES = [
    'FunctionalAssessment', 'ADL', 'MMSE',
    'MemoryComplaints', 'BehavioralProblems',
    'CholesterolTriglycerides', 'DietQuality'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        input_data = {
            'FunctionalAssessment': float(data['FunctionalAssessment']),
            'ADL': float(data['ADL']),
            'MMSE': float(data['MMSE']),
            'MemoryComplaints': int(data['MemoryComplaints']),
            'BehavioralProblems': int(data['BehavioralProblems']),
            'CholesterolTriglycerides': float(data['CholesterolTriglycerides']),
            'DietQuality': float(data['DietQuality'])
        }
        input_array = np.array(list(input_data.values())).reshape(1, -1)

        if model is None:
            # Demo mode: simulate a prediction
            mmse = float(data.get('MMSE', 20))
            memory = int(data.get('MemoryComplaints', 0))
            behavioral = int(data.get('BehavioralProblems', 0))
            adl = float(data.get('ADL', 5))
            func = float(data.get('FunctionalAssessment', 5))
            score = (30 - mmse)/30 * 0.4 + memory * 0.2 + behavioral * 0.2 + (10 - adl)/10 * 0.1 + (10 - func)/10 * 0.1
            prob = min(max(score, 0.05), 0.95)
            prediction = 1 if prob > 0.5 else 0
            return jsonify({
                'prediction': prediction,
                'probability': round(prob * 100, 1),
                'risk_level': 'High Risk' if prob > 0.6 else ('Moderate Risk' if prob > 0.35 else 'Low Risk'),
                'demo_mode': True
            })

        probability = model.predict_proba(input_array)[0][1]
        prediction = model.predict(input_array)[0]
        risk_level = 'High Risk' if probability > 0.6 else ('Moderate Risk' if probability > 0.35 else 'Low Risk')

        return jsonify({
            'prediction': int(prediction),
            'probability': round(float(probability) * 100, 1),
            'risk_level': risk_level,
            'demo_mode': False
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
