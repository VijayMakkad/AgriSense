from flask import Flask, request, jsonify
import numpy as np
import xgboost as xgb
import joblib
from flask_cors import CORS
from utils import irrigation_suggestion
import logging

app = Flask(__name__)
CORS(app)

# ======================== MODEL LOADING ========================

MODEL_PATH = "model/XGBoost.json"
booster = xgb.Booster()
booster.load_model(MODEL_PATH)
print("✅ XGBoost JSON model loaded successfully")

# Inspect model features
try:
    print("🔍 Model expects features:", booster.feature_names)
except:
    print("⚠️ Could not read model feature names (older version).")

# Optional scaler
try:
    SCALER_PATH = "model/scaler.pkl"
    scaler = joblib.load(SCALER_PATH)
    print("✅ Scaler loaded successfully")
except:
    scaler = None
    print("⚠️ No scaler found, continuing without it")

# Logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Crop label mapping
LABEL_MAP = [
    'apple', 'banana', 'blackgram', 'chickpea', 'coconut', 'coffee', 'cotton', 'grapes',
    'jute', 'kidneybeans', 'lentil', 'maize', 'mango', 'mothbeans', 'mungbean', 'muskmelon',
    'orange', 'papaya', 'pigeonpeas', 'pomegranate', 'rice', 'watermelon'
]

# ======================== HELPER FUNCTIONS ========================

def get_top_n_predictions(predictions, n=3):
    """Extract top N predictions with their confidence scores"""
    top_indices = np.argsort(predictions[0])[-n:][::-1]
    top_predictions = []
    
    for idx in top_indices:
        crop_name = LABEL_MAP[int(idx)] if 0 <= int(idx) < len(LABEL_MAP) else "Unknown"
        confidence = float(predictions[0][int(idx)])
        top_predictions.append([str(crop_name), float(round(confidence, 3))])
    
    return top_predictions

def validate_input(data):
    """Validate and convert input data"""
    required_fields = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    
    missing = [field for field in required_fields if field not in data]
    if missing:
        return None, f"Missing fields: {', '.join(missing)}"
    
    try:
        validated = {
            "N": float(data["N"]),
            "P": float(data["P"]),
            "K": float(data["K"]),
            "temperature": float(data["temperature"]),
            "humidity": float(data["humidity"]),
            "ph": float(data["ph"]),
            "rainfall": float(data["rainfall"])
        }
        
        # Validate ranges
        if not (0 <= validated["N"] <= 200):
            return None, "Nitrogen must be between 0 and 200"
        if not (0 <= validated["P"] <= 200):
            return None, "Phosphorus must be between 0 and 200"
        if not (0 <= validated["K"] <= 200):
            return None, "Potassium must be between 0 and 200"
        if not (-10 <= validated["temperature"] <= 60):
            return None, "Temperature must be between -10°C and 60°C"
        if not (0 <= validated["humidity"] <= 100):
            return None, "Humidity must be between 0% and 100%"
        if not (0 <= validated["ph"] <= 14):
            return None, "pH must be between 0 and 14"
        if not (0 <= validated["rainfall"] <= 500):
            return None, "Rainfall must be between 0 and 500mm"
        
        return validated, None
    
    except ValueError as e:
        return None, f"Invalid data type: {str(e)}"

# ======================== API ROUTES ========================

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        "message": "🌾 AgroSense Crop Recommendation API is running.",
        "version": "2.0",
        "available_crops": len(LABEL_MAP),
        "crops": LABEL_MAP
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint with top-3 recommendations"""
    try:
        data = request.json
        logging.debug(f"Received data: {data}")
        
        # Validate input
        validated_data, error = validate_input(data)
        if error:
            logging.error(f"Validation error: {error}")
            return jsonify({"error": error}), 400
        
        # Extract features in correct order
        N = validated_data["N"]
        P = validated_data["P"]
        K = validated_data["K"]
        temperature = validated_data["temperature"]
        humidity = validated_data["humidity"]
        ph = validated_data["ph"]
        rainfall = validated_data["rainfall"]
        
        # Create feature array
        features = np.array(
            [[N, P, K, temperature, humidity, ph, rainfall]],
            dtype=np.float32
        )
        
        # Apply scaler if available
        if scaler is not None:
            features = scaler.transform(features)
            logging.debug(f"Features scaled")
        
        # Create DMatrix and predict
        dmatrix = xgb.DMatrix(
            features,
            feature_names=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        )
        
        preds = booster.predict(dmatrix)
        logging.debug(f"Raw predictions shape: {preds.shape}")
        
        # Extract best prediction
        if preds.ndim > 1:
            class_index = int(np.argmax(preds, axis=1)[0])
            confidence = float(np.max(preds))
        else:
            class_index = int(round(float(preds[0])))
            confidence = 1.0
        
        # Get crop name
        predicted_crop = (
            LABEL_MAP[class_index]
            if 0 <= class_index < len(LABEL_MAP)
            else "Unknown"
        )
        
        # Get irrigation suggestion
        irrigation_action, reason = irrigation_suggestion(humidity, predicted_crop)
        
        # Get top 3 predictions
        top_3 = get_top_n_predictions(preds, n=3)
        logging.debug(f"Top 3 predictions: {top_3}")
        
        # Build response
        response = {
            "recommended_crop": str(predicted_crop),
            "confidence": float(round(confidence, 3)),
            "irrigation_action": str(irrigation_action),
            "reason": str(reason),
            "top_3": top_3,
            "input_features": {
                "N": float(N),
                "P": float(P),
                "K": float(K),
                "temperature": float(temperature),
                "humidity": float(humidity),
                "ph": float(ph),
                "rainfall": float(rainfall)
            }
        }
        
        logging.debug(f"Response: {response}")
        return jsonify(response), 200
    
    except Exception as e:
        logging.exception("An error occurred during prediction")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "scaler_available": scaler is not None
    }), 200


@app.route('/info', methods=['GET'])
def info():
    """Get API information and available crops"""
    return jsonify({
        "api_name": "AgroSense Crop Recommendation API",
        "version": "2.0",
        "description": "ML-powered crop recommendation based on soil and weather data",
        "total_crops": len(LABEL_MAP),
        "crops": LABEL_MAP,
        "required_fields": [
            "N (0-200)", "P (0-200)", "K (0-200)",
            "temperature (-10 to 60°C)", "humidity (0-100%)",
            "ph (0-14)", "rainfall (0-500mm)"
        ]
    }), 200


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting AgroSense Flask API")
    print("="*60)
    print(f"📍 Running on http://localhost:5001")
    print(f"🌾 Loaded {len(LABEL_MAP)} crop varieties")
    print(f"📊 Scaler status: {'✅ Loaded' if scaler else '⚠️ Not found'}")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5001, debug=False)