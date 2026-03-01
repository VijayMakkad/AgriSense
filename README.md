# 🌾 AgriXboost (AgroSense) Crop Recommendation System

AgriXboost (backend: AgroSense) is an AI-powered agricultural tool that helps farmers and agricultural planners make informed decisions. It uses machine learning (XGBoost) to analyze soil conditions and weather data to recommend the most suitable crop to plant.

## ✨ Features

- **🧠 Machine Learning Prediction**: Uses a fine-tuned XGBoost model to predict the most suitable crop based on N, P, K, temperature, humidity, pH, and rainfall.
- **🌦️ Live Weather Integration**: Auto-fetches current temperature, humidity, and rainfall data for any city globally via the OpenWeather API.
- **📊 Visual Insights**: Provides a confidence gauge for predictions and visualizes the top 3 alternative crops using Plotly charts.
- **💧 Irrigation Suggestions**: Tailored irrigation actions (Irrigate, Monitor, or Optimal) based on crop type and environmental conditions.
- **📄 Downloadable PDF Reports**: Generates detailed, downloadable PDF reports containing the prediction, confidence, soil properties, and weather conditions.

## 🛠️ Tech Stack

- **Backend**: Python, Flask, XGBoost, NumPy, scikit-learn
- **Frontend**: Python, Streamlit, Plotly, requests, fpdf2
- **External APIs**: OpenWeatherMap API

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed on your system.

### 1. Clone the repository

```bash
git clone https://github.com/VijayMakkad/AgriSense.git
cd AgriSense
```

### 2. Backend Setup (Flask API)

The backend serves the XGBoost ML model via a REST API on port `5001`.

```bash
cd backend

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

# Install dependencies
pip install -r requirements.txt

# Run the Flask API
python app.py
```

### 3. Frontend Setup (Streamlit App)

Open a new terminal window to start the frontend interface.

```bash
cd frontend

# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`

# Install dependencies
pip install -r requirements.txt

# (Optional) Set up OpenWeather API Key: 
# Open `frontend/app.py` and replace the placeholder `OPENWEATHER_API_KEY` with your own if needed.

# Run the Streamlit application
streamlit run app.py
```

The application should now be running at `http://localhost:8501`.

## 📁 Project Structure

```text
AgriSense/
│
├── backend/                  # Flask REST API
│   ├── app.py                # Main backend application
│   ├── utils.py              # Helper functions (e.g., irrigation logic)
│   ├── requirements.txt      # Backend Python dependencies
│   └── model/
│       ├── XGBoost.json      # Trained XGBoost model weights
│       └── scaler.pkl        # (Optional) Feature scaler if available
│
└── frontend/                 # Streamlit User Interface
    ├── app.py                # Main Streamlit dashboard
    └── requirements.txt      # Frontend Python dependencies
```

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📜 License

This project is licensed under the MIT License.
