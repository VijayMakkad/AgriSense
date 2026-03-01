import streamlit as st
import requests
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import os
from dotenv import load_dotenv

load_dotenv()

# ======================== CONFIGURATION ========================

API_URL = "http://localhost:5001/predict"
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "YOUR_API_KEY_HERE")  # Get from .env or openweathermap.org
st.set_page_config(page_title="🌾 AgriXboost", layout="wide")

# ======================== UTILITY FUNCTIONS ========================

def fetch_weather(city):
    """Fetch weather data from OpenWeatherMap API"""
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=5)
        data = response.json()
        
        if response.status_code == 200:
            return {
                "temperature": round(data["main"]["temp"], 1),
                "humidity": data["main"]["humidity"],
                "rainfall": data.get("rain", {}).get("1h", 0),
                "city": data["name"],
                "country": data["sys"]["country"],
                "success": True
            }
        else:
            return {"success": False, "error": data.get("message", "City not found")}
    except Exception as e:
        return {"success": False, "error": str(e)}

def create_confidence_gauge(confidence):
    """Create a Plotly gauge chart for confidence visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Model Confidence"},
        delta={"reference": 80},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 50], "color": "lightgray"},
                {"range": [50, 80], "color": "gray"},
                {"range": [80, 100], "color": "lightgreen"}
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": 90
            }
        }
    ))
    fig.update_layout(height=400)
    return fig

def create_top3_comparison(top_3):
    """Create a bar chart comparing top 3 crops"""
    if not top_3 or len(top_3) == 0:
        return None
    
    crops = [item[0] for item in top_3]
    confidences = [item[1] * 100 for item in top_3]
    
    fig = px.bar(
        x=confidences,
        y=crops,
        orientation="h",
        labels={"x": "Confidence (%)", "y": "Crop"},
        title="Top 3 Crop Recommendations",
        color=confidences,
        color_continuous_scale="Viridis"
    )
    fig.update_layout(height=350, showlegend=False)
    return fig

def generate_pdf_report(crop, confidence, irrigation, soil_data, weather_data):
    """Generate a PDF report using fpdf2"""
    try:
        from fpdf import FPDF
        
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "AgriXboost Crop Recommendation Report", ln=True, align="C")
        
        pdf.set_font("Arial", "", 10)
        pdf.ln(5)
        pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        
        pdf.set_font("Arial", "B", 12)
        pdf.ln(5)
        pdf.cell(0, 10, "Recommended Crop", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 10, f"{crop.upper()} (Confidence: {confidence*100:.2f}%)", ln=True)
        
        pdf.set_font("Arial", "B", 12)
        pdf.ln(5)
        pdf.cell(0, 10, "Irrigation Suggestion", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(0, 5, irrigation)
        
        pdf.set_font("Arial", "B", 12)
        pdf.ln(5)
        pdf.cell(0, 10, "Soil Properties", ln=True)
        pdf.set_font("Arial", "", 10)
        for key, val in soil_data.items():
            pdf.cell(0, 5, f"{key}: {val}", ln=True)
        
        pdf.set_font("Arial", "B", 12)
        pdf.ln(3)
        pdf.cell(0, 10, "Weather Conditions", ln=True)
        pdf.set_font("Arial", "", 10)
        for key, val in weather_data.items():
            pdf.cell(0, 5, f"{key}: {val}", ln=True)
        
        # Convert bytearray to bytes before returning
        pdf_output = pdf.output(dest="S")
        if isinstance(pdf_output, bytearray):
            pdf_output = bytes(pdf_output)
        return pdf_output
    except ImportError:
        st.warning("⚠️ fpdf2 not installed. Run: pip install fpdf2")
        return None

# ======================== HEADER ========================

st.title("🌾 AgriXboost Crop Recommendation System")
st.caption("AI-powered soil and weather analysis for smarter crop planning 🌱")

# ======================== SIDEBAR ========================

st.sidebar.header("⚙️ Model Settings")
model_choice = st.sidebar.selectbox(
    "Select ML Model",
    ["xgboost_json"],
    help="Choose the model backend for prediction"
)

st.sidebar.markdown("---")
weather_mode = st.sidebar.radio(
    "🌦️ Weather Input Mode",
    ["Manual Entry", "Auto-fetch (OpenWeather)"],
    help="Choose how to input weather data"
)

st.sidebar.markdown("---")
st.sidebar.write("Developed by **Team AgriXboost**")
st.sidebar.caption("Flask API → Streamlit UI | XGBoost-based Crop Recommender")

# ======================== WEATHER & SOIL INPUT ========================

col1, col2 = st.columns(2)

with col1:
    st.subheader("🌱 Soil Properties")
    N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0)
    P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0)
    K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0)
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)

with col2:
    st.subheader("🌦️ Weather Conditions")
    
    if weather_mode == "Auto-fetch (OpenWeather)":
        city = st.text_input("Enter City Name", value="London", placeholder="e.g., New York, Mumbai")
        
        if st.button("🌐 Fetch Weather Data", use_container_width=True):
            with st.spinner("Fetching weather..."):
                weather_result = fetch_weather(city)
                
                if weather_result["success"]:
                    st.success(f"✅ Weather fetched for {weather_result['city']}, {weather_result['country']}")
                    st.session_state.temperature = weather_result["temperature"]
                    st.session_state.humidity = weather_result["humidity"]
                    st.session_state.rainfall = weather_result["rainfall"]
                else:
                    st.error(f"❌ {weather_result['error']}")
        
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-10.0,
            max_value=60.0,
            value=float(st.session_state.get("temperature", 25.0))
        )
        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(st.session_state.get("humidity", 70.0))
        )
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.get("rainfall", 80.0))
        )
    else:
        temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=80.0)

st.markdown("---")

# ======================== PREDICTION ========================

if st.button("🌾 Get Crop Recommendation", use_container_width=True):
    payload = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
        "model": model_choice
    }

    with st.spinner("🚀 Connecting to AgriXboost backend..."):
        try:
            res = requests.post(API_URL, json=payload, timeout=10)
            result = res.json()

            if "error" in result:
                st.error(f"❌ Error: {result['error']}")
            else:
                # Store results in session for PDF generation
                st.session_state.last_result = result
                st.session_state.last_payload = payload
                
                # -------- Main Result --------
                st.success(f"✅ Recommended Crop: **{result['recommended_crop'].upper()}**")

                # -------- Confidence Gauge --------
                st.markdown("### 📊 Model Confidence")
                gauge_fig = create_confidence_gauge(result["confidence"])
                st.plotly_chart(gauge_fig, use_container_width=True)
                st.info(f"Confidence Score: **{result['confidence'] * 100:.2f}%**")

                # -------- Top 3 Comparison --------
                if "top_3" in result and len(result["top_3"]) > 0:
                    st.markdown("### 🏆 Top 3 Crop Alternatives")
                    comparison_fig = create_top3_comparison(result["top_3"])
                    if comparison_fig:
                        st.plotly_chart(comparison_fig, use_container_width=True)

                # -------- Irrigation Suggestion --------
                st.markdown("### 💧 Irrigation Recommendation")
                if result["irrigation_action"] == "IRRIGATE":
                    st.warning(f"💧 {result['reason']}")
                elif result["irrigation_action"] == "MONITOR":
                    st.info(f"👀 {result['reason']}")
                else:
                    st.success(f"🌤️ {result['reason']}")

                # -------- PDF Download --------
                st.markdown("---")
                soil_data = {
                    "Nitrogen (N)": f"{N} mg/kg",
                    "Phosphorus (P)": f"{P} mg/kg",
                    "Potassium (K)": f"{K} mg/kg",
                    "pH": f"{ph}"
                }
                weather_data = {
                    "Temperature": f"{temperature}°C",
                    "Humidity": f"{humidity}%",
                    "Rainfall": f"{rainfall} mm"
                }
                
                pdf_bytes = generate_pdf_report(
                    result['recommended_crop'],
                    result['confidence'],
                    result['reason'],
                    soil_data,
                    weather_data
                )
                
                if pdf_bytes:
                    st.download_button(
                        label="📥 Download Report (PDF)",
                        data=pdf_bytes,
                        file_name=f"AgriXboost_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

        except Exception as e:
            st.error(f"⚠️ Could not connect to backend: {e}")

# ======================== FOOTER ========================

st.markdown("---")
st.caption(
    "Built with ❤️ by Team AgriXboost — Powered by Flask + Streamlit + XGBoost\n"
    "📊 Use soil and climate data to make informed agricultural decisions."
)
st.caption(
    "⚙️ **Setup Required**: Set `OPENWEATHER_API_KEY` at the top of this file. Get one free from [openweathermap.org](https://openweathermap.org/api)"
)