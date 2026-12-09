import streamlit as st
import os
import json
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import tensorflow as tf

# Set page layout to wide mode and customize title
st.set_page_config(
    page_title="Jet Engine RUL Prediction Dashboard",
    page_icon="✈️",
    layout="wide"
)

# --- 1. Load Artifacts (Cached) ---
@st.cache_resource
def load_artifacts():
    # Load config
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    # Load scaler
    scaler = joblib.load('scaler.pkl')
    
    # Load Model
    model = tf.keras.models.load_model('model.keras')
    
    return config, scaler, model

try:
    config, scaler, model = load_artifacts()
    feature_cols = config["feature_cols"]
    window_size = config["window_size"]
    rul_clip_value = config["rul_clip_value"]
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# --- 2. Title and Header ---
st.title("✈️ Turbofan Engine Remaining Useful Life (RUL) Predictor")
st.markdown("Predict structural health and estimate Remaining Useful Life (RUL) using NASA's CMAPSS dataset and deep learning (LSTM).")

# --- 3. Sidebar Configuration ---
st.sidebar.header("Configuration Panel")
data_source = st.sidebar.radio("Select Data Source", ["Use Demo Engine", "Upload Custom CSV"])

df = None
selected_unit = None

if data_source == "Use Demo Engine":
    if os.path.exists('demo_engine.csv'):
        demo_df = pd.read_csv('demo_engine.csv')
        units = sorted(demo_df['unit_id'].unique().tolist())
        selected_unit = st.sidebar.selectbox("Choose Engine Unit", units)
        df = demo_df[demo_df['unit_id'] == selected_unit].copy()
        st.sidebar.success(f"Loaded Demo Engine Unit {selected_unit} with {len(df)} operational cycles.")
    else:
        st.sidebar.error("demo_engine.csv not found!")
else:
    uploaded_file = st.sidebar.file_uploader("Upload Raw Turbofan Log (CSV)", type=["csv"])
    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            
            # Validate necessary columns
            required_cols = ['unit_id', 'cycle']
            missing_cols = [col for col in required_cols if col not in user_df.columns]
            if missing_cols:
                st.sidebar.error(f"Invalid format! CSV must contain {missing_cols} columns.")
            else:
                units = sorted(user_df['unit_id'].unique().tolist())
                selected_unit = st.sidebar.selectbox("Choose Engine Unit", units)
                df = user_df[user_df['unit_id'] == selected_unit].copy()
                st.sidebar.success(f"Successfully parsed Unit {selected_unit} with {len(df)} cycles.")
        except Exception as e:
            st.sidebar.error(f"Error parsing file: {e}")

# --- 4. Main App Logic ---
if df is not None and not df.empty:
    df = df.sort_values(by='cycle').reset_index(drop=True)
    total_cycles = len(df)
    
    # Determine operational slide limit
    slider_val = st.slider("Select Operating Cycle to Check RUL", 
                           min_value=1, max_value=total_cycles, value=total_cycles)
    
    # Subset dataset up to current slider_val
    df_subset = df.iloc[:slider_val].copy()
    
    # --- Sequence Processing & Scaling Helper ---
    def process_and_predict(data_frame):
        # Scale required features
        scaled_features = scaler.transform(data_frame[feature_cols])
        
        # Prepare inputs
        if len(scaled_features) < window_size:
            pad_len = window_size - len(scaled_features)
            pad_matrix = np.repeat(scaled_features[[0], :], pad_len, axis=0)
            sequence = np.vstack([pad_matrix, scaled_features])
        else:
            sequence = scaled_features[-window_size:]
            
        sequence = np.expand_dims(sequence, axis=0) # Reshape to (1, 30, num_features)
        predicted_rul = model.predict(sequence, verbose=0).squeeze().item()
        return max(0.0, float(predicted_rul))
    
    # Compute current prediction
    current_prediction = process_and_predict(df_subset)
    
    # Compute history RUL for trend chart
    history_predictions = []
    for cycle_idx in range(1, total_cycles + 1):
        history_predictions.append(process_and_predict(df.iloc[:cycle_idx]))

    # Main Tab Layout
    tab_dashboard, tab_sensors, tab_about = st.tabs(["📊 Health Dashboard", "📈 Sensor Diagnostics", "ℹ️ About System"]
    )
    
    with tab_dashboard:
        # Metric columns
        col1, col2, col3 = st.columns(3)
        
        # Status logic
        if current_prediction > 80:
            status_label = "HEALTHY"
            status_color = "green"
        elif current_prediction > 30:
            status_label = "WARNING"
            status_color = "orange"
        else:
            status_label = "CRITICAL"
            status_color = "red"
            
        with col1:
            st.metric(label="Predicted Remaining Useful Life (RUL)", value=f"{current_prediction:.1f} Cycles")
        with col2:
            st.markdown(f"### Health Status\n<span style='color:{status_color}; font-size:24px; font-weight:bold;'>{status_label}</span>", unsafe_allow_html=True)
        with col3:
            st.metric(label="Cycles Completed", value=f"{slider_val} / {total_cycles}")
            
        # Progress Bar
        norm_progress = min(1.0, current_prediction / rul_clip_value)
        st.progress(norm_progress, text=f"RUL Safety Buffer Percentage: {norm_progress*100:.1f}%")
        
        # Plotly degradation trend chart
        st.subheader("Degradation Curve / RUL History")
        fig_degrade = go.Figure()
        fig_degrade.add_trace(go.Scatter(
            x=list(range(1, total_cycles + 1)), 
            y=history_predictions, 
            mode='lines', 
            name='Predicted RUL History', 
            line=dict(color='royalblue', width=3)
        ))
        # Indicator vertical line indicating selected point
        fig_degrade.add_vline(x=slider_val, line_dash="dash", line_color="red", 
                              annotation_text=f"Selected Cycle: {slider_val}", annotation_position="top right")
        
        fig_degrade.update_layout(
            title=f"Predicted RUL over Total Operating Lifetime (Unit {selected_unit})",
            xaxis_title="Operating Cycles",
            yaxis_title="RUL Estimation (Clipped at 125)",
            template="plotly_dark"
        )
        st.plotly_chart(fig_degrade, use_container_width=True)
        
    with tab_sensors:
        st.subheader("Sensor Observation Trends")
        # Multi-select for sensors
        sensor_choice = st.multiselect("Select Sensors to Visualize:", feature_cols, default=feature_cols[:3])
        
        if sensor_choice:
            fig_sensor = go.Figure()
            for sens in sensor_choice:
                # Plot raw values from raw loaded sub-dataframe
                fig_sensor.add_trace(go.Scatter(
                    x=df['cycle'], 
                    y=df[sens], 
                    mode='lines', 
                    name=sens
                ))
            fig_sensor.add_vline(x=slider_val, line_dash="dash", line_color="white")
            fig_sensor.update_layout(
                title="Raw Sensor Streams across Operational Cycles",
                xaxis_title="Cycle",
                yaxis_title="Value",
                template="plotly_dark"
            )
            st.plotly_chart(fig_sensor, use_container_width=True)
        else:
            st.info("Please choose one or more sensors from the selector above to monitor operational values.")
            
    with tab_about:
        st.subheader("Project Details & Evaluation Overview")
        st.markdown(f"""
        ### Background
        The **NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) Dataset** contains complex multi-variate 
        time-series logs simulated under various engine degradation environments. It is a benchmark dataset for predictive maintenance strategies.
        
        ### Predictive Pipeline Settings
        - **Deep Model**: Stacked LSTM (Long Short-Term Memory Network)
        - **Sliding Sequence Window**: `{window_size}` previous cycles used to compute next step RUL
        - **RUL Ceiling Limitation**: Clipped at `{rul_clip_value}` based on piecewise-linear wear assumption
        - **Input Sensors**: `{len(feature_cols)}` active non-constant features evaluated
        
        ### Offline Model Performance
        - **Final Evaluation RMSE**: `{config['final_rmse']:.4f}`
        - **Final Evaluation NASA Score**: `{config['final_nasa_score']:.4f}`
        """)
else:
    st.info("👈 Please select a Demo Engine or upload a raw log file in the sidebar to begin.")
