import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page configuration
st.set_page_config(page_title="Cricket Score Predictor", layout="centered")
st.title("🏏 Cricket First-Innings Score Predictor")
st.markdown("---")

# Saved files ko load karne ka function
@st.cache_resource
def load_model_artifacts():
    model = joblib.load("cricket_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    dropdown_data = joblib.load("dropdown_data.pkl")
    return model, model_columns, dropdown_data

try:
    model, model_columns, dropdown_data = load_model_artifacts()
except FileNotFoundError:
    st.error("Error: Model files nahi mili! Pehle 'train.py' run karein.")
    st.stop()

# Layout: Do columns teams select karne ke liye
col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("Batting Team Select Karein", sorted(dropdown_data['teams']))
with col2:
    bowling_team = st.selectbox("Bowling Team Select Karein", sorted(dropdown_data['teams']))

# Venue dropdown
venue = st.selectbox("Match Ka Venue Select Karein", sorted(dropdown_data['venues']))

st.markdown("### Live Match Ki Situation Dalein:")

# Input sliders
col3, col4, col5 = st.columns(3)
with col3:
    current_score = st.number_input("Current Score (Runs)", min_value=0, max_value=400, value=50)
with col4:
    wickets_fallen = st.slider("Wickets Lost", min_value=0, max_value=9, value=2)
with col5:
    overs_completed = st.slider("Overs Completed", min_value=5.0, max_value=19.5, value=10.0, step=0.1)

# Last 5 overs data inputs
col6, col7 = st.columns(2)
with col6:
    runs_last_5_overs = st.number_input("Last 5 Overs Me Kitne Runs Bane?", min_value=0, max_value=120, value=35)
with col7:
    wickets_last_5_overs = st.number_input("Last 5 Overs Me Kitni Wickets Giri?", min_value=0, max_value=10, value=1)

st.markdown("---")

# Prediction Button
if st.button("Predict Score", type="primary"):
    if batting_team == bowling_team:
        st.error("Error: Batting aur Bowling teams same nahi ho sakti!")
    else:
        # 1. Khali dataframe banayein jisme saare columns 0 hon
        input_data = pd.DataFrame(0, index=[0], columns=model_columns)
        
        # 2. Numerical features fill karein
        input_data['current_score'] = current_score
        input_data['wickets_fallen'] = wickets_fallen
        input_data['overs_completed'] = overs_completed
        input_data['runs_last_5_overs'] = runs_last_5_overs
        input_data['wickets_last_5_overs'] = wickets_last_5_overs
        
        # 3. Categorical features ko 1 (True) karein (One-Hot Encoding format)
        bat_col = f"batting_team_{batting_team}"
        bowl_col = f"bowling_team_{bowling_team}"
        venue_col = f"venue_{venue}"
        
        if bat_col in input_data.columns: input_data[bat_col] = 1
        if bowl_col in input_data.columns: input_data[bowl_col] = 1
        if venue_col in input_data.columns: input_data[venue_col] = 1
        
        # 4. Model se predict karwayein
        prediction = model.predict(input_data)[0]
        final_predicted_score = int(np.round(prediction))
        
        # Result display karein
        st.success(f"## Predicted Final Score: **{final_predicted_score}** runs")