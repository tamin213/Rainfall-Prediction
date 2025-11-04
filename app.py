import streamlit as st
import pandas as pd
import joblib

st.title("Rainfall Prediction")

st.write("""
This app collects weather details to predict whether it will **rain** or not.  
Please enter the details below.
""")

st.header("Atmospheric Conditions")
col1, col2 = st.columns(2)
with col1:
    pressure = st.number_input("Pressure (hPa)", min_value=800.0, max_value=1100.0, value=1013.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=65.0)
with col2:
    cloud = st.number_input("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=40.0)
    sunshine = st.number_input("Sunshine (hours)", min_value=0.0, max_value=24.0, value=8.0)

st.header("Wind Conditions")
col3, col4 = st.columns(2)
with col3:
    winddirection = st.number_input("Wind Direction (°)", min_value=0.0, max_value=360.0, value=180.0)
with col4:
    windspeed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=200.0, value=15.0)

st.markdown("---")

if st.button("Predict Rainfall"):
    # Load model and columns
    model = joblib.load("model.joblib")
    columns = joblib.load("columns.joblib")

    input_df = pd.DataFrame({
        "pressure": [pressure],
        "humidity": [humidity],
        "cloud": [cloud],
        "sunshine": [sunshine],
        "winddirection": [winddirection],
        "windspeed": [windspeed]
    })

    input_df = input_df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error(f"It is likely to **RAIN** (Probability: {probability:.2f})")
    else:
        st.success(f"No rain expected (Probability: {probability:.2f})")

    st.markdown("---")
    st.caption("Model used: RandomForestClassifier | Developed by Tamin")