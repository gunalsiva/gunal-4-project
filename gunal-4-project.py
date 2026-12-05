
import streamlit as st
import pandas as pd
import joblib

# Load Model
saved = joblib.load("house_price_model.pkl")

model = saved["model"]
features = saved["features"]
numeric = saved["numeric"]
categorical = saved["categorical"]
categories = saved["categories"]

# Page Configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Prediction System")
st.write("Enter House Details to Predict the Price")

# Input Form
user_data = {}

for feature in features:

    if feature in numeric:
        user_data[feature] = st.number_input(
            f"Enter {feature}",
            min_value=0.0,
            value=1000.0
        )

    elif feature in categorical:
        options = categories[feature]

        if options:
            user_data[feature] = st.selectbox(
                f"Select {feature}",
                options
            )
        else:
            user_data[feature] = ""

# Prediction Button
if st.button("Predict House Price"):

    input_data = pd.DataFrame(
        [user_data],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted House Price: Rs. {prediction:,.2f}"
    )

st.write("Developed using Python, Pandas and Scikit-learn")
