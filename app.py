import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Store prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Title
st.title("🏠 House Price Prediction System")

# Load dataset
df = pd.read_csv("house_data.csv")

# Display dataset
st.subheader("Dataset")
st.dataframe(df)

# Prepare data
X = df[["Area", "Bedrooms", "Bathrooms"]]
y = df["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# User inputs
st.subheader("Enter House Details")

area = st.number_input(
    "Area (sq.ft)",
    min_value=100,
    step=100
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    step=1
)

bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    step=1
)

# Prediction button
if st.button("Predict Price"):

    prediction = model.predict(
        [[area, bedrooms, bathrooms]]
    )

    predicted_price = prediction[0]

    st.success(
        f"Predicted House Price: ₹{predicted_price:.2f} Lakhs"
    )

    # Save prediction history
    st.session_state.history.append(
        [
            area,
            bedrooms,
            bathrooms,
            round(predicted_price, 2)
        ]
    )

# Display prediction history
if st.session_state.history:

    st.subheader("Prediction History")

    history_df = pd.DataFrame(
        st.session_state.history,
        columns=[
            "Area (sq.ft)",
            "Bedrooms",
            "Bathrooms",
            "Predicted Price (Lakhs)"
        ]
    )

    st.dataframe(history_df)