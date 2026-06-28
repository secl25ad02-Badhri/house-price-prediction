import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("🏠 House Price Prediction")

df = pd.read_csv("house_data.csv")

st.subheader("Dataset")
st.dataframe(df)

X = df[["Area"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

area = st.number_input(
    "Enter House Area (sq.ft)",
    min_value=100
)

if st.button("Predict Price"):

    prediction = model.predict(
        [[area]]
    )

    st.success(
        f"Predicted Price: ₹{prediction[0]:.2f} Lakhs"
    )

fig, ax = plt.subplots()

ax.scatter(
    df["Area"],
    df["Price"]
)

ax.plot(
    df["Area"],
    model.predict(X)
)

ax.set_xlabel("Area")
ax.set_ylabel("Price")

st.subheader("Area vs Price")
st.pyplot(fig)