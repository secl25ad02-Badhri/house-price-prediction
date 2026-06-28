import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("house_data.csv")

X = df[["Area", "Bedrooms", "Bathrooms"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

area = float(input("Enter Area: "))
bedrooms = int(input("Enter Bedrooms: "))
bathrooms = int(input("Enter Bathrooms: "))

prediction = model.predict(
    [[area, bedrooms, bathrooms]]
)

print(
    f"Predicted Price: ₹{prediction[0]:.2f} Lakhs"
)