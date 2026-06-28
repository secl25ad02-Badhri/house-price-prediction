import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("house_data.csv")

X = df[["Area"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

area = float(input("Enter House Area: "))

prediction = model.predict(
    pd.DataFrame([[area]], columns=["Area"])
)

print(f"Predicted Price: ₹{prediction[0]:.2f} Lakhs")