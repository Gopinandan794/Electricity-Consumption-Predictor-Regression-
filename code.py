import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("electricity_consumption.csv")
df.head()

df.isnull().sum()
df = df.fillna(df.select_dtypes(include=['number']).mean())12

temp = df['Temperature']
Q1 = temp.quantile(0.25)
Q3 = temp.quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print(lower, upper)

df['Temperature'] = np.where(
    (temp < lower) | (temp > upper),
    temp.mean(),
    temp
)

x = df[['Temperature','Humidity','Wind_Speed']]
y = df['Electricity_Consumption']

from sklearn.model_selection import train_test_split
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.3, random_state=42)

from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(xtrain, ytrain)
ypred_lr = lr.predict(xtest)

from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(ytest, ypred_lr)
r2 = r2_score(ytest, ypred_lr)
print("MSE:", mse)
print("R2:", r2)

plt.scatter(ytest, ypred_lr)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linewidth=2)
plt.show()


def predict_consumption():
    print("\n---- ELECTRICITY CONSUMPTION PREDICTOR ----")

    temperature = float(input("Enter Temperature (°C): "))
    humidity = float(input("Enter Humidity (%): "))
    wind = float(input("Enter Wind Speed (km/h): "))

    input_df = pd.DataFrame({
        'Temperature': [temperature],
        'Humidity': [humidity],
        'Wind_Speed': [wind]
    })

    predicted_value = lr.predict(input_df)[0]
    print(f"\nPredicted Electricity Consumption (kWh): {predicted_value:.3f}")


# Call prediction function
predict_consumption()
