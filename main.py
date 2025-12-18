import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Read the csv
tables = pd.read_csv("data/energy_consumption_pattern.csv")
# Convert DateTime column to datetime type
tables["DateTime"] = pd.to_datetime(tables["DateTime"])
# Set the DateTime as index
tables = tables.set_index("DateTime")
tables = tables.sort_index()

# Time-based features
tables["hour"] = tables.index.hour
tables["dayofweek"] = tables.index.dayofweek
tables["month"] = tables.index.month
# Consumption feature
tables["lag_1"] = tables["Consumption"].shift(1)
tables["lag_24"] = tables["Consumption"].shift(24)

tables["roll_mean_3"] = tables["Consumption"].rolling(3).mean()
tables["roll_mean_6"] = tables["Consumption"].rolling(6).mean()

# Less data
print("Rows before lag:", len(tables))
print("NaNs in lag_1:", tables["lag_1"].isna().sum())
print("NaNs in lag_24:", tables["lag_24"].isna().sum())

tables = tables.dropna()

if len(tables) < 3:
    raise ValueError("Not enough rows after dropna. Add more data.")

print("Rows after dropna:", len(tables))

x = tables[["hour", "dayofweek", "month", "lag_1", "lag_24", "roll_mean_3", "roll_mean_6"]]
y = tables["Consumption"]

split_index = int(len(tables) * 0.5)

x_train = x.iloc[:split_index]
x_test = x.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

result = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred}, index=y_test.index)
print(result)

import matplotlib.pyplot as plt
plt.figure()
plt.plot(y_test.index, y_test.values, label = "Actual")
plt.plot(y_test.index, y_pred, label = "Predicted")
plt.xlabel("Time")
plt.ylabel("Consumption")
plt.title("Actual vs Predicted (Linear Regression)")
plt.legend()
plt.show()

mae = mean_absolute_error(y_test, y_pred)
baseline_pred = x_test["lag_1"].values
baseline_mae = mean_absolute_error(y_test, baseline_pred)
print("Baseline MAE (lag_1):", baseline_mae)
print("Model MAE:", mae)

# Show final structure of the data
tables.info()
print(tables.head())
