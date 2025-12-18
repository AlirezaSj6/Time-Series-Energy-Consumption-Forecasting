# Time-Series Forecasting of Energy Consumption

## Overview
This project implements a complete time-series forecasting pipeline to predict hourly energy consumption using Python.  
The goal is to demonstrate data preprocessing, feature engineering, and machine learning techniques commonly used in energy analytics and AI applications.

The model learns consumption patterns from historical data and predicts future values based on temporal and lag-based features.

---

## Dataset
The dataset consists of hourly energy consumption measurements with a timestamp and a consumption value.

**Columns:**
- `DateTime`: Timestamp of the measurement
- `Consumption`: Energy consumption value (kWh)

---

## Feature Engineering
Several features were extracted to improve model performance:

### Time-based Features
- `hour`: Hour of the day
- `dayofweek`: Day of the week (0 = Monday, 6 = Sunday)
- `month`: Month of the year

### Lag Features
- `lag_1`: Energy consumption 1 hour before
- `lag_24`: Energy consumption 24 hours before

### Rolling Features
- `roll_mean_3`: Rolling mean over the last 3 hours
- `roll_mean_6`: Rolling mean over the last 6 hours

These features allow the model to capture daily patterns and short-term trends in consumption.

---

## Model
A **Linear Regression** model from scikit-learn is used to predict energy consumption.

### Baseline
A naive baseline model using `lag_1` (previous hour consumption) is implemented for comparison.

### Evaluation Metric
- **MAE (Mean Absolute Error)** is used to evaluate model performance.

The trained model achieves lower MAE compared to the baseline, demonstrating the effectiveness of feature engineering and machine learning.

---

## Visualization
The project includes a visualization comparing:
- Actual energy consumption values
- Predicted values from the machine learning model

This helps visually assess the model’s performance over time.

---

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## How to Run
1. Clone the repository
2. Install required dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib
