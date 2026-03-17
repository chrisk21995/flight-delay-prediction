import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# Loading Dataset
df = pd.read_csv("Airline_Delay_Cause.csv")

# Inspect dataset structure and summary statistics
print(df.head())
print(df.shape)
df.info()
print(df.describe())

# Check for missing values
print("\nMissing values per column: ")
print(df.isnull().sum())

# Drop rows with missing values
df = df.dropna()
print("\nDataset shape after cleaning: ")
print(df.shape)

# Exploratory Data Analysis (EDA)

# Delays by month
monthly_delays = df.groupby("month")["arr_del15"].sum()

plt.figure(figsize=(8, 5))
monthly_delays.plot(kind="bar")
plt.title("Total Flight Delays per Month")
plt.xlabel("Month")
plt.ylabel("Numer of Delayed Flights")
plt.ticklabel_format(style='plain', axis='y')
plt.tight_layout()
plt.savefig("visuals/monthly_delays.png")
plt.show()

#Total delay minutes by cause
delay_causes = [
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "security_delay",
    "late_aircraft_delay"
]

plt.figure(figsize=(8, 5))
df[delay_causes].sum().sort_values().plot(kind="barh")
plt.title("Total Delay Minutes by Cause")
plt.xlabel("Total Delay Minutes")
plt.ticklabel_format(style="plain", axis="x")
plt.tight_layout()
plt.savefig("visuals/delay_causes.png")
plt.show()

# Feature Engineering
features = [
    "arr_flights",
    "year",
    "month"
]

x = df[features]
y = df["arr_del15"]

# Train/Test Split 80-20%
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
print("\nTraining data shape: ", x_train.shape)
print("Test data shape: ", x_test.shape)

# Create Model1: Random Forest Regressor
RF_Regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
RF_Regressor.fit(x_train, y_train)

# Predictions
RF_Regressor_predictions = RF_Regressor.predict(x_test)

# Model Evaluation
RF_Regressor_mae = mean_absolute_error(y_test, RF_Regressor_predictions)
RF_Regressor_r2 = r2_score(y_test, RF_Regressor_predictions)

print("\nRandom Forest Regressor Performance")
print("Mean Absolute Error: ", RF_Regressor_mae)
print("R2 Score: ", RF_Regressor_r2)

# Feature Importance Random Forest Regressor
RF_Regressor_importance = RF_Regressor.feature_importances_
RF_Regressor_feature_importance = pd.Series(RF_Regressor_importance, index=features)

RF_Regressor_feature_importance.sort_values().plot(kind="barh")
plt.title("Feature Importance in Flight Delay Prediction")
plt.xlabel("Importance Score")
plt.show()

# Create Model2: Linear Regression
LR_Regression = LinearRegression()

# Train model
LR_Regression.fit(x_train, y_train)

# Predictions
LR_Regression_predictions = LR_Regression.predict(x_test)

# Model Evaluation
LR_Regression_mae = mean_absolute_error(y_test, LR_Regression_predictions)
LR_Regression_r2 = r2_score(y_test, LR_Regression_predictions)

print("\nLinear Regression Performance")
print("Mean Absolute Error: ", LR_Regression_mae)
print("R2 Score: ", LR_Regression_r2)

# Create Model3: XGBoost Regressor
XGB_Regressor = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

# Train Model
XGB_Regressor.fit(x_train, y_train)

# Predictions
XGB_Regressor_predictions = XGB_Regressor.predict(x_test)

# Model Evaluation
XGB_Regressor_mae = mean_absolute_error(y_test, XGB_Regressor_predictions)
XGB_Regressor_r2 = r2_score(y_test, XGB_Regressor_predictions)

print("\nXGBoost Regressor Performance")
print("Mean Absolute Error: ", XGB_Regressor_mae)
print("R2 Score: ", XGB_Regressor_r2)

# Feature Importance XGBoost Regressor
XGB_Regressor_importance = XGB_Regressor.feature_importances_
XGB_Regressor_feature_importance = pd.Series(XGB_Regressor_importance, index=features)

XGB_Regressor_feature_importance.sort_values().plot(kind="barh")
plt.title("XGBoost Feature Importance")
plt.xlabel("Importance Score")
plt.show()

# Comparison of feature importance Random Forest vs XGBoost
comparison_df = pd.DataFrame({
    "Random Forest Regressor": RF_Regressor.feature_importances_,
    "XGBoost Regressor": XGB_Regressor.feature_importances_
}, index=features)

comparison_df.plot(kind="barh")
plt.title("Feature Importance comparison Random Forest vs XGBoost")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("visuals/feature_importance_comparison.png")
plt.show()

# Create final comparison DataFrame of the key metrics across all three models
results_df = pd.DataFrame({
    "Model": ["Random Forest Regressor", "Linear Regression", "XGBoost"],
    "MAE": [RF_Regressor_mae, LR_Regression_mae, XGB_Regressor_mae],
    "R2 Score": [RF_Regressor_r2, LR_Regression_r2, XGB_Regressor_r2]
})

# Round values
results_df["MAE"] = results_df["MAE"].round(2)
results_df["R2 Score"] = results_df["R2 Score"].round(4)

# Creating the table plot
fig, ax = plt.subplots(figsize=(8, 2))
ax.axis("tight")
ax.axis("off")

table = ax.table(
    cellText=results_df.values,
    colLabels=results_df.columns,
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.auto_set_column_width(col=list(range(len(results_df.columns))))

plt.title("Model Performance Comparison")
plt.savefig("visuals/model_comparison.png", bbox_inches="tight")
plt.show()
