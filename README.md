# Flight Delay Prediction using Machine Learning

## Project Overview
This project analyzes an airline delay dataset based on historical data, to predict the number of delays using machine learning models.
A flight is considered delayed if the actual delay is by more than 15 minutes.
The goal of this project is to get a better understanding of the factors that influence the delay of flights
and compare different machine learning algorithms for predicting performance.

## Dataset
We've used the **Airline Delay Cause** dataset that was provided by Kaggle ("https://www.kaggle.com/datasets/sriharshaeedala/airline-delay").
The dataset contains aggregated flight delay information, that includes:
- year
- month
- airport
- carrier
- number of arriving flights
- number of delayed flights above 15 minutes
- total delay minutes by cause

## Target Variable
**arr_del15**: number of flights delayed more than 15 minutes

## Business Problem
When flight delays occur the airline operations are impacted, along with the scheduling efficiency, the customer satisfaction
and the logistics planning.
The purpose of this project is to estimate the volume of the delays using the historical operations data as a basis.

## Methodology

### 1. Data Loading Inspection
The dataset was loaded and explored using:
- "head()"
- "shape"
- "info()"
- "describe()"

### 2. Data Cleaning
Missing values were first identified and then removed using "dropna()".

### 3. Exploratory Data Analysis
Three main visualizations were created:
- total flight delays per month
- total delay minutes by cause
- feature importance comparison between Random Forest Regressor and XGBoost Regressor

### 4. Feature Engineering
To avoid target data leakage, only the following features were utilized in the training process:
- "arr_flights"
- "month"
- "year"

### 5. Model Training
Three regression models were trained and evaluated:
- Random Forest Regressor
- Linear Regression
- XGBoost Regressor

### 6. Evaluation Metrics
The models were evaluated using:
- **MAE (Mean Absolute Error)**
- **R<sup>2</sup> Score**

## Results
![Model Comparison](visuals/model_comparison.png)

## Key Insights
- **Flight volume ("arr_flights") was the most important predictor of delays**.
- Tree-based models outperformed Linear Regression, suggesting non-linear relationships in the data.
- Random Forest achieved the best overall performance based on R² score.
- XGBoost achieved slightly lower prediction error, but Random Forest provided stronger overall explanatory power.
- Seasonal effects ("month") had a small but measurable impact on delays.
- Long-term trend ("year") had minimal predictive importance.

## Visualizations

### Total Flight Delays per Month
![Monthly Delays](visuals/monthly_delays.png)

### Total Delay Minutes by Cause
![Delay Causes](visuals/delay_causes.png)

### Feature Importance Comparison
![Feature Importance Comparison](visuals/feature_importance_comparison.png)

## Conclusion
The current project showcases an end-to-end Machine Learning workflow for predicting the volume
of flight delays utilizing historical data.
It includes:
- data cleaning
- exploratory data analysis
- leakage detection
- model comparison
- business insight extraction

The results show that tree-based models are well suited for this problem and that flight volume is the dominant driver of delay counts.

## Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost