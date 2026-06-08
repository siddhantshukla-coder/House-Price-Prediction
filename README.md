# House Price Prediction using Machine Learning

## Overview

This project explores a real estate dataset and builds machine learning models to predict house prices based on property characteristics such as living area, number of bedrooms, bathrooms, lot size, condition, waterfront access, and location.

The primary goal of the project was to understand the complete machine learning workflow, including data cleaning, exploratory data analysis (EDA), feature engineering, model training, and evaluation.

---

## Dataset Features

The dataset contains information about residential properties, including:

* Bedrooms
* Bathrooms
* Square footage of living area
* Lot size
* Number of floors
* Waterfront access
* View rating
* Property condition
* Square footage above ground
* Basement square footage
* Year built
* Year renovated
* City
* Sale price (target variable)

---

## Exploratory Data Analysis

Several visualizations and statistical analyses were performed to understand the data:

* Distribution of house prices
* Correlation analysis
* Scatter plots between price and important features
* Relationship between living area and price
* Feature importance investigation through correlation scores

### Key Findings

* `sqft_living` showed the strongest positive correlation with price.
* Location information (city) contributed significantly to house value.
* The dataset contained invalid records and extreme outliers that negatively impacted model performance.

---

## Data Cleaning

During EDA, two major data quality issues were identified:

### 1. Invalid Price Records

The dataset contained **49 properties with a sale price of 0**, which are not realistic market transactions.

These records were removed before model training.

### 2. Extreme Outliers

A small number of extremely expensive properties significantly distorted the data distribution and affected regression performance.

To reduce their impact, the top 1% of house prices were removed using the 99th percentile threshold.

---

## Feature Engineering

### City Encoding

Since machine learning models cannot directly process text values, the `city` column was converted into numerical features using one-hot encoding.

```python
pd.get_dummies(df, columns=["city"], drop_first=True)
```

This allowed the models to utilize location information effectively.

---

## Models Used

### Linear Regression

A baseline regression model used to establish initial performance.

### Lasso Regression

A regularized linear regression model used to reduce overfitting and analyze feature selection behavior.

---

## Model Evaluation

Evaluation metrics used:

* R² Score
* Mean Squared Error (MSE)

### Results

After cleaning the dataset and removing invalid records:

| Model             | Test R² Score |
| ----------------- | ------------- |
| Linear Regression | ~0.53         |
| Lasso Regression  | ~0.53         |

The most significant improvement came from data cleaning rather than changing algorithms.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-Learn
* Jupyter Notebook

---

## Lessons Learned

This project highlighted an important machine learning principle:

> Data quality often has a greater impact on model performance than model selection.

Removing invalid records and outliers improved model performance dramatically, demonstrating the importance of thorough exploratory data analysis and preprocessing.

---

## Future Improvements

* Implement Ridge Regression
* Experiment with Random Forest Regressor
* Apply Gradient Boosting models
* Perform hyperparameter tuning
* Explore additional location-based features

---

## Author

Siddhant Shukla

Machine Learning Beginner Project
