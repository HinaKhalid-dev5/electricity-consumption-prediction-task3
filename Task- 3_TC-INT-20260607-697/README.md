# Smart Electricity Consumption Prediction System
## Teyzix Core Internship — Task ML-3

**Intern:** Hina
**Reference ID:** TC-INT-20260607-697
**Submission Date:** July 9, 2026

---

## Project Overview

This project builds a complete household electricity consumption prediction
system for a Pakistani household context, from scratch.  this
involved designing and generating a realistic synthetic dataset, building
and comparing ML models, and creating an interactive web dashboard, this
time for a regression problem instead of classification.

---

## Dataset

- Records: 850 households (after cleaning)
- Features: 14 columns
- Target: Daily_Consumption_kWh (continuous, in kWh)
- Currency: Pakistani Rupees (PKR)
- Tariff assumed: PKR 55/kWh

The dataset was generated using a physical formula where daily consumption
is built from appliance usage hours multiplied by realistic appliance
wattage (AC, Fan, Refrigerator, Washing Machine, Water Motor, Lighting),
plus a small base load and noise. AC and Fan hours are tied to outdoor
temperature, and outdoor temperature is tied to season. Missing values,
duplicate rows, and outlier rows were intentionally added, then cleaned in
Phase 2.

---

## Project Structure

```
electricity-prediction-system/
├── electricity_prediction.ipynb   # Main notebook - all analysis and modeling
├── app.py                         # Streamlit dashboard
├── electricity_data.csv           # Generated dataset
├── model.pkl                      # Trained model
├── scaler.pkl                     # Fitted scaler
├── feature_names.pkl              # Feature names
├── Graphs/                        # All saved charts
├── report.csv                     # Model performance summary
├── report.xlsx                    # Full multi-sheet report
└── README.md                      # This file
```

---

## How to Run

1. Install Requirements
```
pip install pandas numpy scikit-learn xgboost streamlit joblib matplotlib seaborn openpyxl
```

2. Run the Notebook
Open electricity_prediction.ipynb in Jupyter Notebook and run all cells.

3. Launch the Dashboard
```
streamlit run app.py
```

---

## ML Pipeline

Phase 1 - Dataset Generation: Physically-grounded synthetic data generation, with missing values/duplicates/outliers injected on purpose
Phase 2 - Data Cleaning: Median imputation, duplicate removal, IQR outlier capping
Phase 3 - EDA: Distribution analysis, correlation heatmap, categorical and scatter comparisons against consumption
Phase 4 - Data Preparation: Encoding, scaling (fit on train only), train-test split
Phase 5 - Feature Engineering: Created Total_Appliance_Hours and Family_Size_Per_Room, dropped weak weekday columns
Phase 6 - Model Building: Linear Regression, Decision Tree, Random Forest, XGBoost
Phase 7 - Model Evaluation: MAE, RMSE, R2, actual vs predicted, residuals, feature importance
Phase 8 - Saving the Final Model: Rebuilt the pipeline cleanly end to end and saved model/scaler/features
Phase 9 - Prediction and Recommendation Demo: Tested the saved model and a rule-based recommendation engine on a sample household
Phase 10 - Report Generation: Exported report.csv and report.xlsx

---

## Model Performance

Linear Regression:
- MAE: 0.70
- RMSE: 0.96
- R2: 0.952

Decision Tree:
- MAE: 1.15
- RMSE: 1.41
- R2: 0.897

Random Forest:
- MAE: 0.81
- RMSE: 1.02
- R2: 0.945

XGBoost:
- see report.csv for full numbers

Linear Regression was selected as the final model. It had the lowest RMSE
and highest R2 of all four models, with no gap between training and test
performance, unlike the tree-based models which showed clear overfitting.
This makes sense given how the dataset was built — the target is a genuine
linear combination of the appliance-hour features, so a linear model is
the correctly-specified model here, not just the simplest one.

---

## Challenges Faced

- Getting the target formula realistic enough that the model actually had
  to figure out which model wins, instead of it being obvious from the
  generation logic. Early versions had almost no noise, which made Linear
  Regression's win meaningless. Adding proportional noise plus injected
  missing values/duplicates/outliers fixed this.
- Keeping the notebook's preprocessing steps and app.py's preprocessing
  steps identical, so a prediction made in the app matches what the
  model actually saw during training.

## Future Improvements

- Add a real weather API instead of a manual temperature slider
- Move from single-day snapshots to 7-day time-series forecasting
- Add SHAP explainability to the app so a user can see why their specific
  prediction came out the way it did
- Deploy the dashboard on Streamlit Cloud for public access

---

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn,
Streamlit, joblib, openpyxl, Jupyter.
