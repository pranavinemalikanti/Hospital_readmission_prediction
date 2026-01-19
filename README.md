# Hospital Readmission Prediction

## Project Overview
This project predicts hospital patient readmissions using Electronic Health Records (EHR) data. The goal is to build an end-to-end machine learning workflow that not only predicts readmissions accurately but also provides **explainable insights** for key risk factors, helping healthcare teams make informed decisions.

## Dataset
- Source: [Diabetes 130-US hospitals for years 1999–2008 (Kaggle)](https://www.kaggle.com/datasets/brandao/diabetes)
- Features include patient demographics, admission details, diagnoses, lab results, and previous visit information.
- Target variable: `readmitted` (1: readmitted within 30 days, 0: otherwise)

## Workflow
1. **Data Cleaning & Preprocessing**
   - Removed irrelevant columns (`encounter_id`, `patient_nbr`)
   - Handled missing values
   - Created new feature: `num_conditions` (count of diagnoses)
   - One-hot encoding for categorical variables and standardization for numerical variables

2. **Exploratory Data Analysis (EDA)**
   - Visualized distributions and correlations of key features
   - Checked class balance for readmission

3. **Model Development**
   - Trained **Random Forest** and **Logistic Regression** models
   - Evaluated performance using **accuracy, precision, recall, and F1-score**

4. **Model Explainability**
   - Applied **SHAP** to interpret model predictions
   - Identified top features influencing readmission (e.g., prior visits, age, number of chronic conditions)

5. **Optional NLP Analysis**
   - Applied **TF-IDF vectorization** to diagnosis text (`diag_1`) to extract important medical terms
   - Enhanced feature representation for predictive modeling

## Key Results
- Random Forest achieved strong predictive performance on test data.
- SHAP analysis highlighted critical factors for readmission risk, providing actionable insights for healthcare teams.

## Skills Demonstrated
- Python, Pandas, NumPy
- Machine Learning: Random Forest, Logistic Regression, feature engineering
- Explainable AI: SHAP
- Optional NLP: TF-IDF
- Data Visualization: Matplotlib, Seaborn

## Usage
1. Clone the repository
2. Open `Hospital_Readmission_Prediction.ipynb` in Jupyter or Colab
3. Run all cells sequentially
4. Visualize SHAP summary plots and model performance metrics

---

**Outcome:** This project demonstrates an end-to-end predictive modeling workflow in the healthcare domain with a focus on explainable AI and feature insights. It aligns directly with junior-level Data Scientist requirements in AI/ML roles.
