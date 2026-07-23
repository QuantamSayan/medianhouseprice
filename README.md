![Python](https://img.shields.io/badge/python-3.x-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/license-MIT-green)

# California Housing Price Prediction

Predicting median house values across California districts using 1990 U.S. Census data, built with a full scikit-learn pipeline (EDA → feature engineering → model selection → evaluation).

##  Overview

This project walks through an end-to-end regression workflow to predict `median_house_value` for California housing districts. It covers exploratory data analysis, custom feature engineering (including a geography-aware similarity transformer), a comparison of multiple regression models, and hyperparameter tuning, evaluated on a held-out test set.

##  Dataset

`housing.csv` contains 20,640 records, each representing a California district (block group) from the 1990 census.

| Column | Description |
|---|---|
| `longitude` / `latitude` | Geographic coordinates of the district |
| `housing_median_age` | Median age of houses in the district |
| `total_rooms` / `total_bedrooms` | Total rooms / bedrooms in the district |
| `population` | Total population in the district |
| `households` | Total households in the district |
| `median_income` | Median household income (tens of thousands of USD) |
| `median_house_value` | **Target** — median house value (USD) |
| `ocean_proximity` | Categorical — district's proximity to the ocean |

> `total_bedrooms` has ~207 missing values, handled via median imputation inside the pipeline.

## ️ Project Structure

```
.
├── README.md
├── workspace.ipynb           # Main analysis & modeling notebook
├── input_files   
|   └── housing.csv           # Raw dataset
└── output_files          
    ├── modles                # Trained Models are stored here 
    ├── Model Evaluation.txt  # Model comparison, CV scores & tuned hyperparameters
    └── output_csv.csv        # Predictions on test set
```

##  Methodology

**1. Exploratory Data Analysis**
- Distribution analysis via histograms; identified right-skew and capped values in `median_income`, `housing_median_age`, and `median_house_value`
- Correlation analysis against the target — `median_income` is the strongest predictor
- Pairplot to check multicollinearity among `total_rooms`, `total_bedrooms`, `population`, `households`
- Geographic scatter plot to visualize price and density clustering

**2. Train/Test Split**
- Stratified 80/20 split to preserve the distribution of key subgroups between train and test sets

**3. Feature Engineering**
- Ratio features: `rooms_per_household`, `bedrooms_per_household`, `population_per_household`
- Custom `ClusterSimilarity` transformer — computes RBF-kernel similarity between each district and K-Means cluster centers on `latitude`/`longitude` to capture geographic effects
- Square-root transform applied to right-skewed numeric features
- One-hot encoding for `ocean_proximity`
- All steps combined into a single `ColumnTransformer` + `Pipeline`

**4. Model Selection**

Compared using cross-validated RMSE:
- Linear Regression *(baseline)*
- Decision Tree Regressor
- Random Forest Regressor ✅ *(selected)*

**5. Hyperparameter Tuning**
- `RandomizedSearchCV` over Random Forest hyperparameters and the number of geographic clusters

 **6. Evaluation**
- Models compared via 10-fold cross-validated RMSE; Random Forest selected and tuned
- Final model evaluated once on the held-out test set
##  Results
 
### Model Comparison (10-fold Cross-Validated RMSE, training set)
 
| Model | CV RMSE (mean) | CV RMSE (std) | Training RMSE | MAE / Median |
|---|---|---|---|---|
| Linear Regression | 70,194 | 2,744 | 69,721 | 28.82% |
| Decision Tree | 66,945 | 1,987 | 0 *(overfit)* | 0% *(overfit)* |
| **Random Forest (tuned)** ✅ | **47,279** | **1,658** | 17,598 | 6.27% |
 
### Selected Model: Random Forest
 
Best hyperparameters found via `RandomizedSearchCV`:
 
| Hyperparameter | Value |
|---|---|
| `n_clusters` (geographic similarity) | 13 |
| `max_features` | 5 |
 
 
### Final Test-Set Performance
 
Evaluated once, after model selection and tuning were complete, on the held-out test set:
 
| Metric | Value |
|---|---|
| RMSE | 42,463 |
| MAE | 26,564 |
| MAE / Median house value | 14.70% |
| R² | 0.867 |
##  Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

##  Installation

```bash
git clone https://github.com/QuantamSayan/medianhouseprice.git
cd medianhouseprice
pip install --requirement requirements.txt
```

Minimum dependencies:
```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
```

##  Usage

```bash
jupyter notebook workspace.ipynb
```

Run all cells in order. The notebook loads `housing.csv`, runs the full preprocessing and modeling pipeline, and prints evaluation metrics at the end.

##  Future Improvements

- Handle capped/censored values in `median_house_value` and `housing_median_age`
- Expand the hyperparameter search space
- Try gradient boosting models (XGBoost / LightGBM)
- Add feature-importance analysis (e.g. SHAP)
- Package preprocessing and modeling into a reusable script/module

## Acknowledgments

- Dataset originally derived from the 1990 U.S. Census, popularized by Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*.