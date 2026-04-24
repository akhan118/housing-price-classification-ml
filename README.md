# Housing Price Classification — ML Pipeline

An end-to-end machine learning pipeline that predicts housing price categories (Low, Medium, High) from the Ames Housing dataset. The project walks through the full lifecycle — exploratory data analysis, feature engineering, feature-selection comparison, and four model families: linear regression, logistic regression, a shallow deep-learning classifier, and a deeper neural network with batch normalization and early stopping.

## Highlights

- **Four model families benchmarked side-by-side.** Linear regression for the continuous `SalePrice`, logistic regression and two neural-network architectures for the three-class price-category problem.
- **Feature-selection comparison.** Chi-squared and ANOVA F-test (`SelectKBest`) are compared against tree-based importance (Random Forest) to surface which features actually drive price classification.
- **Reproducible pipelines.** Preprocessing (imputation, one-hot encoding, `StandardScaler`) and training are wrapped in modular `sklearn` pipelines so experiments are deterministic and easy to extend.
- **Production-style evaluation.** Classification reports, confusion matrices, ROC-AUC (multiclass), residual plots, and early-stopping training curves are generated automatically and saved to `results/`.

## Tech stack

Python 3.11, pandas, NumPy, scikit-learn, TensorFlow / Keras, matplotlib, seaborn.

## Project layout

```
src/
  data_analysis.py                 # EDA: missing values, distributions, correlations
  feature_selection_comparison.py  # SelectKBest (chi², f_classif) vs. Random Forest importance
  linear_regression_model.py       # Continuous SalePrice regression
  logistic_regression_model.py     # Multinomial logistic regression on price categories
  regression_pipeline.py           # sklearn pipeline wrapping preprocessing + regression
  classification_pipeline.py       # sklearn pipeline wrapping preprocessing + classification
  deep_learning_classifier.py      # Keras Sequential model (Dense + Dropout)
  deep_neural_network.py           # Deeper Keras model with BatchNorm + ReduceLROnPlateau
  visualizations.py                # Shared plotting utilities
results/                           # Generated plots (residuals, ROC, training curves, etc.)
```

## Dataset

This project uses the **Ames Housing dataset** from Kaggle's [House Prices — Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition. The data is **not** bundled in this repo out of respect for Kaggle's terms.

To run the code:

1. Sign in to Kaggle and download `train.csv` and `test.csv`.
2. Rename to `Train.csv` and `Test.csv` and place them in a `data/` folder at the repo root.
3. The price category target (`Low`/`Medium`/`High`) is derived from `SalePrice` quantiles inside `data_analysis.py`.

## Running it

```bash
# Create a virtual environment
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (EDA → feature selection → models)
python src/data_analysis.py
python src/feature_selection_comparison.py
python src/regression_pipeline.py
python src/classification_pipeline.py
python src/deep_learning_classifier.py
python src/deep_neural_network.py
```

Each script is self-contained and writes its outputs to `results/`.

## Sample results

A few of the generated artifacts (see `results/` for all of them):

- `linear_regression_predictions.png` — predicted vs. actual `SalePrice`.
- `linear_regression_residuals.png` — residual plot showing heteroscedasticity patterns.
- `linear_regression_residuals_histogram.png` — residual distribution and normality check.
- `visualization_plots/univariate_saleprice_distribution.png` — target distribution before log-transform.
- `visualization_plots/bivariate_grlivarea_saleprice.png` — `GrLivArea` vs. `SalePrice`.
- `visualization_plots/multivariate_saleprice_by_category.png` — price categories across neighborhoods.

## What I'd do next

- Gradient-boosted trees (XGBoost / LightGBM) as a stronger classical baseline.
- Stacked ensemble of the regression and classification models.
- Hyperparameter search (Optuna) for the deep architectures.
- MLflow tracking for the experiment sweep.

## About

This pipeline was originally developed as part of a graduate machine-learning course at Western Governors University in 2025. The implementation, analysis, and all code are my own.

## License

MIT — see [LICENSE](LICENSE).
