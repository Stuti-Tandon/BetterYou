# BetterYou

**A Machine Learning-Based Personal Productivity Prediction and Insights System**  
*One day. One habit. One step at a time.*

## Overview
BetterYou is a supervised machine-learning prototype that estimates a daily productivity rating (`1–10`) from six everyday lifestyle and behavioural inputs, paired with a pastel Streamlit web application that displays transparent, rule-based daily habit plans.

### Final 6-Feature Deployment Model
- **Algorithm:** `RandomForestRegressor(n_estimators=200, max_features=0.5, min_samples_leaf=20, random_state=42)` inside a `scikit-learn` `Pipeline` with median imputation
- **Input features (6):** `sleep_hours`, `mood_score`, `steps`, `exercise_minutes`, `caffeine_mg`, `screen_time_hours`
- **Validation strategy:** 80:20 user-independent holdout (400 training / 100 test users) + 5-fold `GroupKFold` on training users

### Model comparison (chosen on CV MAE)
| Model | CV MAE | Test MAE | Test MSE | Test R² |
|---|---|---|---|---|
| **Random Forest** | **0.798** | 0.758 | 0.909 | 0.640 |
| Polynomial (deg 2) + Ridge | 0.800 | 0.759 | 0.914 | 0.638 |
| Neural Network (Keras) | 0.802 | 0.756 | 0.903 | 0.643 |
| k-Nearest Neighbours | 0.810 | 0.769 | 0.928 | 0.633 |
| Decision Tree | 0.825 | 0.785 | 0.981 | 0.612 |
| Linear Regression | 0.849 | 0.819 | 1.060 | 0.580 |
| Mean baseline | – | 1.225 | 2.586 | -0.024 |

> **Note:** Feature importances describe predictive contribution in this dataset, not causal effects. Daily plan suggestions are transparent rule-based prompts, not ML-trained recommendations.

## Project Structure
```text
BetterYou/
├── data/
│   ├── raw/
│   │   └── everyday_life_dataset.csv
│   └── README.md
├── models/
│   ├── betteryou_model.joblib
│   └── training_metrics.json
├── notebook/
│   └── BetterYou.ipynb
├── presentation/
├── app.py
├── rules.py
├── train_model.py
├── requirements-notebook.txt
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start
Use Python 3.11 or 3.12. To run the notebook, install `requirements-notebook.txt` instead.

From inside the `BetterYou/` directory:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain and export the 6-feature model
python train_model.py

# 3. Launch the Streamlit app
streamlit run app.py
```
