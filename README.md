# Fairness and Explainability of a Credit Model (Assignment 14)

**Student:** NGOUADJIO Jospin

This project trains a logistic regression model on the **German Credit** dataset (UCI, loaded from OpenML) to predict if a customer is a good or bad credit risk. Then it checks if the model is fair and explains its predictions.

## Files

| File | Description |
|------|-------------|
| `Assignment_14_Fairness_Explainability_NGOUADJIO_Jospin.ipynb` | Colab notebook with all the code and outputs |
| `README.md` | This file |

## Project overview

1. **Dataset preparation:** 1,000 customers and 20 features. The target is the credit risk (good or bad). The sensitive attributes are **sex** (from `personal_status`) and **age group** (25 or less vs over 25). Sex is not used as a feature by the model.
2. **Model:** logistic regression (scikit-learn), 75/25 split, features scaled with `StandardScaler`. Evaluation with accuracy, confusion matrix and classification report.
3. **Fairness:** Fairlearn `MetricFrame` with selection rate, false positive rate and true positive rate by sex and by age group, plus bar plots.
4. **Explainability:** SHAP summary plots (global), SHAP waterfall plots (local) and LIME explanations for individual customers.

## How to run

1. Open the notebook in Google Colab.
2. Click **Runtime > Run all**. The first cell installs `fairlearn` and `lime`, and the dataset is downloaded automatically from OpenML.

To run it on your computer:

```bash
git clone https://github.com/tingouadjiojospin-bit/colab-git-assignment14-nj.git
cd colab-git-assignment14-nj
pip install pandas numpy matplotlib seaborn scikit-learn fairlearn shap lime jupyter
jupyter notebook
```
