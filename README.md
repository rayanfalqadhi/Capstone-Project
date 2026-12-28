# Intelligent Credit Risk Assessment

**Predicting Loan Repayment Difficulties Using Machine Learning**

*Rayan Fahad Al Qadhi | General Assembly Data Science Capstone*

## Project Overview

Credit providers must assess the risk of lending to applicants, particularly those with limited credit histories. This project develops a machine learning approach that combines loan application information with historical credit and repayment behavior to identify applicants who may experience repayment difficulties.

The project includes an end-to-end data science analysis, an interactive presentation of the findings, and **BASIRA**, a browser-based credit risk assessment demonstration designed around the workflow of a credit risk analyst.

## Problem Statement

In the Home Credit dataset, only 8.1% of applicants experience recorded repayment difficulties. This class imbalance makes conventional accuracy misleading: a model that classifies every applicant as low risk would achieve approximately 92% accuracy while identifying none of the applicants who actually struggle to repay.

**How can a credit provider identify more potentially risky loan applicants before approval, while controlling false alarms and maintaining a manageable review workload?**

The objective is to build and compare supervised machine learning models that maximize the identification of applicants with repayment difficulties, subject to a minimum validation precision of 15.5%, and recommend an approach that supports informed human review.

- **Target:** `TARGET = 1` indicates repayment difficulty; `TARGET = 0` indicates no recorded difficulty.
- **Task:** Supervised binary classification.
- **Primary metric:** Recall, with a minimum precision constraint.
- **Target audience:** Credit risk analysts and lending decision-makers.
- **Intended use:** Prioritize applications for further review, not automatically approve or reject loans.

## Data

The project uses the [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data), consisting of eight linked CSV files. The main labeled application dataset contains **307,511 applicants**, while six historical tables capture previous lending, credit balances, and repayment behavior. A separate unlabeled application dataset contains 48,744 applicants.

| Dataset | Purpose |
| --- | --- |
| `application_train.csv` and `application_test.csv` | Loan application and applicant information |
| `bureau.csv` and `bureau_balance.csv` | Credit history with other lenders |
| `previous_application.csv` | Previous applications with Home Credit |
| `installments_payments.csv` | Historical installment and payment behavior |
| `POS_CASH_balance.csv` | Point-of-sale and cash loan history |
| `credit_card_balance.csv` | Credit card utilization and balances |

Historical records were aggregated and merged to create one row per applicant.

## Methodology

1. **Exploratory data analysis:** Investigated class imbalance, missing values, outliers, and relationships between applicant characteristics and repayment difficulties.
2. **Data cleaning and integration:** Corrected placeholder values, handled missing data, and combined historical records using applicant identifiers.
3. **Feature engineering:** Created financial ratios, repayment behavior indicators, external credit score combinations, and historical loan risk features using out-of-fold predictions to reduce data leakage.
4. **Feature selection:** Evaluated variance, correlation, statistical feature selection, and model-based importance. Explored PCA, t-SNE, and UMAP before retaining interpretable features.
5. **Model development:** Compared Logistic Regression, Support Vector Machine (linear and RBF), and LightGBM. Tested class weighting, SMOTE, undersampling, and hyperparameter tuning with GridSearchCV.
6. **Validation and evaluation:** Used a stratified 60/20/20 training, validation, and test split. Selected thresholds using validation data under the same precision constraint, then evaluated them on the untouched labeled test set.
7. **Explainability and assessment:** Used SHAP, confusion matrices, error analysis, and subgroup performance checks to examine model behavior and limitations.

## Model Performance

Results on the held-out labeled test set, using thresholds selected on validation data:

| Model | Recall | Precision |
| --- | ---: | ---: |
| Balanced Logistic Regression baseline | 67.9% | 15.9% |
| Logistic Regression | 79.2% | 15.7% |
| Support Vector Machine | 78.5% | 15.6% |
| **LightGBM (selected model)** | **82.0%** | **15.6%** |

**LightGBM** achieved the highest test recall at comparable precision, identifying 4,073 of 4,965 applicants with repayment difficulties.

### Key Findings

- Historical credit and repayment behavior contributed the largest improvement in model performance, increasing validation recall by approximately 10–12 percentage points across models before final tuning.
- Applicants who frequently paid late had a 13.4% repayment difficulty rate, compared with 6.8% among those who never paid late.
- LightGBM improved test recall by 14.1 percentage points over the balanced baseline, while maintaining comparable precision.
- The selected threshold flagged approximately 42% of the test applicants for review. At 15.6% precision, most flagged applicants did not have recorded repayment difficulties. The threshold therefore represents a trade-off between identifying risk and managing the review workload.

## BASIRA — Credit Risk Assessment Demonstration

BASIRA demonstrates how a trained model can support a credit risk analyst's workflow. The standalone HTML application uses embedded LightGBM trees and 30 example applicant profiles from the Home Credit data.

The analyst can:

- Search for and select a customer.
- Review loan application information and historical credit behavior.
- Run the model to generate a predicted risk score.
- Examine the contributing risk factors.
- View a suggested standard or detailed review based on the model threshold.

The application is an educational prototype, not a production lending system. Its sign-in is demonstration-only, and the displayed risk score should not be treated as a validated or calibrated probability of default for real lending decisions.

## Limitations and Future Work

- Low precision and overlapping applicant profiles create a substantial review burden.
- LightGBM exhibits some overfitting despite stable validation and test recall.
- Differences in model performance across age and gender groups require further fairness testing and mitigation.
- The target reflects repayment outcomes for historical approved loans, which may limit generalization to all new applicants.
- A real-world deployment would require external validation, probability calibration, fairness and governance reviews, monitoring, and threshold selection based on actual credit losses and review costs.

## Repository Structure

```text
Capstone-Project/
├── notebooks/
│   └── credit_risk_full_notebook_refined.ipynb
├── model/
│   └── basira.html
├── presentation/
│   └── credit_risk_website.html
├── data/
│   ├── README.md
│   └── .gitignore
└── README.md
```

| Deliverable | Description |
| --- | --- |
| [Jupyter Notebook](notebooks/credit_risk_full_notebook_refined.ipynb) | Complete technical analysis, model development, and results |
| [Interactive Project Presentation](presentation/credit_risk_website.html) | Visual presentation of the business problem, methodology, and findings |
| [BASIRA Application](model/basira.html) | Interactive credit risk assessment demonstration |

## How to Run

### Notebook

1. Download the eight CSV files from the [Home Credit Default Risk competition](https://www.kaggle.com/competitions/home-credit-default-risk/data). The raw CSV files are not committed because several exceed GitHub’s regular file size limit; see the [data folder](data/README.md) for the full list.
2. Extract and place all eight CSV files in the `data/` directory.
3. Install the required Python libraries:

```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn lightgbm imbalanced-learn umap-learn shap
```

4. Open the notebook from the `notebooks/` directory and run the cells in order.

### BASIRA and presentation

Download the HTML files and open them in a modern web browser. No Python environment or server is required to explore the presentation or BASIRA's included example profiles.

## Technologies

Python · Jupyter Notebook · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · LightGBM · imbalanced-learn · UMAP · SHAP · HTML · CSS · JavaScript

## References

- Home Credit Group: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk).
- Alijs and Evgeny: [Third-place solution write-up](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/alijs-evgeny-3rd-place-solution), inspiration for historical loan risk scoring.
- [Credit-scoring repository](https://github.com/salkooheji/credit-scoring), inspiration for financial ratios and external score combinations.
