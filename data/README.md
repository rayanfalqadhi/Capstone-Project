# Home Credit Default Risk Data

This directory is the local input location for the capstone notebook. Download the original CSV files from the [Home Credit Default Risk competition](https://www.kaggle.com/competitions/home-credit-default-risk/data) and extract them here.

## Required files

| File | Records |
| --- | ---: |
| `application_train.csv` | 307,511 |
| `application_test.csv` | 48,744 |
| `bureau.csv` | 1,716,428 |
| `bureau_balance.csv` | 27,299,925 |
| `previous_application.csv` | 1,670,214 |
| `installments_payments.csv` | 13,605,401 |
| `POS_CASH_balance.csv` | 10,001,358 |
| `credit_card_balance.csv` | 3,840,312 |

The raw files are omitted from Git version control due to their size. The CSVs should be placed directly in this folder, not in an additional nested directory. Open the [notebook](../notebooks/credit_risk_full_notebook_refined.ipynb) from the `notebooks/` directory before running it.
