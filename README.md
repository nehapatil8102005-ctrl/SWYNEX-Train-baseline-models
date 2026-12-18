# SWYNEX Task 3: Train and evaluate baseline models

Simulated customer churn project. All data is **synthetic** (fictional practice case).

## Files
- `data/practice-data.csv` - original input (160 rows, 6 fields, unchanged)
- `data/data-dictionary.csv` - field descriptions
- `model.ipynb` - model notebook (split, preprocessing, training, metrics, validation)
- `output/model_metrics.csv` - test metrics for both models
- `output/model_comparison.png` - metric comparison plot
- `output/validation_results.csv` - 4 validation cases (expected, observed, evidence)

## Tools
Python 3.14, pandas, scikit-learn, matplotlib, Jupyter (VS Code)

## How to reproduce
1. `pip install -r requirements.txt`
2. Keep `practice-data.csv` in `data/`
3. Open `model.ipynb` and run all cells (outputs are written to `output/`)

## Workflow (original to output)
1. Read `practice-data.csv` and validate columns, missing values and value ranges (nothing is filled silently).
2. **Split first:** `GroupShuffleSplit` by `customer_id` (test size 25%, `random_state=42`): 120 train rows (6 customers), 40 test rows (2 customers).
3. **Then preprocess on train only:** `StandardScaler` for numeric features and `OneHotEncoder` for `contract`, inside a scikit-learn pipeline.
4. Train a majority-class baseline (`DummyClassifier`) and a logistic regression.
5. Evaluate both on the test set and save metrics, plot and validation results.

## Results (test set, 40 records)
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.775 | 0.0 | 0.0 | 0.0 | 0.500 |
| Logistic regression | 0.775 | 0.0 | 0.0 | 0.0 | 0.401 |

Logistic regression does not beat the majority baseline on this data. Both predict "stayed" for every record, so accuracy hides that no churner is found.

## Assumptions
- Target is `churn` (1 = churned). `customer_id` is only used for grouping, not as a feature.
- Features: `tenure_months`, `monthly_charge`, `tickets`, `contract`.
- Split by customer because the data has 8 customers with 20 records each (same split plan as Task 1).

## Validation
See `output/validation_results.csv`: T01 normal input and clean split, T02 empty input, T03 unknown contract value, T04 scaler fitted on train only (no leakage). All passed in the observed run.

## Limitations
- Only 8 customers, so the test set is 2 customers and the metrics are very noisy.
- About 20% churn (class imbalance); no threshold tuning, class weights or cross-validation yet.
- Synthetic data only; results do not represent real customers.
