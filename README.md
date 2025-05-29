[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/XLs6bznL)
# task1_round2_DD
Team Members: Yashvi Upadhyay, Yasaswi Kapila, Pratyush Kumar
- **Problem statement, Train & Test set** https://app.logicloom.iitmparadox.org/round2/4
```
[1748527400.26] Starting fast training...
[1748527400.26] Starting fast hazard classification...
[1748527400.32] Loaded 5082 samples from preprocessed path
[1748527400.32] Training fast hazard models...
[1748527400.32] Fast feature engineering...
[1748527403.22] Feature engineering complete
[1748527403.23] Training on 5079 samples, 9 classes
[1748527403.24] Training ridge...
[1748527403.24] Building pipeline for RidgeClassifier...
Trained ridge in 8.97s
[1748527412.40] ridge - Macro F1: 0.7760, Weighted F1: 0.9117
[1748527412.53] Saved ridge model as: ridge_hazard_model.joblib
[1748527412.53] Training lightgbm...
[1748527412.53] Building pipeline for LGBMClassifier...
Trained lightgbm in 194.08s
[1748527607.28] lightgbm - Macro F1: 0.7569, Weighted F1: 0.9119
[1748527607.88] Saved lightgbm model as: lightgbm_hazard_model.joblib
[1748527607.88] Training logistic...
[1748527607.88] Building pipeline for LogisticRegression...
Trained logistic in 20.57s
[1748527628.76] logistic - Macro F1: 0.7234, Weighted F1: 0.8949
[1748527629.00] Saved logistic model as: logistic_hazard_model.joblib

[1748527629.01] Best model: ridge (Macro F1: 0.7760)

Classification Report:
                                precision    recall  f1-score   support

                     allergens       0.94      0.95      0.95       371
                    biological       0.98      0.96      0.97       348
                      chemical       0.89      0.82      0.85        57
food additives and flavourings       0.60      0.60      0.60         5
                foreign bodies       0.92      0.93      0.92       112
                         fraud       0.66      0.68      0.67        74
          organoleptic aspects       0.53      0.73      0.62        11
                  other hazard       0.74      0.63      0.68        27
              packaging defect       0.73      0.73      0.73        11

                      accuracy                           0.91      1016
                     macro avg       0.78      0.78      0.78      1016
                  weighted avg       0.91      0.91      0.91      1016


[1748527629.27] Training Summary:
ridge: 0.7760
lightgbm: 0.7569
logistic: 0.7234
[1748527629.28] Training complete!
Loaded 997 test cases
[1748527629.34] Fast feature engineering...
[1748527631.22] Feature engineering complete
✅ ridge predictions saved to ridge_predictions.csv
✅ logistic predictions saved to logistic_predictions.csv
✅ lightgbm predictions saved to lightgbm_predictions.csv
✅ Combined predictions saved to all_model_predictions.csv

Sample Predictions:

RIDGE Model:
       ID          hazard
0  TEST_1      biological
1  TEST_2      biological
2  TEST_3      biological
3  TEST_4      biological
4  TEST_5  foreign bodies

LOGISTIC Model:
       ID          hazard
0  TEST_1      biological
1  TEST_2      biological
2  TEST_3      biological
3  TEST_4      biological
4  TEST_5  foreign bodies

LIGHTGBM Model:
       ID          hazard
0  TEST_1      biological
1  TEST_2      biological
2  TEST_3      biological
3  TEST_4      biological
4  TEST_5  foreign bodies
```

# Deliverables

>> We will be using GitHub classroom to track your progress.

>> Participants SHOULD REFRAIN from creating any further repos or upload files anywhere else.

> Codes (pre-processing pipeline, model building and testing) - either in `main.py` OR upload `main.ipynb` file
> Test run file (best run, in .csv format) - upload a `preds.csv` file
```


- Please make sure that your test run file adheres to the correct format and contains the correct column headers (especially the ID and prediction column names - hazard and product), incase of any mismatch our system will fail to evaluate your submissions.
