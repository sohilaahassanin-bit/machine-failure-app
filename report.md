# Machine Failure Early Warning — Project Report

## 1. Problem and data understanding
This project addresses predictive maintenance: warn maintenance engineers when a turbofan engine is likely to fail within the next 30 operational cycles. The supervised task is binary classification. The target is `early_warning = 1` when computed RUL is <= 30 cycles.

The dataset is NASA C-MAPSS FD001, a multivariate run-to-failure simulation with 100 training trajectories, one operating condition, one HPC degradation mode, 3 operational settings, 21 sensors, and noise. Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data. The NASA catalog states that the license is not specified, so attribution and the source link are retained.

After loading, the data contains 20,631 rows and 28 columns. Engine ID is a grouping identifier, not a predictive feature. No personal identifiers are present.

## 2. Cleaning
There were 0 exact duplicate rows and 0 missing cells; duplicates were removed and missing values are median-imputed inside the training pipeline. Sensor/operational values are retained rather than capped because they represent degradation signals; IQR counts are documented in `artifacts/metadata.json`. Near-zero-variance columns are removed from the model schema.

## 3. EDA findings
1. The warning class is less frequent than the normal class because each engine spends more cycles away from failure; class weights were therefore used.
2. RUL decreases by construction as cycle advances, and the 30-cycle threshold creates an operationally meaningful boundary.
3. Several sensor distributions shift and become more dispersed near the warning window; the boxplots and correlation heatmap show that sensor measurements are not equally informative.
4. Engines are split by engine ID, preventing rows from the same engine leaking across train and test.

## 4. Preprocessing and model development
The input X excludes engine ID, RUL and the derived target. Numeric features are median-imputed and standardized in a single pipeline. Three meaningfully different models were trained: logistic regression, random forest, and histogram gradient boosting. A grouped 80/20 holdout was used, and a grouped 4-fold grid search tuned random forest depth, leaf size, and number of trees using F1.

## 5. Evaluation and reliability
The selected model is **Tuned Random Forest**. Metrics are in `artifacts/model_metrics.csv`; ROC curves and a confusion matrix are shown in the app. Recall is emphasized because missed warnings are operationally more costly than unnecessary inspections. The test split is untouched until final evaluation.

## 6. Explainable AI
Global behavior is explained with permutation importance: the app shows which sensors cause the largest F1 decrease when shuffled. Local behavior is presented for each live input as a ranked comparison between the entered value and the training median, with a plain-language note that association is not causation. XAI is intended to support inspection decisions, not replace engineering judgment.

## 7. Deployment
Run `streamlit run app.py --server.port 8501`. The app validates all required fields, uses the exact saved schema, shows the warning probability and label, and provides global/local explanation.
