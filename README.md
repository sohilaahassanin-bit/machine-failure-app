# Machine Failure Early Warning

End-to-end machine learning project using NASA's C-MAPSS FD001 turbofan degradation dataset.

## Problem
Classify whether a turbofan engine is within 30 operational cycles of failure. The application is designed for maintenance engineers: upload a sensor snapshot or adjust the controls to receive an early-warning status, probability, and explanation.

## Dataset provenance
NASA C-MAPSS Jet Engine Simulated Data: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
Reference: Saxena et al., PHM08, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation”. NASA describes FD001 as 100 training and 100 test trajectories, one operating condition and one HPC degradation fault mode. License is not specified on the NASA catalog page; use is attributed to NASA and the cited paper.

## Target
`early_warning = 1` when `RUL <= 30` cycles, else 0. This threshold is an operational project choice, not a NASA-provided label.

## Run
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py --server.port 8501
```

## Files
- `train_model.py`: loading, cleaning, EDA artifacts, grouped split, preprocessing, three models, tuning, evaluation, explainability, model persistence.
- `app.py`: Streamlit dashboard with overview, EDA, model evaluation, and live early-warning prediction.
- `report.md`: written project workflow and findings generated from the run.
- `artifacts/`: metrics, plots, feature schema, saved model.
