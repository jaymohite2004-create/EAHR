# Insurance POLICY_STATUS Streamlit App

This repository contains a Streamlit dashboard (`app.py`) that:
- Provides exploratory charts and insights (5 visualizations).
- Trains three models (Decision Tree, Random Forest, Gradient Boosting) using a stratified split and displays metrics: Train/Test Accuracy, Precision, Recall, F1-score, AUC.
- Shows confusion matrices (train/test), ROC curves, and feature importances.
- Allows uploading a new dataset for prediction and downloading the labeled results.


**How to use:**

1. Create a new GitHub repo and upload **all files** from this package to the root of the repo (do not create subfolders).

2. In Streamlit Cloud, point the app to the repo and set the main file to `app.py`.

3. The app uses default packages (no pinned versions) — if Streamlit Cloud requires, add versions later.



**Files in this package:**

- `app.py` — main Streamlit application
- `requirements.txt` — dependencies (without pinned versions)
- `Insurance..xlsx` — default dataset (used if no upload is provided)
- `README.md` — this file


Notes:
- The app attempts to auto-detect the target column (e.g., `POLICY_STATUS`).
- High-cardinality identifier columns like names are dropped automatically during preprocessing to avoid feature explosion.
- For production use, consider adding hyperparameter tuning, target encoding for high-cardinality categorical features, and saving models to disk.