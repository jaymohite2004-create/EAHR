
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import io, base64
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve, RocCurveDisplay)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(layout="wide", page_title="Insurance POLICY_STATUS Predictor")

# ---------- Helpers ----------
@st.cache_data
def load_default_data(path="Insurance..xlsx"):
    df = pd.read_excel(path)
    return df

def detect_target_column(df):
    # try to identify POLICY STATUS-like column
    for c in df.columns:
        key = c.strip().lower().replace(" ", "").replace("_","")
        if "policystatus" in key or ("policy" in key and "status" in key) or "attrition" in key:
            return c
    # fallback to last column
    return df.columns[-1]

def preprocess_df(df, target_col=None, drop_identity=True):
    df = df.copy()
    # Strip column names
    df.columns = [c.strip() for c in df.columns]
    if target_col is None:
        target_col = detect_target_column(df)
    if target_col not in df.columns:
        raise ValueError("target column not found")
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].astype(str).str.strip().copy()

    # Drop identifier-like columns that are high cardinality
    # Common identifiers: name, id, policy_no (policy_no numeric maybe useful - keep)
    drop_cols = []
    for c in X.columns:
        if any(k in c.lower() for k in ["name", "id", "email"]) and X[c].nunique() > 50:
            drop_cols.append(c)
    if drop_identity and drop_cols:
        X = X.drop(columns=drop_cols)

    # Separate numeric and categorical
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Build preprocessing pipeline (impute numeric median, categorical most frequent + OHE)
    num_transformer = SimpleImputer(strategy="median")
    cat_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))])
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ], remainder="drop")

    # Fit preprocessor on X and transform
    X_proc = preprocessor.fit_transform(X)
    # Build feature names
    feature_names = []
    if num_cols:
        feature_names.extend(num_cols)
    if cat_cols:
        try:
            ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
            ohe_names = list(ohe.get_feature_names_out(cat_cols))
        except Exception:
            ohe_names = []
        feature_names.extend(ohe_names)

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X, y, X_proc, y_enc, preprocessor, feature_names, le, target_col

def train_models(X, y_enc, preprocessor, feature_names, random_state=42):
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=random_state, stratify=y_enc)

    # Create pipelines
    clf_dt = Pipeline([("preproc", preprocessor), ("clf", DecisionTreeClassifier(random_state=random_state))])
    clf_rf = Pipeline([("preproc", preprocessor), ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state))])
    clf_gb = Pipeline([("preproc", preprocessor), ("clf", GradientBoostingClassifier(n_estimators=200, random_state=random_state))])

    for p in (clf_dt, clf_rf, clf_gb):
        p.fit(X_train, y_train)

    models = {"Decision Tree": clf_dt, "Random Forest": clf_rf, "Gradient Boosting": clf_gb}
    return models, X_train, X_test, y_train, y_test

def evaluate_models(models, X_train, X_test, y_train, y_test, label_encoder):
    results = []
    roc_data = {}
    importances = {}
    for name, pipe in models.items():
        clf = pipe.named_steps["clf"]
        # predictions
        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)
        # probabilities
        try:
            y_test_proba = pipe.predict_proba(X_test)[:,1]
        except Exception:
            try:
                scores = pipe.decision_function(X_test)
                y_test_proba = (scores - scores.min())/(scores.max()-scores.min())
            except Exception:
                y_test_proba = None
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred, zero_division=0)
        recall = recall_score(y_test, y_test_pred, zero_division=0)
        f1 = f1_score(y_test, y_test_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_test_proba) if y_test_proba is not None else np.nan
        results.append({"Algorithm": name, "Train Accuracy": train_acc, "Test Accuracy": test_acc,
                        "Precision (test)": precision, "Recall (test)": recall, "F1-score (test)": f1,
                        "AUC (test)": auc})
        if y_test_proba is not None:
            fpr, tpr, thr = roc_curve(y_test, y_test_proba)
            roc_data[name] = (fpr, tpr, auc)
        # feature importances if available
        try:
            imp = clf.feature_importances_
            importances[name] = imp
        except Exception:
            importances[name] = None

    results_df = pd.DataFrame(results).set_index("Algorithm")
    return results_df, roc_data, importances

def plot_confusion_matrix(cm, labels, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4,3))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]), xticklabels=labels, yticklabels=labels, title=title, ylabel="True label", xlabel="Predicted label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max()/2.
    import itertools
    for i,j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j,i,format(cm[i,j],'d'), ha="center", va="center", color="white" if cm[i,j]>thresh else "black")
    st.pyplot(fig)

def get_feature_names_from_preprocessor(preprocessor, original_df):
    num_cols = original_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = original_df.select_dtypes(exclude=[np.number]).columns.tolist()
    feature_names = []
    if num_cols:
        feature_names.extend(num_cols)
    if cat_cols:
        try:
            ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
            ohe_names = list(ohe.get_feature_names_out(cat_cols))
        except Exception:
            ohe_names = []
        feature_names.extend(ohe_names)
    return feature_names

def to_excel_download(df):
    towrite = io.BytesIO()
    df.to_excel(towrite, index=False, engine='openpyxl')
    towrite.seek(0)
    return towrite

# ---------- App UI ----------
st.title("Insurance POLICY_STATUS — Explorer & Prediction Dashboard")
st.markdown("Upload your dataset or use the default one bundled with this package. The app trains three models (Decision Tree, Random Forest, Gradient Boosting) and provides charts, metrics and prediction export.")

# Sidebar: upload or use default
st.sidebar.header("Data selection")
uploaded_file = st.sidebar.file_uploader("Upload dataset (.csv or .xlsx). If none, default dataset will be used.", type=["csv","xlsx"])
use_sample = st.sidebar.checkbox("Use bundled default dataset", value=True)

if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.sidebar.success(f"Loaded {uploaded_file.name}")
    except Exception as e:
        st.sidebar.error("Could not read uploaded file. Using default.")
        df = load_default_data()
else:
    if use_sample:
        df = load_default_data()
    else:
        df = load_default_data()

st.sidebar.write("Preview of dataset:")
st.sidebar.dataframe(df.head())

# Detect target column and show
target_col = detect_target_column(df)
st.sidebar.info(f"Detected target column: **{target_col}**")

tabs = st.tabs(["Overview & Charts", "Train & Evaluate Models", "Predict & Download"])
# ---------------- Overview & Charts ----------------
with tabs[0]:
    st.header("Exploratory Charts (5 insights)")
    st.markdown("The charts below provide a mix of distributional, aggregated and relational insights.")
    # Chart 1: Target distribution
    st.subheader("1) POLICY_STATUS distribution")
    vc = df[target_col].astype(str).str.strip().value_counts()
    fig1 = px.bar(x=vc.index, y=vc.values, labels={"x":"Policy Status","y":"Count"}, title="Policy Status Counts")
    st.plotly_chart(fig1, use_container_width=True)

    # Chart 2: SUM_ASSURED distribution (hist + box)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "SUM_ASSURED" in df.columns:
        st.subheader("2) SUM_ASSURED distribution with boxplot")
        fig2 = px.histogram(df, x="SUM_ASSURED", nbins=50, marginal="box", title="Distribution of SUM_ASSURED")
        st.plotly_chart(fig2, use_container_width=True)
    elif num_cols:
        st.subheader("2) Numeric feature distribution example (first numeric column)")
        fig2 = px.histogram(df, x=num_cols[0], nbins=50, marginal="box", title=f"Distribution of {num_cols[0]}")
        st.plotly_chart(fig2, use_container_width=True)

    # Chart 3: Average SUM_ASSURED by ZONE (or first categorical)
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    zone_col = None
    for c in ["ZONE","Region","PI_STATE"]:
        if c in df.columns:
            zone_col = c
            break
    if zone_col is None and cat_cols:
        zone_col = cat_cols[0]
    if "SUM_ASSURED" in df.columns and zone_col is not None:
        st.subheader("3) Average SUM_ASSURED by " + zone_col)
        pivot = df.groupby(zone_col)["SUM_ASSURED"].mean().reset_index().sort_values("SUM_ASSURED", ascending=False)
        fig3 = px.bar(pivot, x=zone_col, y="SUM_ASSURED", title=f"Average SUM_ASSURED by {zone_col}")
        st.plotly_chart(fig3, use_container_width=True)

    # Chart 4: REASON_FOR_CLAIM by GENDER stacked bar (if columns exist)
    if ("REASON_FOR_CLAIM" in df.columns) and ("PI_GENDER" in df.columns):
        st.subheader("4) REASON_FOR_CLAIM by PI_GENDER (stacked)")
        ct = pd.crosstab(df["REASON_FOR_CLAIM"].astype(str), df["PI_GENDER"].astype(str))
        ct = ct.reset_index().melt(id_vars="REASON_FOR_CLAIM", var_name="Gender", value_name="Count")
        fig4 = px.bar(ct, x="REASON_FOR_CLAIM", y="Count", color="Gender", title="Reason for Claim by Gender", barmode="stack")
        st.plotly_chart(fig4, use_container_width=True)

    # Chart 5: Correlation heatmap for numeric columns
    st.subheader("5) Correlation heatmap (numeric features)")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        fig5, ax = plt.subplots(figsize=(8,4))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(num_cols))); ax.set_xticklabels(num_cols, rotation=45, ha="right")
        ax.set_yticks(range(len(num_cols))); ax.set_yticklabels(num_cols)
        fig5.colorbar(im, ax=ax)
        st.pyplot(fig5)
    else:
        st.info("Not enough numeric columns to show correlation heatmap.")

# ---------------- Train & Evaluate Models ----------------
with tabs[1]:
    st.header("Train all models (Decision Tree, Random Forest, Gradient Boosting)")
    st.markdown("Click **Train Models** to run training with stratified split and show performance metrics, confusion matrices, ROC and feature importances.")

    if st.button("Train Models"):
        with st.spinner("Preprocessing and training models..."):
            # Preprocess
            try:
                X_raw, y_raw, X_proc, y_enc, preprocessor, feature_names, label_encoder, detected_target = preprocess_df(df, target_col=target_col)
            except Exception as e:
                st.error("Preprocessing failed: " + str(e))
                st.stop()
            models, X_train, X_test, y_train, y_test = train_models(X_raw, y_enc, preprocessor, feature_names)
            results_df, roc_data, importances = evaluate_models(models, X_train, X_test, y_train, y_test, label_encoder)
            st.success("Training completed.")

            st.subheader("Metrics table")
            st.dataframe(results_df.style.format("{:.4f}"))

            # Download metrics
            csv = results_df.reset_index().to_csv(index=False).encode('utf-8')
            st.download_button("Download metrics CSV", data=csv, file_name="model_metrics_summary.csv", mime="text/csv")

            # Confusion matrices (train & test) per model
            st.subheader("Confusion Matrices (Train and Test)")
            for name, pipe in models.items():
                st.markdown(f"**{name}**")
                y_train_pred = pipe.predict(X_train)
                y_test_pred = pipe.predict(X_test)
                cm_train = confusion_matrix(y_train, y_train_pred)
                cm_test = confusion_matrix(y_test, y_test_pred)
                col1, col2 = st.columns(2)
                with col1:
                    st.write("Train")
                    plot_confusion_matrix(cm_train, labels=label_encoder.classes_, title=f"{name} - Train")
                with col2:
                    st.write("Test")
                    plot_confusion_matrix(cm_test, labels=label_encoder.classes_, title=f"{name} - Test")

            # ROC combined
            st.subheader("ROC Curve (all models)")
            fig = px.line(title="ROC Curve")
            for name, (fpr, tpr, auc) in roc_data.items():
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc:.3f})")
            fig.add_scatter(x=[0,1], y=[0,1], mode="lines", name="Random", line=dict(dash="dash"))
            st.plotly_chart(fig, use_container_width=True)

            # Feature importances
            st.subheader("Feature Importances (Top 20)")
            for name, imp in importances.items():
                st.markdown(f"**{name}**")
                if imp is None:
                    st.info("This model has no feature_importances_ attribute or preprocessing made names unavailable.")
                    continue
                # Get feature names
                fnames = get_feature_names_from_preprocessor(preprocessor, X_raw)
                if len(fnames) != len(imp):
                    # try to align (if mismatch, skip detailed labels)
                    top_idx = np.argsort(imp)[-20:][::-1]
                    top_vals = imp[top_idx]
                    fig, ax = plt.subplots()
                    ax.barh(range(len(top_vals)), top_vals[::-1])
                    ax.set_yticks(range(len(top_vals)))
                    ax.set_yticklabels([f"feature_{i}" for i in top_idx[::-1]])
                    ax.set_title(f"{name} - Top features (by index)")
                    st.pyplot(fig)
                else:
                    imp_series = pd.Series(imp, index=fnames).sort_values(ascending=False).head(20)[::-1]
                    fig, ax = plt.subplots(figsize=(8,6))
                    imp_series.plot.barh(ax=ax)
                    ax.set_xlabel("Importance")
                    st.pyplot(fig)

            # Save models into session state for prediction tab
            st.session_state["trained_models"] = models
            st.session_state["preprocessor"] = preprocessor
            st.session_state["label_encoder"] = label_encoder
            st.session_state["X_raw_example"] = X_raw
            st.session_state["detected_target"] = detected_target

    else:
        st.info("Click the Train Models button to start training.")

# ---------------- Predict & Download ----------------
with tabs[2]:
    st.header("Upload new dataset to predict POLICY_STATUS and download labeled data")
    st.markdown("If you trained models above, they will be used. Otherwise Random Forest will be trained automatically on the bundled dataset.")

    upload = st.file_uploader("Upload new dataset (.csv or .xlsx) for prediction", type=["csv","xlsx"])
    model_choice = st.selectbox("Model to use for prediction", ["Random Forest","Decision Tree","Gradient Boosting"])
    if "trained_models" in st.session_state:
        trained_models = st.session_state["trained_models"]
        preprocessor = st.session_state["preprocessor"]
        label_encoder = st.session_state["label_encoder"]
    else:
        trained_models = None
        preprocessor = None
        label_encoder = None

    if upload is not None:
        if upload.name.lower().endswith(".csv"):
            new_df = pd.read_csv(upload)
        else:
            new_df = pd.read_excel(upload)
        st.write("New data preview:")
        st.dataframe(new_df.head())

        if st.button("Predict on uploaded data"):
            # Ensure we have a trained model
            if trained_models is None:
                with st.spinner("Training Random Forest on default dataset (no previous model found)..."):
                    try:
                        X_raw, y_raw, X_proc, y_enc, preprocessor, feature_names, label_encoder, detected_target = preprocess_df(df, target_col=target_col)
                    except Exception as e:
                        st.error("Preprocessing failed: " + str(e))
                        st.stop()
                    models, X_train, X_test, y_train, y_test = train_models(X_raw, y_enc, preprocessor, feature_names)
                    trained_models = models
                    st.session_state["trained_models"] = trained_models
                    st.session_state["preprocessor"] = preprocessor
                    st.session_state["label_encoder"] = label_encoder

            # Prepare new_df: ensure same columns present as training (preprocessor will handle)
            # Predict using selected model
            pipe = trained_models[model_choice]
            try:
                preds_enc = pipe.predict(new_df)
            except Exception:
                # If the pipeline expects preprocessing, try applying preprocessor
                try:
                    Xnew_proc = preprocessor.transform(new_df)
                    clf = pipe.named_steps["clf"]
                    preds_enc = clf.predict(Xnew_proc)
                except Exception as e:
                    st.error("Prediction failed: " + str(e))
                    st.stop()

            preds = label_encoder.inverse_transform(preds_enc)
            out_df = new_df.copy()
            out_df["PRED_POLICY_STATUS"] = preds
            st.success("Prediction complete. Preview:")
            st.dataframe(out_df.head())

            # Download labeled dataset as Excel or CSV
            towrite = io.BytesIO()
            out_df.to_excel(towrite, index=False, engine='openpyxl')
            towrite.seek(0)
            st.download_button("Download labeled dataset (.xlsx)", data=towrite, file_name="predicted_with_policy_status.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    else:
        st.info("Upload a dataset to run predictions (columns should be similar to the training dataset).")
