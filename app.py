import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

BASE = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE, "train_FD001.txt")
THRESHOLD = 30

st.set_page_config(page_title="Machine Failure Early Warning", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:2rem}
.hero{padding:1.5rem 2rem;border-radius:18px;background:linear-gradient(120deg,#0f172a,#1d4ed8);color:white;margin-bottom:1.2rem}
.hero h1{margin:0}.status{padding:1rem;border-radius:14px;font-size:1.2rem;font-weight:700}
</style>
""", unsafe_allow_html=True)

COLS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        st.error("train_FD001.txt is missing. Please upload the complete project repository to GitHub.")
        st.stop()
    df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLS)
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["early_warning"] = (df["RUL"] <= THRESHOLD).astype(int)
    return df.drop_duplicates().copy()

@st.cache_resource(show_spinner="Training the model for the first time. This may take a few seconds...")
def train_model():
    df = load_data()
    candidate_features = [c for c in COLS if c != "engine_id"]
    feature_cols = [c for c in candidate_features if df[c].var() > 1e-8]
    X, y, groups = df[feature_cols], df["early_warning"], df["engine_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), feature_cols)
    ])
    # The model is trained in memory, so no model.joblib is required.
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=180,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            min_samples_leaf=1
        ))
    ])
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    test_x, test_y = X.iloc[test_idx], y.iloc[test_idx]
    test_prob = model.predict_proba(test_x)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(test_y, test_pred),
        "Precision": precision_score(test_y, test_pred, zero_division=0),
        "Recall": recall_score(test_y, test_pred, zero_division=0),
        "F1-score": f1_score(test_y, test_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(test_y, test_prob)
    }
    return model, df, feature_cols, metrics, test_y, test_pred, test_prob

model, df, FEATURES, METRICS, TEST_Y, TEST_PRED, TEST_PROB = train_model()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Live Early Warning", "Data & EDA", "Model Evaluation", "About the Project"])

if page == "Live Early Warning":
    st.markdown('<div class="hero"><h1>Machine Failure Early Warning</h1><p>Predict whether a turbofan engine is within 30 cycles of failure.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "Random Forest")
    c2.metric("Test ROC-AUC", f"{METRICS['ROC-AUC']:.3f}")
    c3.metric("Warning threshold", f"{THRESHOLD} cycles")
    st.info("The model is trained automatically from train_FD001.txt when this app starts. No model.joblib file is needed.")
    st.subheader("Enter an engine snapshot")
    st.caption("The default values are training medians. Replace them with a sensor snapshot when available.")
    med = df[FEATURES].median()
    q01, q99 = df[FEATURES].quantile(0.01), df[FEATURES].quantile(0.99)
    left, right = st.columns(2)
    values = {}
    for i, feature in enumerate(FEATURES):
        target = left if i % 2 == 0 else right
        step = 0.001 if abs(float(med[feature])) < 1 else 0.1
        values[feature] = target.number_input(
            feature,
            value=float(med[feature]),
            min_value=float(q01[feature]),
            max_value=float(q99[feature]),
            step=step,
            format="%.5f"
        )
    if st.button("Run early-warning prediction", type="primary", use_container_width=True):
        row = pd.DataFrame([values])[FEATURES]
        probability = float(model.predict_proba(row)[0, 1])
        warning = probability >= 0.5
        if warning:
            st.markdown(f'<div class="status" style="background:#fee2e2;color:#991b1b">EARLY WARNING: elevated failure risk — probability {probability:.1%}</div>', unsafe_allow_html=True)
            st.warning("Recommended action: inspect the engine and review its maintenance history.")
        else:
            st.markdown(f'<div class="status" style="background:#dcfce7;color:#166534">NORMAL RANGE: no early warning — probability {probability:.1%}</div>', unsafe_allow_html=True)
        distances = (row.iloc[0] - med).abs().sort_values(ascending=False).head(8)
        explanation = pd.DataFrame({"feature": distances.index, "distance_from_training_median": distances.values})
        st.plotly_chart(px.bar(explanation, x="distance_from_training_median", y="feature", orientation="h", title="Inputs most different from the training median"), use_container_width=True)
        st.caption("This local explanation highlights unusual inputs. It is not a causal explanation.")

elif page == "Data & EDA":
    st.title("Data understanding and exploratory analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Engines", df.engine_id.nunique())
    c3.metric("Model features", len(FEATURES))
    c4.metric("Missing cells", int(df.isna().sum().sum()))
    st.write("NASA C-MAPSS FD001 contains run-to-failure turbofan trajectories. The target is 1 when RUL is at most 30 cycles.")
    fig1 = px.histogram(df, x="early_warning", color="early_warning", title="Class balance", labels={"early_warning": "Early warning"})
    fig2 = px.histogram(df, x="RUL", nbins=40, marginal="box", title="Remaining Useful Life distribution")
    tab1, tab2, tab3, tab4 = st.tabs(["Class balance", "RUL", "Sensor distributions", "Correlation"])
    with tab1: st.plotly_chart(fig1, use_container_width=True)
    with tab2:
        fig2.add_vline(x=THRESHOLD, line_dash="dash", line_color="red", annotation_text="30-cycle threshold")
        st.plotly_chart(fig2, use_container_width=True)
    with tab3:
        selected = st.multiselect("Select sensors", [f"sensor_{i}" for i in range(1, 22)], default=["sensor_2", "sensor_3", "sensor_11", "sensor_15"])
        if selected:
            melted = df.sample(min(5000, len(df)), random_state=42).melt(id_vars="early_warning", value_vars=selected, var_name="sensor", value_name="value")
            st.plotly_chart(px.box(melted, x="sensor", y="value", color="early_warning", facet_col="sensor", facet_col_wrap=2, title="Selected sensor distributions by class"), use_container_width=True)
    with tab4:
        corr = df[FEATURES + ["RUL"]].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation heatmap"), use_container_width=True)
    st.subheader("Quality checks")
    st.dataframe(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str), "missing": df.isna().sum().values, "unique": df.nunique().values}), use_container_width=True, hide_index=True)

elif page == "Model Evaluation":
    st.title("Model evaluation and explainability")
    st.dataframe(pd.DataFrame([METRICS], index=["Random Forest"]).style.format("{:.3f}"), use_container_width=True)
    fpr, tpr, _ = roc_curve(TEST_Y, TEST_PROB)
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Random Forest AUC={METRICS['ROC-AUC']:.3f}"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference", line=dict(dash="dash")))
    roc_fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    st.plotly_chart(roc_fig, use_container_width=True)
    cm = confusion_matrix(TEST_Y, TEST_PRED)
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix", labels=dict(x="Predicted", y="Actual")), use_container_width=True)
    classifier = model.named_steps["classifier"]
    importances = pd.Series(classifier.feature_importances_, index=FEATURES).sort_values(ascending=False).head(15).sort_values()
    st.plotly_chart(px.bar(importances, orientation="h", title="Global explainability: Random Forest feature importance", labels={"value": "Importance", "index": "Feature"}), use_container_width=True)
    st.write("The holdout split is grouped by engine ID, so the same engine does not appear in both training and testing. The preprocessing and model are trained together in one pipeline.")

else:
    st.title("About the project")
    st.markdown("""
    This project uses NASA's C-MAPSS FD001 turbofan degradation dataset to classify whether an engine is within 30 cycles of failure.

    The Streamlit version is intentionally self-contained. It does not load `model.joblib`; it trains a Random Forest in memory on the first run and caches it with `st.cache_resource`.

    **Dataset source:** [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

    **Required GitHub files:** `app.py`, `train_FD001.txt`, and `requirements.txt`. The `artifacts` folder and `model.joblib` are not required for this app version.
    """)
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
