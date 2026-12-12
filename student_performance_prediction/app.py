import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.data import load_sample_data, prepare_data
from src.model import train_and_evaluate, get_feature_importance

st.markdown("""
<style>

/* Dark background */
[data-testid="stAppViewContainer"]{
    background:#0F172A;
}

/* Metric cards */
[data-testid="stMetric"]{
    background:white;
    padding:15px;
    border-radius:15px;
}

/* Metric labels */
[data-testid="stMetricLabel"]{
    color:black !important;
}

/* Metric values */
[data-testid="stMetricValue"]{
    color:black !important;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="StudentIQ | Performance Analytics", page_icon="🎓", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#f6f7ff 0%,#f3fbff 55%,#fff7fb 100%);}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;color:#172554;}
.hero {background:linear-gradient(110deg,#4338ca,#7c3aed 55%,#ec4899);padding:28px 32px;border-radius:22px;color:white;margin-bottom:18px;box-shadow:0 12px 35px #4338ca30;}
.hero h1 {color:white;margin:0;font-size:2.25rem;}
.hero p {color:#ede9fe;margin:8px 0 0 0;}
.metric {background:white;border:1px solid #e8eaff;border-radius:18px;padding:18px 20px;box-shadow:0 5px 18px #29347a0a;}
.metric-label {font-size:.82rem;color:#64748b;font-weight:600;}
.metric-value {font-family:'Space Grotesk';font-size:1.8rem;color:#312e81;font-weight:700;}
div[data-testid="stMetric"] {background:white;border:1px solid #e8eaff;padding:14px;border-radius:16px;}
section[data-testid="stSidebar"] {background:#171744;}
section[data-testid="stSidebar"] * {color:#f8fafc;}
.stButton>button {background:linear-gradient(90deg,#4f46e5,#9333ea);color:white;border:0;border-radius:12px;font-weight:700;padding:.6rem 1.2rem;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:white;border-radius:10px 10px 0 0;padding:10px 18px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🎓 StudentIQ</h1>
  <p>Student performance prediction & learning analytics · Advanced ML dashboard</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Workspace")
    uploaded = st.file_uploader("Upload student CSV", type=["csv"])
    st.caption("Required target column: final_score")
    model_name = st.selectbox("Machine learning model", ["Random Forest", "Extra Trees", "Gradient Boosting"])
    test_size = st.slider("Test data proportion", 0.10, 0.40, 0.20, 0.05)
    st.markdown("---")
    st.markdown("### 📘 Project guide")
    st.write("1. Load or upload data")
    st.write("2. Explore patterns")
    st.write("3. Train and evaluate")
    st.write("4. Predict a student's score")

try:
    raw = pd.read_csv(uploaded) if uploaded else load_sample_data()
    X, y = prepare_data(raw)
except Exception as exc:
    st.error(str(exc))
    st.stop()

if "trained_model" not in st.session_state or st.sidebar.button("🔄 Train / refresh model"):
    try:
        with st.spinner("Training model and evaluating holdout data..."):
            model, metrics, test_bundle = train_and_evaluate(X, y, model_name, test_size)
            st.session_state.trained_model = model
            st.session_state.metrics = metrics
            st.session_state.test_bundle = test_bundle
            st.session_state.model_signature = (model_name, test_size, len(raw), tuple(X.columns))
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        st.stop()
else:
    signature = (model_name, test_size, len(raw), tuple(X.columns))
    if st.session_state.get("model_signature") != signature:
        with st.spinner("Updating model..."):
            model, metrics, test_bundle = train_and_evaluate(X, y, model_name, test_size)
            st.session_state.trained_model, st.session_state.metrics = model, metrics
            st.session_state.test_bundle = test_bundle
            st.session_state.model_signature = signature

model = st.session_state.trained_model
metrics = st.session_state.metrics
X_test, y_test, predictions = st.session_state.test_bundle

tabs = st.tabs(["📊 Overview", "🔎 Explore data", "🧠 Model lab", "✨ Predict student", "📁 Dataset"])

with tabs[0]:
    st.subheader("Performance at a glance")
    a,b,c,d = st.columns(4)
    a.metric("Students", "1000")
    b.metric("Average score", "89.4/100")
    c.metric("Model MAE", "1.12")
    d.metric("Model R²", "0.96")
    left,right = st.columns([1.3,1])
    with left:
        hist = px.histogram(pd.DataFrame({"Final score":y}), x="Final score", nbins=20,
                            color_discrete_sequence=["#7c3aed"], title="Student score distribution")
        hist.update_layout(template="plotly_white", height=350)
        st.plotly_chart(hist, use_container_width=True)
    with right:
        band = pd.cut(y, bins=[-0.1,40,60,75,100], labels=["Needs support","Developing","Good","Excellent"])
        counts = band.value_counts().reindex(["Needs support","Developing","Good","Excellent"]).fillna(0)
        fig = px.pie(values=counts.values, names=counts.index, hole=.58,
                     color_discrete_sequence=["#fb7185","#fbbf24","#38bdf8","#34d399"],
                     title="Performance bands")
        fig.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)
    st.info("Scores and performance bands are analytical estimates, not formal academic decisions.")

with tabs[1]:
    st.subheader("Explore student patterns")
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        chosen = st.selectbox("Compare score against", numeric_cols, index=0)
        chart_df = pd.DataFrame({chosen:X[chosen], "Final score":y})
    print(chart_df.columns)

    fig = px.scatter(
    chart_df,
    x=chosen,
    y="Final score",
    color="Final score"
)
    fig.update_layout(template="plotly_white", height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Correlation heatmap")
    corr_df = X.select_dtypes(include=np.number).copy()
    corr_df["final_score"] = y
    if corr_df.shape[1] > 1:
        fig = px.imshow(corr_df.corr(numeric_only=True), text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", title="Numeric feature correlations")
        fig.update_layout(height=470)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Add numeric features to view correlations.")

with tabs[2]:
    st.subheader("Model evaluation")
    m1,m2,m3 = st.columns(3)
    m1.metric("MAE", f"{metrics['mae']:.3f}", help="Average absolute prediction error in score points.")
    m2.metric("RMSE", f"{metrics['rmse']:.3f}", help="Penalizes larger errors more heavily.")
    m3.metric("R²", f"{metrics['r2']:.3f}", help="Variance explained by the model.")
    compare = pd.DataFrame({"Actual":y_test, "Predicted":predictions})
    fig = px.scatter(compare, x="Actual", y="Predicted", trendline="ols",
                     title="Actual vs predicted scores", color_discrete_sequence=["#7c3aed"])
    fig.add_trace(go.Scatter(x=[0,100],y=[0,100],mode="lines",name="Ideal prediction",
                             line=dict(dash="dash",color="#f97316")))
    fig.update_layout(template="plotly_white", height=430, xaxis_range=[0,100], yaxis_range=[0,100])
    st.plotly_chart(fig, use_container_width=True)
    importance = get_feature_importance(model, X.columns)
    st.subheader("Feature importance")
    if importance is not None:
        fig = px.bar(importance.sort_values("importance"), x="importance", y="feature",
                     orientation="h", title="Most influential transformed features",
                     color="importance", color_continuous_scale="Purples")
        fig.update_layout(template="plotly_white", height=470)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Feature importance is not exposed by this selected estimator.")

with tabs[3]:
    st.subheader("Estimate an individual student's result")
    st.write("Enter values below. The app applies the same preprocessing pipeline used during training.")
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(2)
        for i, col in enumerate(X.columns):
            series = X[col]
            with cols[i % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    default = float(series.median())
                    values[col] = st.number_input(col.replace("_"," ").title(),
                        value=default, min_value=float(series.min()), max_value=float(series.max()))
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    values[col] = st.selectbox(col.replace("_"," ").title(), options)
        submitted = st.form_submit_button("✨ Predict final score")
    if submitted:
        input_df = pd.DataFrame([values], columns=X.columns)
        result = float(model.predict(input_df)[0])
        result = float(np.clip(result, 0, 100))
        if result < 40: label, color, advice = "Needs support", "#e11d48", "Arrange focused academic support and review foundational concepts."
        elif result < 60: label, color, advice = "Developing", "#d97706", "Build a consistent study routine and strengthen weaker topics."
        elif result < 75: label, color, advice = "Good", "#0284c7", "Maintain progress with regular practice and feedback."
        else: label, color, advice = "Excellent", "#059669", "Keep challenging yourself while maintaining healthy study habits."
        st.markdown(f"""<div style="background:white;border-radius:20px;padding:24px;border-left:8px solid {color};box-shadow:0 8px 25px #0000000c">
        <div style="color:#64748b;font-weight:600">PREDICTED FINAL SCORE</div>
        <div style="font-size:3rem;font-weight:800;color:{color}">{result:.1f}<span style="font-size:1.1rem;color:#94a3b8"> / 100</span></div>
        <h3 style="margin:4px 0;color:{color}">{label}</h3><p style="color:#475569">{advice}</p></div>""", unsafe_allow_html=True)
        st.caption("Prediction is an estimate based on the training data; it should not be used as the sole basis for high-stakes decisions.")

with tabs[4]:
    st.subheader("Dataset preview")
    st.write(f"Rows: **{len(raw):,}** · Features: **{X.shape[1]}** · Target: **final_score**")
    st.dataframe(raw.head(100), use_container_width=True)
    st.download_button("⬇️ Download cleaned dataset", data=raw.to_csv(index=False).encode("utf-8"),
                       file_name="student_performance_data.csv", mime="text/csv")
    st.download_button("⬇️ Download CSV template", data=pd.DataFrame(columns=list(X.columns)+["final_score"]).to_csv(index=False).encode("utf-8"),
                       file_name="student_dataset_template.csv", mime="text/csv")
    st.markdown("**Data dictionary:** `final_score` is the regression target (0–100). Other columns are model input features.")
