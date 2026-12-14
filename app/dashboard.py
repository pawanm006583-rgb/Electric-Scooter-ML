
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Electric Intelligence | ML Analytics",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = BASE_DIR / "results" / "model_metrics.csv"
MODEL_PATH = BASE_DIR / "models" / "scooter_models.pkl"

# ==========================================
# ANIMATED DESIGN SYSTEM
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080E19;
    --panel: #101C2D;
    --cyan: #49DDF4;
    --purple: #A78BFA;
    --muted: #8CA3B9;
    --white: #F3F7FC;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(27,126,171,.15), transparent 38%),
        radial-gradient(ellipse at 90% 20%, rgba(116,75,185,.12), transparent 35%),
        #080E19;
    color: var(--white);
}

/* Main content */

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Animated background glow */

.stApp::before {
    content: "";
    position: fixed;
    width: 500px;
    height: 500px;
    top: 10%;
    left: 40%;
    background: rgba(36, 175, 221, .045);
    filter: blur(110px);
    border-radius: 50%;
    pointer-events: none;
    animation: ambient 12s ease-in-out infinite alternate;
    z-index: 0;
}

@keyframes ambient {
    from {
        transform: translate(-50px, 0);
    }
    to {
        transform: translate(100px, 80px);
    }
}

/* Entrance animation */

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.block-container > div {
    animation: fadeUp .65s ease both;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D192A, #091321);
    border-right: 1px solid rgba(111, 177, 207, .12);
}

section[data-testid="stSidebar"] * {
    color: #D9E7F3;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px;
    border-radius: 9px;
}

/* Brand */

.brand {
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1.2px;
    color: #F2FAFF;
}

.brand span {
    color: var(--cyan);
}

.brand-sub {
    color: #7893A9;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 5px;
}

/* Hero */

.hero {
    position: relative;
    overflow: hidden;
    padding: 35px;
    border: 1px solid rgba(90, 199, 229, .19);
    border-radius: 20px;
    background:
        linear-gradient(120deg,
        rgba(20, 48, 70, .96),
        rgba(17, 25, 48, .95));
    margin-bottom: 26px;
    animation: fadeUp .8s ease both;
}

.hero::after {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    right: -100px;
    top: -160px;
    border-radius: 50%;
    background: rgba(73, 221, 244, .13);
    filter: blur(50px);
    animation: ambient 8s ease-in-out infinite alternate;
}

.hero-tag {
    color: var(--cyan);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    color: #F3F8FF;
    margin: 14px 0 10px 0;
    letter-spacing: -1.5px;
}

.hero p {
    color: #A9BDCE;
    font-size: 14px;
    max-width: 650px;
}

/* Status badge */

.status {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    color: #5BE5AE;
    background: rgba(37, 194, 126, .10);
    border: 1px solid rgba(37, 194, 126, .25);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* KPI cards */

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14253A, #101A2A);
    border: 1px solid rgba(104, 183, 215, .16);
    padding: 22px;
    border-radius: 15px;
    transition: all .3s ease;
    box-shadow: 0 8px 25px rgba(0,0,0,.15);
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-6px);
    border-color: rgba(73, 221, 244, .55);
    box-shadow: 0 12px 30px rgba(39, 176, 219, .12);
}

div[data-testid="stMetricLabel"] {
    color: #94ACC0;
}

div[data-testid="stMetricValue"] {
    color: #F4FAFF;
    font-weight: 800;
}

/* Sections */

.section-title {
    color: #EFF7FF;
    font-size: 23px;
    font-weight: 750;
    margin-top: 35px;
    margin-bottom: 6px;
}

.section-sub {
    color: #8299AF;
    font-size: 12px;
    margin-bottom: 20px;
}

.glass-card {
    background: linear-gradient(145deg,
        rgba(22, 39, 59, .90),
        rgba(14, 25, 41, .95));
    border: 1px solid rgba(113, 180, 211, .15);
    padding: 22px;
    border-radius: 15px;
    transition: all .3s ease;
}

.glass-card:hover {
    border-color: rgba(73, 221, 244, .45);
    transform: translateY(-3px);
}

.recommendation {
    padding: 22px;
    border-radius: 15px;
    background: linear-gradient(110deg,
        rgba(24, 122, 112, .18),
        rgba(28, 48, 77, .85));
    border: 1px solid rgba(64, 218, 180, .30);
}

.recommendation h3 {
    color: #63E9C2;
    margin: 0 0 10px 0;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #12AFCB, #6579E9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    transition: all .25s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(50, 177, 224, .28);
    color: white;
    border: none;
}

/* Inputs */

div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    background: #15243A;
    border-color: #30465D;
    border-radius: 9px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(113,180,211,.16);
    border-radius: 12px;
    overflow: hidden;
}

/* Dividers */

hr {
    border-color: rgba(124, 170, 197, .14);
}

/* Footer */

.footer {
    text-align: center;
    color: #647D93;
    font-size: 11px;
    padding: 30px 0 10px;
    border-top: 1px solid rgba(124,170,197,.14);
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD PROJECT DATA
# ==========================================

@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH)


@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


try:
    metrics_df = load_metrics()
    trained_models = load_models()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "Mean CV Accuracy"
]

for col in metric_columns:
    metrics_df[col] = pd.to_numeric(
        metrics_df[col], errors="raise"
    )

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 12px 0 25px">
        <div class="brand">⚡ ELECTRIC<span> INTELLIGENCE</span></div>
        <div class="brand-sub">MACHINE LEARNING PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Model Analytics",
            "Prediction Studio",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.markdown("""
    <div class="glass-card">
        <div style="color:#59E3B4;font-weight:700">
            ● All systems operational
        </div>
        <div style="color:#8BA4B8;font-size:11px;margin-top:8px">
            Models loaded successfully<br>
            Dataset connected<br>
            Prediction engine ready
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")
    st.caption("CASE STUDY 91 · SEMESTER III")


# ==========================================
# GLOBAL DATA
# ==========================================

best_model = metrics_df.loc[
    metrics_df["Accuracy"].idxmax()
]

model_count = len(metrics_df)


def section(title, subtitle):
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def show_kpis():

    a, b, c, d = st.columns(4)

    a.metric(
        "Best Accuracy",
        f"{best_model['Accuracy'] * 100:.2f}%",
        "Top test performance"
    )

    b.metric(
        "Best Precision",
        f"{best_model['Precision'] * 100:.2f}%",
        "Prediction quality"
    )

    c.metric(
        "Best Recall",
        f"{best_model['Recall'] * 100:.2f}%",
        "Actual buyers identified"
    )

    d.metric(
        "Best F1-Score",
        f"{best_model['F1-Score'] * 100:.2f}%",
        "Precision-recall balance"
    )


def show_comparison_chart(data, selected_metrics):

    chart_data = data.melt(
        id_vars="Model",
        value_vars=selected_metrics,
        var_name="Metric",
        value_name="Score"
    )

    chart_data["Score"] *= 100

    fig = px.bar(
        chart_data,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".1f",
        color_discrete_sequence=[
            "#49DDF4",
            "#A78BFA",
            "#55D6A5",
            "#F6B85E",
            "#F58DAD"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter",
            color="#C6D6E5"
        ),
        yaxis=dict(
            title="Performance (%)",
            range=[0, 105],
            gridcolor="rgba(120,160,190,.12)"
        ),
        xaxis=dict(
            title="",
            tickangle=0
        ),
        legend=dict(
            orientation="h",
            y=1.15
        ),
        margin=dict(
            l=15, r=15, t=50, b=15
        ),
        height=440
    )

    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        opacity=.92
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">⚡ ELECTRIC MOBILITY · ML ANALYTICS</div>
        <h1>Purchase Intent Intelligence</h1>
        <p>
        Understand customer behaviour, evaluate machine learning
        algorithms and identify the most suitable model for
        electric scooter purchase prediction.
        </p>
        <span class="status">● SYSTEM ONLINE</span>
    </div>
    """, unsafe_allow_html=True)

    show_kpis()

    section(
        "Model Performance Overview",
        "Compare the predictive performance of all three classification algorithms."
    )

    overview_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    show_comparison_chart(
        metrics_df,
        overview_metrics
    )

    section(
        "Recommended Model",
        "Based on the evaluated test and cross-validation results."
    )

    st.markdown(f"""
    <div class="recommendation">
        <h3>✦ {best_model['Model']}</h3>
        <p style="color:#B5C9D9">
        This model achieved the highest accuracy, precision,
        recall, F1-score and mean cross-validation accuracy
        among the three evaluated classifiers.
        </p>
        <div style="color:#64E5C4;font-size:13px;font-weight:700">
        {best_model['Accuracy']*100:.2f}% Test Accuracy
        &nbsp; · &nbsp;
        {best_model['Mean CV Accuracy']*100:.2f}% Mean CV Accuracy
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PAGE 2: MODEL ANALYTICS
# ==========================================

elif page == "Model Analytics":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">MODEL LAB / ANALYTICS</div>
        <h1>Algorithm Performance</h1>
        <p>Explore and compare the evaluation results of your
        trained classification algorithms.</p>
    </div>
    """, unsafe_allow_html=True)

    section(
        "Select Models",
        "Choose the algorithms you want to compare."
    )

    selected_models = st.multiselect(
        "Available classification models",
        metrics_df["Model"].tolist(),
        default=metrics_df["Model"].tolist()
    )

    if not selected_models:
        st.info("Select at least one model to continue.")
        st.stop()

    filtered_df = metrics_df[
        metrics_df["Model"].isin(selected_models)
    ].copy()

    section(
        "Performance Metrics",
        "Detailed comparison of model evaluation results."
    )

    display_df = filtered_df.copy()

    display_df[metric_columns] *= 100

    display_df[metric_columns] = display_df[
        metric_columns
    ].round(2)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.ProgressColumn(
                "Accuracy",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "Precision": st.column_config.ProgressColumn(
                "Precision",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "Recall": st.column_config.ProgressColumn(
                "Recall",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "F1-Score": st.column_config.ProgressColumn(
                "F1-Score",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "Mean CV Accuracy": st.column_config.ProgressColumn(
                "Mean CV Accuracy",
                format="%.2f%%",
                min_value=0,
                max_value=100
            )
        }
    )

    section(
        "Interactive Comparison",
        "Select metrics to visualize their relative performance."
    )

    selected_metrics = st.multiselect(
        "Evaluation metrics",
        metric_columns,
        default=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ]
    )

    if selected_metrics:
        show_comparison_chart(
            filtered_df,
            selected_metrics
        )

    section(
        "Cross-Validation Analysis",
        "Compare the average accuracy across five validation folds."
    )

    cv_data = filtered_df[
        ["Model", "Mean CV Accuracy"]
    ].copy()

    cv_data["Mean CV Accuracy"] *= 100

    cv_fig = px.bar(
        cv_data,
        x="Model",
        y="Mean CV Accuracy",
        color="Model",
        text_auto=".2f",
        color_discrete_sequence=[
            "#49DDF4",
            "#A78BFA",
            "#55D6A5"
        ]
    )

    cv_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        yaxis=dict(
            range=[0, 100],
            title="Mean CV Accuracy (%)",
            gridcolor="rgba(120,160,190,.12)"
        ),
        height=350
    )

    st.plotly_chart(
        cv_fig,
        use_container_width=True
    )


# ==========================================
# PAGE 3: PREDICTION STUDIO
# ==========================================

elif page == "Prediction Studio":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">PREDICTION ENGINE / CUSTOMER ANALYSIS</div>
        <h1>Prediction Studio</h1>
        <p>Enter customer information and use your trained
        machine learning model to predict purchase intent.</p>
    </div>
    """, unsafe_allow_html=True)

    section(
        "Customer Profile",
        "Provide the customer's characteristics."
    )

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:

            age = st.slider(
                "Customer Age",
                18, 60, 25
            )

            income = st.selectbox(
                "Income Band",
                ["Low", "Medium", "High"]
            )

            distance = st.number_input(
                "Daily Commute Distance (KM)",
                min_value=2.0,
                max_value=50.0,
                value=20.0,
                step=0.5
            )

        with right:

            charging = st.selectbox(
                "Home Charging Available?",
                ["Yes", "No"]
            )

            test_ride = st.selectbox(
                "Test Ride Taken?",
                ["Yes", "No"]
            )

            prediction_model = st.selectbox(
                "Select Prediction Model",
                list(trained_models.keys()),
                index=list(trained_models.keys()).index(
                    best_model["Model"]
                )
            )

        submitted = st.form_submit_button(
            "⚡ ANALYZE PURCHASE INTENT",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "age": age,
            "income_band": income,
            "commute_distance": distance,
            "home_charging": charging,
            "test_ride": test_ride
        }])

        model = trained_models[prediction_model]

        prediction = model.predict(customer)[0]

        st.divider()

        section(
            "Prediction Result",
            "The selected model has evaluated the customer profile."
        )

        if prediction == 1:

            st.success(
                "✓ Likely to Purchase an Electric Scooter"
            )

        else:

            st.warning(
                "Not Likely to Purchase an Electric Scooter"
            )

        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(
                customer
            )[0][1]

            st.metric(
                "Estimated Purchase Probability",
                f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

            st.caption(
                "This is the model's estimated probability, "
                "not a guarantee of customer behaviour. "
                "Probability calibration has not been evaluated."
            )

        st.caption(
            f"Prediction generated using {prediction_model}."
        )


# ==========================================
# PAGE 4: ABOUT
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">PROJECT INFORMATION</div>
        <h1>About This Case Study</h1>
        <p>Machine Learning Fundamentals · Case Study 91</p>
    </div>
    """, unsafe_allow_html=True)

    section(
        "Problem Statement",
        "Electric Scooter Purchase Intent Prediction"
    )

    st.markdown("""
    The objective is to identify the best-performing
    classification algorithm for predicting whether
    a customer will purchase an electric scooter.
    """)

    section(
        "Dataset Information",
        "Synthetic customer dataset used for training and evaluation."
    )

    info1, info2, info3 = st.columns(3)

    info1.metric("Total Records", "1,000")
    info2.metric("Input Features", "5")
    info3.metric("Target Classes", "2")

    section(
        "Algorithms Used",
        "Three supervised machine learning classification algorithms."
    )

    for name in metrics_df["Model"].tolist():
        st.markdown(
            f"""
            <div class="glass-card" style="margin-bottom:10px">
                <span style="color:#49DDF4">✦</span>
                <b>{name}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    section(
        "Evaluation Metrics",
        "Performance measurements required by the case study."
    )

    st.markdown("""
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    - Mean Cross-Validation Accuracy
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    ⚡ ELECTRIC INTELLIGENCE
    <br><br>
    Machine Learning Fundamentals · Case Study 91
    <br>
    Built with Python · Scikit-learn · Pandas · Streamlit · Plotly
</div>
""", unsafe_allow_html=True)
