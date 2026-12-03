import importlib

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import model as model_module

model_module = importlib.reload(model_module)
SECTORS = model_module.SECTORS
load_water_dataset = model_module.load_water_dataset
evaluate_classifiers = model_module.evaluate_classifiers
evaluate_noisy_holdout_classifiers = model_module.evaluate_noisy_holdout_classifiers
evaluate_regressors = model_module.evaluate_regressors
project_sectors_and_demand = model_module.project_sectors_and_demand


def show_chart(fig):
    chart_text = "#F2F8F8"
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=chart_text, size=13),
        title_font=dict(color=chart_text, size=16),
        legend=dict(
            font=dict(color=chart_text, size=12),
            bgcolor="rgba(7,21,27,.8)",
        ),
        hoverlabel=dict(
            bgcolor="#12343b",
            font=dict(color=chart_text),
            bordercolor="#67cfc5",
        ),
        colorway=["#67e0cc", "#50a9d8", "#f0c36d", "#d989bb", "#9d8cf0"],
    )
    fig.update_xaxes(
        tickfont=dict(color=chart_text, size=12),
        title_font=dict(color=chart_text, size=13),
        gridcolor="rgba(145,190,195,.18)",
        zerolinecolor="rgba(145,190,195,.3)",
    )
    fig.update_yaxes(
        tickfont=dict(color=chart_text, size=12),
        title_font=dict(color=chart_text, size=13),
        gridcolor="rgba(145,190,195,.18)",
        zerolinecolor="rgba(145,190,195,.3)",
    )
    fig.update_coloraxes(colorbar_tickfont_color=chart_text, colorbar_title_font_color=chart_text)
    fig.update_annotations(font=dict(color=chart_text))
    for trace in fig.data:
        if trace.type in {"heatmap", "pie"}:
            trace.textfont = dict(color=chart_text)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


st.set_page_config(
    page_title="HydroCast | Future Water Demand",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 82% 0%, rgba(12, 118, 130, .2), transparent 34%),
        linear-gradient(145deg, #07151b 0%, #0a2028 48%, #07151b 100%);
    color: #e6f4f5;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    color: #f2fbfb !important;
}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] label {
    color: #e0eeee;
}
[data-testid="stCaptionContainer"], .stCaption {
    color: #b6cdd0 !important;
}
[data-testid="stHeader"] {
    background: rgba(7, 21, 27, .98) !important;
    color: #e6f4f5 !important;
}
[data-testid="stHeader"] button,
[data-testid="stHeader"] button svg {color: #e6f4f5 !important; fill: #e6f4f5 !important}
[data-testid="stAlert"], [role="alert"] {
    background: #15343b !important;
    border: 1px solid rgba(111, 218, 210, .28) !important;
    color: #eff9f8 !important;
}
[data-testid="stAlert"] *, [role="alert"] * {
    background-color: transparent !important;
    color: #eff9f8 !important;
}
.main .block-container {max-width: 1480px; padding: 2.2rem 3rem 3rem}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d252c 0%, #0a1c23 100%);
    border-right: 1px solid rgba(111, 218, 210, .16);
}
[data-testid="stSidebar"] {color: #e6f4f5}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #dcebed !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(20, 54, 62, .92), rgba(11, 34, 41, .96));
    border: 1px solid rgba(102, 210, 202, .2);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, .14);
}
[data-testid="stMetricLabel"] {color: #b8d5d8 !important}
[data-testid="stMetricValue"] {color: #f0ffff}
[data-testid="stMetricDelta"] {color: #74e0cb}
[data-baseweb="tab-list"] {gap: 8px; border-bottom: 1px solid rgba(133, 201, 202, .18)}
[data-baseweb="tab"] {
    background: rgba(15, 42, 49, .62);
    border-radius: 11px 11px 0 0;
    padding: 10px 15px;
    color: #d8e9ea !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(120deg, #0c777b, #135c70);
    color: #ffffff !important;
}
[data-testid="stPlotlyChart"] {
    background: rgba(11, 32, 39, .62);
    border: 1px solid rgba(111, 218, 210, .12);
    border-radius: 16px;
    padding: 8px;
}
[data-testid="stDataFrame"] {
    background: #f4f8f8;
    border: 1px solid rgba(111, 218, 210, .3);
    border-radius: 13px;
    overflow: hidden;
}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * {
    color: #c8dfe1 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
div[data-baseweb="select"] > div {
    background-color: #102a32 !important;
    color: #f0f8f8 !important;
    border-color: rgba(111, 218, 210, .24) !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
    color: #f0f8f8 !important;
    -webkit-text-fill-color: #f0f8f8 !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #102a32 !important;
    border: 1px dashed rgba(111, 218, 210, .4) !important;
}
[data-testid="stFileUploaderDropzone"] * {color: #d7edeb !important}
[data-testid="stFileUploaderDropzone"] button {
    background: #17414a !important;
    border: 1px solid rgba(111, 218, 210, .3) !important;
}
[role="listbox"], [role="option"] {
    background-color: #102a32 !important;
    color: #f0f8f8 !important;
}
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 88% 8%, rgba(120, 255, 218, .24), transparent 23%),
        linear-gradient(115deg, #0c424c 0%, #087d82 49%, #155a75 100%);
    padding: 30px 34px;
    border: 1px solid rgba(191, 255, 243, .2);
    border-radius: 22px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 22px 55px rgba(0, 0, 0, .22);
}
.hero:after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    right: 5%;
    bottom: -205px;
    border: 1px solid rgba(223, 255, 250, .28);
    border-radius: 50%;
    box-shadow: 0 0 0 22px rgba(223, 255, 250, .06), 0 0 0 46px rgba(223, 255, 250, .04);
}
.hero-kicker {
    text-transform: uppercase;
    letter-spacing: .16em;
    font-size: .73rem;
    font-weight: 700;
    color: #b6f6e8;
}
.hero h1 {font-size: 2.25rem; margin: 8px 0 0; letter-spacing: -.035em}
.hero p {font-size: 1rem; margin: 9px 0 0; color: #d7f4f1}
.section-kicker {
    color: #68d6c6;
    text-transform: uppercase;
    letter-spacing: .13em;
    font-size: .72rem;
    font-weight: 700;
}
.stButton > button, .stDownloadButton > button {
    border: 1px solid rgba(111, 218, 210, .28);
    border-radius: 10px;
    background: #123942 !important;
    color: #f0fbfa !important;
}
@media (max-width: 900px) {
    .main .block-container {padding: 1.4rem 1rem 2rem}
    .hero {padding: 24px}
    .hero h1 {font-size: 1.8rem}
}
</style>
<div class="hero">
<div class="hero-kicker">HydroCast · Water intelligence studio</div>
<h1>See the next wave coming.</h1>
<p>Explore sector demand, test future scenarios, and turn water data into a clearer plan.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="section-kicker">Your workspace</div>', unsafe_allow_html=True)
    st.header("🫧 Data source")
    uploaded = st.file_uploader("Upload your cleaned water-demand CSV", type=["csv"])
    st.caption(
        "Required columns: Year, Agriculture, Mining, Electricity, Household, "
        "Other_Sectors, Total_Abstracted."
    )
    st.divider()
    st.markdown('<div class="section-kicker">Scenario lab</div>', unsafe_allow_html=True)
    target_year = st.slider("Target year", 2025, 2045, 2029)
    scenario = st.selectbox(
        "Scenario",
        ["Balanced current (1.00×)", "Conservation push (0.85×)", "Rapid expansion (1.25×)"]
    )
    multiplier = {
        "Balanced current (1.00×)": 1.0,
        "Conservation push (0.85×)": 0.85,
        "Rapid expansion (1.25×)": 1.25,
    }[scenario]
    intensity = st.slider(
        "Scenario intensity",
        min_value=0.80,
        max_value=1.20,
        value=1.00,
        step=0.05,
        help="Fine-tune the selected scenario without changing its direction.",
    )
    multiplier *= intensity
    st.caption(f"Applied projection factor: **{multiplier:.2f}×**")
    st.caption("A planning aid, not a substitute for local water-resource assessments.")

try:
    df = load_water_dataset(uploaded)
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.info(
        "Upload the cleaned CSV using the sidebar, or place "
        "'Projecting Future Water Deamand(cleaned).csv' in the same folder as app.py."
    )
    st.stop()

try:
    class_metrics, class_details = evaluate_classifiers(df)
except ValueError as exc:
    st.error(f"Unable to evaluate classification models: {exc}")
    st.stop()
try:
    noisy_holdout_metrics = evaluate_noisy_holdout_classifiers(df)
except ValueError as exc:
    noisy_holdout_metrics = None
    noisy_holdout_error = str(exc)
else:
    noisy_holdout_error = None
reg_metrics, reg_details = evaluate_regressors(df)
projection = project_sectors_and_demand(
    df,
    2025,
    max(target_year, 2029),
    multiplier,
)
selected_row = projection.loc[projection["Year"] == target_year].iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Historical records", f"{len(df):,}")
m2.metric("Years covered", f"{int(df.Year.min())}–{int(df.Year.max())}")
m3.metric(f"Projected sector total ({target_year})", f"{selected_row['Projected_Sector_Sum']:,.2f}")
m4.metric("Predicted demand class", selected_row["Demand_Status"])
st.caption(
    f"At {target_year}, the model estimates a {selected_row['High_Demand_Prob']:.1f}% "
    f"chance of high demand under the {scenario.lower()} scenario."
)

tabs = st.tabs([
    "📊 Descriptive Analytics",
    "🔮 Future Demand Prediction",
    "🧠 Classification Models",
    "📉 Regression Models",
    "🏆 Model Comparison",
    "📁 Dataset"
])

# 1. DESCRIPTIVE ANALYTICS
with tabs[0]:
    st.header("Descriptive Analytics")
    st.caption("Explore the historical distribution, sector contribution, and relationships in the cleaned dataset.")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    default_measure = "Total_Abstracted" if "Total_Abstracted" in numeric_cols else numeric_cols[0]
    c1, c2, c3 = st.columns(3)
    with c1:
        measure = st.selectbox("Measure for distribution", numeric_cols, index=numeric_cols.index(default_measure))
    with c2:
        sector_for_compare = st.selectbox("Sector comparison", SECTORS)
    with c3:
        chart_year = st.selectbox("Year for sector mix", sorted(df["Year"].dropna().unique()), index=len(sorted(df["Year"].dropna().unique()))-1)

    left, right = st.columns(2)
    with left:
        st.subheader("Histogram")
        fig = px.histogram(df, x=measure, nbins=20, marginal="box", title=f"Distribution of {measure}")
        show_chart(fig)
    with right:
        st.subheader("Bar Chart — Average Sector Usage")
        avg = df[SECTORS].mean().rename_axis("Sector").reset_index(name="Average Usage")
        fig = px.bar(avg, x="Sector", y="Average Usage", color="Sector", title="Average Water Usage by Sector")
        show_chart(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Pie Chart — Sector Contribution")
        mix = df.loc[df["Year"] == chart_year, SECTORS].sum().rename_axis("Sector").reset_index(name="Usage")
        fig = px.pie(mix, names="Sector", values="Usage", hole=0.35, title=f"Sector mix in {int(chart_year)}")
        show_chart(fig)
    with right:
        st.subheader("Scatter Plot — Sector vs Total Abstracted")
        fig = px.scatter(
            df, x=sector_for_compare, y="Total_Abstracted", color="Year",
            hover_data=["Year"], title=f"{sector_for_compare} vs Total Abstracted"
        )
        show_chart(fig)

    st.subheader("Line Chart — Historical Sector Trends")
    annual = df.groupby("Year")[SECTORS].mean().reset_index()
    chosen = st.multiselect("Sectors to display", SECTORS, default=SECTORS)
    if chosen:
        long = annual.melt(id_vars="Year", value_vars=chosen, var_name="Sector", value_name="Average Usage")
        fig = px.line(long, x="Year", y="Average Usage", color="Sector", markers=True)
        show_chart(fig)
    st.subheader("Correlation Heatmap")
    corr = df[SECTORS + ["Total_Abstracted"]].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale=[[0, "#123449"], [0.5, "#145f70"], [1, "#21818b"]],
        aspect="auto",
    )
    show_chart(fig)

# 2. PREDICTION
with tabs[1]:
    st.header("Future demand explorer")
    st.caption("Sector projections use linear regression trends by year. Demand category and probability use the Random Forest classifier.")
    if selected_row["Demand_Status"] == "High Demand":
        st.warning(
            f"High-demand signal for {target_year}: {selected_row['High_Demand_Prob']:.1f}% "
            f"estimated probability. Explore sector-level changes before planning."
        )
    else:
        st.success(
            f"Lower-demand signal for {target_year}: {selected_row['High_Demand_Prob']:.1f}% "
            f"estimated probability of high demand."
        )
    st.write(f"**{scenario}** · Applied factor **{multiplier:.2f}×**")
    forecast_sectors = st.multiselect(
        "Choose sectors to explore",
        SECTORS,
        default=SECTORS,
        key="forecast_sectors",
    )
    if forecast_sectors:
        fig = px.line(
            projection, x="Year", y=forecast_sectors, markers=True,
            title="Projected water usage by sector"
        )
        show_chart(fig)
    else:
        st.info("Select at least one sector to draw the projection.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(projection, x="Year", y="Projected_Sector_Sum", title="Projected Total Across Sectors")
        show_chart(fig)
    with c2:
        fig = px.line(projection, x="Year", y="High_Demand_Prob", markers=True,
                      title="Random Forest High-Demand Probability (%)")
        fig.update_yaxes(range=[0, 100])
        show_chart(fig)
    st.dataframe(projection, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download projection CSV",
                       projection.to_csv(index=False).encode("utf-8"),
                       "hydrocast_demand_projection.csv", "text/csv")

# 3. CLASSIFICATION
with tabs[2]:
    st.header("Classification Model Evaluation")
    st.caption(
        "Target: High Demand when Total_Abstracted is above the dataset median. "
        "The confusion matrix, fold counts, and ROC curve use stratified five-fold "
        "validation on unique sector measurements; repeated feature rows are counted "
        "once to prevent train/validation leakage."
    )
    selected_classifier = st.selectbox("Choose classifier", list(class_details.keys()))
    result = class_details[selected_classifier]
    st.subheader(f"Confusion Matrix — {selected_classifier}")
    cm = result["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=["Actual Low", "Actual High"], columns=["Predicted Low", "Predicted High"])
    fig = px.imshow(cm_df, text_auto=True,
                    color_continuous_scale=[[0, "#123449"], [0.5, "#145f70"], [1, "#21818b"]],
                    labels=dict(x="Predicted", y="Actual", color="Count"))
    show_chart(fig)
    st.subheader("Cross-validation class counts")
    st.caption(
        f"{result['evaluation_rows']} unique sector measurements "
        f"({len(df) - result['evaluation_rows']} repeated feature rows excluded); "
        f"{result['class_counts']['Low']} Low Demand and "
        f"{result['class_counts']['High']} High Demand."
    )
    st.dataframe(result["fold_class_counts"], use_container_width=True, hide_index=True)
    st.subheader("ROC Curve")
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=result["fpr"], y=result["tpr"], mode="lines",
                                 name=f"AUC = {result['auc']:.3f}"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No-skill baseline",
                                 line=dict(dash="dash")))
    roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
                          title=f"ROC Curve — {selected_classifier}")
    show_chart(roc_fig)
    st.subheader("Classification metrics")
    st.caption(
        "Colab-style 70/30 holdout results with Gaussian noise added to training "
        "and test features. These perturbed-input scores are separate from the "
        "cross-validation charts above."
    )
    if noisy_holdout_error:
        st.error(f"Unable to run the noisy-input robustness test: {noisy_holdout_error}")
    else:
        st.dataframe(noisy_holdout_metrics, use_container_width=True, hide_index=True)

# 4. REGRESSION
with tabs[3]:
    st.header("Regression Model Evaluation")
    st.caption("Target: predict Total_Abstracted using the five sector measurements.")
    selected_regressor = st.selectbox("Choose regression algorithm", list(reg_details.keys()))
    result = reg_details[selected_regressor]
    actual = result["actual"]
    predicted = result["predicted"]
    fig = px.scatter(x=actual, y=predicted, labels={"x": "Actual Total Abstracted", "y": "Predicted Total Abstracted"},
                     title=f"Actual vs Predicted — {selected_regressor}")
    lo = float(min(np.min(actual), np.min(predicted)))
    hi = float(max(np.max(actual), np.max(predicted)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal prediction", line=dict(dash="dash")))
    show_chart(fig)
    st.dataframe(reg_metrics, use_container_width=True, hide_index=True)

# 5. COMPARISON
with tabs[4]:
    st.header("Model Comparison Tables")
    st.subheader("Four Classification Algorithms")
    st.dataframe(class_metrics.sort_values("F1-Score (%)", ascending=False),
                 use_container_width=True, hide_index=True)
    best_cls = class_metrics.sort_values("F1-Score (%)", ascending=False).iloc[0]
    st.success(f"Highest F1-score in this run: {best_cls['Model']} ({best_cls['F1-Score (%)']:.2f}%).")
    st.subheader("Colab-style noisy-input robustness test")
    st.caption(
        "This separate 70/30 stratified holdout reproduces the notebook's settings. "
        "Gaussian noise is added to both training and test features, so these scores "
        "measure performance on perturbed inputs and are not directly comparable to "
        "the leak-aware cross-validation results above."
    )
    if noisy_holdout_error:
        st.error(f"Unable to run the noisy-input robustness test: {noisy_holdout_error}")
    else:
        st.dataframe(noisy_holdout_metrics, use_container_width=True, hide_index=True)
    st.subheader("Four Regression Algorithms")
    st.dataframe(reg_metrics.sort_values("RMSE"),
                 use_container_width=True, hide_index=True)
    best_reg = reg_metrics.sort_values("RMSE").iloc[0]
    st.success(f"Lowest RMSE in this run: {best_reg['Model']} ({best_reg['RMSE']:,.2f}).")
    st.download_button("⬇️ Download classification comparison",
                       class_metrics.to_csv(index=False).encode("utf-8"),
                       "classification_model_comparison.csv", "text/csv")
    if noisy_holdout_metrics is not None:
        st.download_button(
            "⬇️ Download noisy-input robustness results",
            noisy_holdout_metrics.to_csv(index=False).encode("utf-8"),
            "noisy_input_robustness_results.csv",
            "text/csv",
        )
    st.download_button("⬇️ Download regression comparison",
                       reg_metrics.to_csv(index=False).encode("utf-8"),
                       "regression_model_comparison.csv", "text/csv")

# 6. DATASET
with tabs[5]:
    st.header("Cleaned Historical Dataset")
    st.write("Preview")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.write("Descriptive statistics")
    st.dataframe(df.describe().T, use_container_width=True)
    st.download_button("⬇️ Download loaded dataset",
                       df.to_csv(index=False).encode("utf-8"),
                       "hydrocast_cleaned_dataset.csv", "text/csv")
