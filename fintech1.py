
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# --------------------------------------------------
# 1. STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FinTech Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FinTech Savings Account Dormancy and Customer Churn Prediction")
st.markdown("""
This dashboard analyzes customer churn using three Machine Learning models:
- Logistic Regression
- Random Forest Classification
- Extra Trees Classification
""")

# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------


# --------------------------------------------------
# 2. MYSQL DATABASE CONNECTION AND DATA LOADING
# --------------------------------------------------

@st.cache_data(ttl=600)
def load_data_from_mysql(
    table_name: str = "fintech_data"
) -> pd.DataFrame:

    db_url = "mysql+pymysql://root:@localhost:3306/fintech_db"

    conn = st.connection(
        "mysql",
        type="sql",
        url=db_url
    )

    df = conn.query(
        f"SELECT * FROM {table_name};",
        ttl=600
    )

    return df


# Load data from MySQL database
df = load_data_from_mysql("fintech_data")

st.success("Successfully connected to MySQL database!")

# Display data overview
st.subheader("MySQL Data Overview")

st.write("Database: fintech_db")
st.write("Table: fintech_data")
st.write("Dataset Shape:", df.shape)

st.dataframe(
    df.head(100),
    use_container_width=True
)

# Target column
TARGET = "churn_90d"

# Check target column
if TARGET not in df.columns:
    st.error(f"Target column '{TARGET}' not found.")
    st.stop()

# Remove missing target values
df = df.dropna(subset=[TARGET]).copy()

# Convert target column to integer
df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(subset=[TARGET])

df[TARGET] = df[TARGET].astype(int)

# Validate target
if not set(df[TARGET].unique()).issubset({0, 1}):
    st.error("Target column must contain only 0 and 1.")
    st.stop()

if df[TARGET].nunique() != 2:
    st.error("Both churn and non-churn classes must be present.")
    st.stop()




uploaded_file = st.sidebar.file_uploader(
    "Upload FinTech Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("fintech_savings_dormancy.csv")
    except FileNotFoundError:
        st.warning("Please upload fintech_savings_dormancy.csv")
        st.stop()


# --------------------------------------------------
# 3. DATA OVERVIEW
# --------------------------------------------------

st.header("1. Data Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Total Features", len(df.columns) - 1)
col3.metric("Churned Customers", int((df[TARGET] == 1).sum()))
col4.metric(
    "Overall Churn Rate",
    f"{df[TARGET].mean() * 100:.2f}%"
)

with st.expander("View Dataset"):
    st.dataframe(df.head(100), use_container_width=True)

with st.expander("Missing Values"):
    missing_values = df.isnull().sum().reset_index()
    missing_values.columns = ["Column", "Missing Values"]
    st.dataframe(missing_values, use_container_width=True)

# --------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

st.header("2. Exploratory Data Analysis")

# Churn Distribution
churn_counts = df[TARGET].value_counts().sort_index()

churn_distribution = pd.DataFrame({
    "Customer Status": ["Non-Churn", "Churn"],
    "Customers": [
        churn_counts.get(0, 0),
        churn_counts.get(1, 0)
    ]
})

fig_churn = px.pie(
    churn_distribution,
    names="Customer Status",
    values="Customers",
    title="Customer Churn Distribution",
    hole=0.4
)

st.plotly_chart(fig_churn, use_container_width=True)

# Numeric columns
numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

numeric_cols = [
    col for col in numeric_cols
    if col not in [TARGET, "customer_id"]
]

# Numerical feature distribution
if numeric_cols:

    selected_numeric = st.selectbox(
        "Select Numerical Feature",
        numeric_cols
    )

    fig_hist = px.histogram(
        df,
        x=selected_numeric,
        color=TARGET,
        barmode="overlay",
        title=f"Distribution of {selected_numeric}"
    )

    st.plotly_chart(fig_hist, use_container_width=True)

# Churn by categorical feature
categorical_cols_eda = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if categorical_cols_eda:

    selected_category = st.selectbox(
        "Select Categorical Feature",
        categorical_cols_eda
    )

    churn_by_category = (
        df.groupby(selected_category, dropna=False)[TARGET]
        .mean()
        .reset_index()
    )

    churn_by_category["Churn Rate (%)"] = (
        churn_by_category[TARGET] * 100
    )

    fig_category = px.bar(
        churn_by_category,
        x=selected_category,
        y="Churn Rate (%)",
        title=f"Churn Rate by {selected_category}",
        color="Churn Rate (%)"
    )

    st.plotly_chart(fig_category, use_container_width=True)

# --------------------------------------------------
# 5. FEATURE ENGINEERING
# --------------------------------------------------

st.header("3. Feature Engineering")

# Remove customer ID and target from input features
drop_cols = [TARGET]

if "customer_id" in df.columns:
    drop_cols.append("customer_id")

X = df.drop(columns=drop_cols)
y = df[TARGET]

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

st.write("Numerical Features:", numerical_cols)
st.write("Categorical Features:", categorical_cols)

# --------------------------------------------------
# 6. TRAIN TEST SPLIT
# --------------------------------------------------

st.header("4. Train-Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

st.success("Dataset split into 80% training and 20% testing.")

# --------------------------------------------------
# 7. MODEL DEVELOPMENT
# --------------------------------------------------

st.header("5. Model Development")

# Logistic Regression
lr_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Random Forest Classification
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Extra Trees Classification
et_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", ExtraTreesClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

models = {
    "Logistic Regression": lr_pipeline,
    "Random Forest Classification": rf_pipeline,
    "Extra Trees Classification": et_pipeline
}

# --------------------------------------------------
# 8. MODEL TRAINING
# --------------------------------------------------

st.header("6. Model Training")

if st.button("🚀 Train All Models"):

    results = []
    model_predictions = {}

    progress_bar = st.progress(0)

    for i, (model_name, model) in enumerate(models.items()):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        roc_auc = roc_auc_score(y_test, y_prob)

        pr_auc = average_precision_score(
            y_test, y_prob
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })

        model_predictions[model_name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob
        }

        progress_bar.progress((i + 1) / len(models))

    evaluation_df = pd.DataFrame(results)

    # Rank based on PR-AUC
    evaluation_df = evaluation_df.sort_values(
        by="PR-AUC",
        ascending=False
    ).reset_index(drop=True)

    best_model_name = evaluation_df.iloc[0]["Model"]

    best_model = model_predictions[
        best_model_name
    ]["model"]

    best_pred = model_predictions[
        best_model_name
    ]["y_pred"]

    best_prob = model_predictions[
        best_model_name
    ]["y_prob"]

    # Save results in session state
    st.session_state["evaluation_df"] = evaluation_df
    st.session_state["model_predictions"] = model_predictions
    st.session_state["best_model_name"] = best_model_name
    st.session_state["best_model"] = best_model
    st.session_state["best_pred"] = best_pred
    st.session_state["best_prob"] = best_prob
    st.session_state["X_test"] = X_test
    st.session_state["y_test"] = y_test

    st.success("All three models trained successfully!")

# --------------------------------------------------
# 9. MODEL EVALUATION MATRIX
# --------------------------------------------------

if "evaluation_df" in st.session_state:

    st.header("7. Model Evaluation Matrix")

    evaluation_df = st.session_state["evaluation_df"]

    st.dataframe(
        evaluation_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "PR-AUC": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader("Evaluation Metrics Comparison")

    metrics_to_plot = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "PR-AUC"
    ]

    metric_df = evaluation_df.melt(
        id_vars="Model",
        value_vars=metrics_to_plot,
        var_name="Metric",
        value_name="Score"
    )

    fig_metrics = px.bar(
        metric_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Comparison of Machine Learning Models",
        text_auto=".3f"
    )

    fig_metrics.update_layout(
        yaxis_range=[0, 1],
        xaxis_title="Evaluation Metrics",
        yaxis_title="Score"
    )

    st.plotly_chart(fig_metrics, use_container_width=True)

    # Best Model
    best_model_name = st.session_state["best_model_name"]

    st.subheader("🏆 Best Model")

    st.success(
        f"Best Model Based on PR-AUC: {best_model_name}"
    )

    st.write(
        "PR-AUC is used for ranking because churn prediction "
        "often involves an imbalanced target."
    )

# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

if "best_pred" in st.session_state:

    st.header("8. Confusion Matrix")

    y_test = st.session_state["y_test"]
    best_pred = st.session_state["best_pred"]

    cm = confusion_matrix(
        y_test,
        best_pred,
        labels=[0, 1]
    )

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Customers"
        },
        x=["Non-Churn (0)", "Churn (1)"],
        y=["Non-Churn (0)", "Churn (1)"],
        title="Best Model Confusion Matrix",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.write("""
    - True Negative: Correctly predicted non-churn customers.
    - True Positive: Correctly predicted churn customers.
    - False Positive: Predicted churn, but customer did not churn.
    - False Negative: Churned customer incorrectly predicted as non-churn.
    """)

# --------------------------------------------------
# 11. ROC CURVE
# --------------------------------------------------

if "model_predictions" in st.session_state:

    st.header("9. ROC Curve Comparison")

    model_predictions = st.session_state[
        "model_predictions"
    ]

    y_test = st.session_state["y_test"]

    fig_roc = go.Figure()

    for model_name, prediction_data in model_predictions.items():

        y_prob = prediction_data["y_prob"]

        fpr, tpr, thresholds = roc_curve(
            y_test,
            y_prob
        )

        auc_score = roc_auc_score(
            y_test,
            y_prob
        )

        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model_name} (AUC={auc_score:.3f})"
            )
        )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(dash="dash")
        )
    )

    fig_roc.update_layout(
        title="ROC Curve - Model Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig_roc, use_container_width=True)

# --------------------------------------------------
# 12. PRECISION-RECALL CURVE
# --------------------------------------------------

if "model_predictions" in st.session_state:

    st.header("10. Precision-Recall Curve Comparison")

    model_predictions = st.session_state[
        "model_predictions"
    ]

    y_test = st.session_state["y_test"]

    fig_pr = go.Figure()

    for model_name, prediction_data in model_predictions.items():

        y_prob = prediction_data["y_prob"]

        precision_values, recall_values, thresholds = (
            precision_recall_curve(y_test, y_prob)
        )

        ap_score = average_precision_score(
            y_test,
            y_prob
        )

        fig_pr.add_trace(
            go.Scatter(
                x=recall_values,
                y=precision_values,
                mode="lines",
                name=f"{model_name} (AP={ap_score:.3f})"
            )
        )

    fig_pr.update_layout(
        title="Precision-Recall Curve - Model Comparison",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig_pr, use_container_width=True)

# --------------------------------------------------
# 13. FEATURE IMPORTANCE
# --------------------------------------------------

if "best_model" in st.session_state:

    st.header("11. Major Factors Associated with Customer Churn")

    best_model = st.session_state["best_model"]

    fitted_preprocessor = best_model.named_steps[
        "preprocessing"
    ]

    fitted_classifier = best_model.named_steps["model"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    # Logistic Regression coefficients
    if isinstance(fitted_classifier, LogisticRegression):

        importance_values = fitted_classifier.coef_[0]

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance_df["Absolute Importance"] = (
            importance_df["Importance"].abs()
        )

        importance_df = importance_df.sort_values(
            by="Absolute Importance",
            ascending=False
        ).head(15)

        fig_importance = px.bar(
            importance_df.sort_values(
                "Absolute Importance"
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            title="Top Churn-Associated Factors (Logistic Regression)"
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

        st.write("""
        Positive coefficients are associated with higher churn odds,
        while negative coefficients are associated with lower churn odds,
        holding the other model features constant.
        """)

    # Random Forest / Extra Trees feature importance
    else:

        importance_values = fitted_classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        fig_importance = px.bar(
            importance_df.sort_values(
                "Importance"
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Churn Prediction Features"
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

        st.write("""
        Higher feature importance indicates that a feature contributed
        more to the model's predictions. It does not prove causation
        or indicate whether the feature increases or decreases churn.
        """)

    st.dataframe(
        importance_df,
        use_container_width=True
    )

# --------------------------------------------------
# 14. CUSTOMER RISK LEVELS
# --------------------------------------------------

if "best_prob" in st.session_state:

    st.header("12. Customer Churn Risk Analysis")

    X_test = st.session_state["X_test"]

    best_prob = st.session_state["best_prob"]

    risk_df = df.loc[X_test.index].copy()

    risk_df["Churn Probability"] = best_prob

    # Illustrative risk categories
    risk_df["Risk Level"] = pd.cut(
        risk_df["Churn Probability"],
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    risk_counts = (
        risk_df["Risk Level"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
        .reset_index()
    )

    risk_counts.columns = [
        "Risk Level",
        "Customers"
    ]

    fig_risk = px.bar(
        risk_counts,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        title="Customer Distribution by Churn Risk"
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )

    # High-risk customers
    high_risk_customers = risk_df[
        risk_df["Risk Level"] == "High Risk"
    ].sort_values(
        by="Churn Probability",
        ascending=False
    )

    st.subheader("High-Risk Customers")

    display_cols = []

    if "customer_id" in high_risk_customers.columns:
        display_cols.append("customer_id")

    display_cols += [
        "Churn Probability",
        "Risk Level"
    ]

    st.dataframe(
        high_risk_customers[display_cols].head(100),
        use_container_width=True
    )

    st.download_button(
        label="Download High-Risk Customers CSV",
        data=high_risk_customers.to_csv(index=False),
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 15. BUSINESS INSIGHTS AND RECOMMENDATIONS
# --------------------------------------------------

st.header("13. Business Insights and Recommendations")

st.subheader("A. Identify Major Factors Associated with Churn")

if "importance_df" in locals():

    top_features = importance_df["Feature"].head(5).tolist()

    st.write("Top factors identified by the selected model:")

    for feature in top_features:
        st.write(f"- {feature}")

    st.info("""
    Business teams should investigate these factors further
    to understand which customer behaviors are associated
    with churn.
    """)

st.subheader("B. Customer Groups Requiring Immediate Attention")

if "risk_df" in locals():

    high_risk_count = (
        risk_df["Risk Level"] == "High Risk"
    ).sum()

    medium_risk_count = (
        risk_df["Risk Level"] == "Medium Risk"
    ).sum()

    col1, col2 = st.columns(2)

    col1.metric(
        "High-Risk Customers",
        int(high_risk_count)
    )

    col2.metric(
        "Medium-Risk Customers",
        int(medium_risk_count)
    )

    st.write("""
    - High-risk customers: Prioritize personalized support and retention.
    - Medium-risk customers: Increase engagement and monitor activity.
    - Low-risk customers: Maintain regular communication and loyalty programs.
    """)

st.subheader("C. Personalized Retention Strategies")

retention_data = pd.DataFrame({
    "Risk Level": [
        "High Risk",
        "Medium Risk",
        "Low Risk"
    ],
    "Retention Strategy": [
        "Personalized support, relevant savings benefits, and account review",
        "Savings goal reminders, educational campaigns, and engagement offers",
        "Loyalty rewards, positive account updates, and regular engagement"
    ]
})

st.dataframe(
    retention_data,
    use_container_width=True
)

st.subheader("D. Customer Engagement Campaigns")

campaign_data = pd.DataFrame({
    "Risk Level": [
        "High Risk",
        "Medium Risk",
        "Low Risk"
    ],
    "Campaign": [
        "Personalized retention outreach",
        "Savings habit and engagement campaign",
        "Customer loyalty campaign"
    ],
    "Channel": [
        "Customer support / app notification",
        "Email / app notification",
        "App notification / email"
    ]
})

st.dataframe(
    campaign_data,
    use_container_width=True
)

st.subheader("E. Actionable Business Recommendations")

st.markdown("""
1. **Improve Customer Engagement**
   - Encourage regular app login and savings account usage.
   - Send useful, personalized reminders.

2. **Reduce Customer Dormancy**
   - Identify customers with long periods since their last login.
   - Offer relevant support to customers showing reduced activity.

3. **Improve Customer Experience**
   - Monitor failed payments and customer support tickets.
   - Resolve account-related issues quickly.

4. **Personalize Retention Strategies**
   - Use customer risk levels to prioritize outreach.
   - Design campaigns relevant to each customer's needs.

5. **Monitor Churn Performance**
   - Track churn rate monthly.
   - Evaluate retention campaigns using measurable outcomes.
   - Reassess model performance periodically.

6. **Responsible Customer Targeting**
   - Use predictions as decision-support signals, not as proof that a customer will churn.
   - Protect customer information and avoid unfair treatment.
""")

st.success("FinTech Customer Churn Analysis Dashboard Completed!")
