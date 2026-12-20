
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Real Estate Valuation Dashboard",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("dashboard/real_estate_data.csv")

@st.cache_resource
def load_model():
    return joblib.load("dashboard/random_forest_model.pkl")

@st.cache_data
def load_results():
    comparison = pd.read_csv("dashboard/model_comparison.csv")
    importance = pd.read_csv("dashboard/feature_importance.csv")
    results = pd.read_csv("dashboard/test_results.csv")
    return comparison, importance, results

df = load_data()
model = load_model()
comparison, importance, results = load_results()

# Convert date column
df["Transaction Period"] = pd.to_datetime(
    df["Transaction Period"]
)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🏠 Real Estate Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Descriptive Analytics",
        "Predictive Analytics",
        "Prescriptive Analytics",
        "Interactive Prediction"
    ]
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("Real Estate Valuation Dashboard")

    st.write(
        "An interactive dashboard for analyzing and "
        "predicting real estate unit prices in Sindian, Taiwan."
    )

    st.info(
        "Business Objective: Support real estate agents "
        "in evaluating property characteristics and "
        "establishing more consistent pricing recommendations."
    )

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Properties", f"{len(df):,}")
    col2.metric(
        "Average Unit Price",
        f"{df['Y house price of unit area'].mean():.2f}"
    )
    col3.metric("Random Forest R²", "0.70")
    col4.metric("MAE Reduction", "52.97%")

    st.caption(
        "Price unit: 10,000 New Taiwan Dollars (NTD) per Ping. "
        "1 Ping ≈ 3.3058 m²."
    )

    st.subheader("Project Information")

    st.write("""
    - **Dataset:** UCI Real Estate Valuation Dataset
    - **Location:** Sindian District, New Taipei City, Taiwan
    - **Observation Period:** September 2012 – August 2013
    - **Total Observations:** 414 properties
    - **Target Variable:** House price of unit area
    """)

# --------------------------------------------------
# DESCRIPTIVE ANALYTICS
# --------------------------------------------------

elif page == "Descriptive Analytics":

    st.title("Descriptive Analytics")

    st.write(
        "Explore property characteristics and their "
        "relationships with unit-area prices."
    )

    # Year filter
    years = sorted(df["Transaction Year"].dropna().unique())

    selected_year = st.selectbox(
        "Select Transaction Year",
        ["All Years"] + [int(y) for y in years]
    )

    filtered_df = df.copy()

    if selected_year != "All Years":
        filtered_df = filtered_df[
            filtered_df["Transaction Year"] == selected_year
        ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Properties", len(filtered_df))

    col2.metric(
        "Average Price",
        f"{filtered_df['Y house price of unit area'].mean():.2f}"
    )

    col3.metric(
        "Median Price",
        f"{filtered_df['Y house price of unit area'].median():.2f}"
    )

    # Scatter plot
    st.subheader("Property Characteristics vs. Unit Price")

    feature_options = {
        "House Age": "X2 house age",
        "Distance to MRT": "X3 distance to the nearest MRT station",
        "Convenience Stores": "X4 number of convenience stores"
    }

    selected_feature = st.selectbox(
        "Select Property Characteristic",
        list(feature_options.keys())
    )

    fig = px.scatter(
        filtered_df,
        x=feature_options[selected_feature],
        y="Y house price of unit area",
        trendline="ols",
        labels={
            feature_options[selected_feature]: selected_feature,
            "Y house price of unit area": "Unit Area Price"
        },
        title=f"{selected_feature} vs. Unit Area Price"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.subheader("Correlation Analysis")

    correlation_columns = [
        "X2 house age",
        "X3 distance to the nearest MRT station",
        "X4 number of convenience stores",
        "X5 latitude",
        "X6 longitude",
        "Y house price of unit area"
    ]

    corr = filtered_df[correlation_columns].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Property Variables Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Monthly trends
    st.subheader("Monthly Transaction Trends")

    monthly = (
        filtered_df.groupby("Transaction Period")
        ["Y house price of unit area"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="Transaction Period",
        y="mean",
        markers=True,
        title="Average Unit Area Price Over Time",
        labels={
            "mean": "Average Unit Area Price",
            "Transaction Period": "Transaction Period"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Descriptive Findings")

    st.write("""
    - Distance to MRT has a negative correlation with unit-area price (-0.67).
    - Convenience stores have a positive correlation with unit-area price (+0.57).
    - House age has a weak negative correlation with unit-area price (-0.21).
    - The highest monthly average price was 41.56 in May 2013.
    - The lowest monthly average price was 31.06 in January 2013.
    """)

# --------------------------------------------------
# PREDICTIVE ANALYTICS
# --------------------------------------------------

elif page == "Predictive Analytics":

    st.title("Predictive Analytics")

    st.write(
        "The Random Forest Regressor predicts property "
        "unit-area prices using five property characteristics."
    )

    st.subheader("Model Configuration")

    st.write("""
    **Target Variable:** House price of unit area

    **Input Features:**
    - House age
    - Distance to nearest MRT station
    - Number of convenience stores
    - Latitude
    - Longitude

    **Train-Test Split:**
    - Training: 286 observations (September 2012 – May 2013)
    - Testing: 128 observations (June 2013 – August 2013)

    **Model:** Random Forest Regressor with 100 trees.
    """)

    st.subheader("Feature Importance")

    fig = px.bar(
        importance.sort_values("Importance", ascending=True),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Distance to MRT is the most important feature "
        "in the Random Forest model (58%). Feature importance "
        "represents the model's relative contribution, "
        "not causation."
    )

# --------------------------------------------------
# PRESCRIPTIVE ANALYTICS
# --------------------------------------------------

elif page == "Prescriptive Analytics":

    st.title("Prescriptive Analytics")

    st.write(
        "Use model predictions as an initial benchmark "
        "to support property pricing decisions."
    )

    st.subheader("Expected Model Improvement")

    baseline_mae = comparison.loc[
        comparison["Model"] == "Baseline Model", "MAE"
    ].iloc[0]

    rf_mae = comparison.loc[
        comparison["Model"] == "Random Forest", "MAE"
    ].iloc[0]

    improvement = (
        (baseline_mae - rf_mae) / baseline_mae
    ) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Baseline MAE", f"{baseline_mae:.2f}")
    col2.metric("Random Forest MAE", f"{rf_mae:.2f}")
    col3.metric("MAE Reduction", f"{improvement:.2f}%")

    st.subheader("Business Recommendations")

    st.write("""
    1. Use Random Forest predictions as an initial property pricing benchmark.
    2. Prioritize accessibility, particularly distance to MRT stations.
    3. Consider house age and geographical location during property evaluation.
    4. Validate model predictions using current market information and actual property conditions.
    """)

    st.warning(
        "The dataset contains historical transactions from "
        "2012–2013 in Sindian District. Predictions should not "
        "be used as current market prices without validation."
    )

# --------------------------------------------------
# INTERACTIVE PRICE PREDICTION
# --------------------------------------------------

elif page == "Interactive Prediction":

    st.title("Interactive Property Price Prediction")

    st.write(
        "Enter property characteristics to generate "
        "an estimated unit-area price."
    )

    st.caption(
        "Use values within the dataset's historical ranges "
        "for a more reliable demonstration."
    )

    col1, col2 = st.columns(2)

    with col1:
        house_age = st.number_input(
            "House Age (Years)",
            min_value=0.0,
            max_value=43.8,
            value=15.0
        )

        mrt_distance = st.number_input(
            "Distance to MRT (Meters)",
            min_value=23.38,
            max_value=6488.02,
            value=500.0
        )

        convenience_stores = st.number_input(
            "Number of Convenience Stores",
            min_value=0,
            max_value=10,
            value=4
        )

    with col2:
        latitude = st.number_input(
            "Latitude",
            min_value=24.93,
            max_value=25.01,
            value=24.97,
            format="%.5f"
        )

        longitude = st.number_input(
            "Longitude",
            min_value=121.47,
            max_value=121.57,
            value=121.53,
            format="%.5f"
        )

    if st.button("Predict Property Price", type="primary"):

        input_data = pd.DataFrame([{
            "X2 house age": house_age,
            "X3 distance to the nearest MRT station": mrt_distance,
            "X4 number of convenience stores": convenience_stores,
            "X5 latitude": latitude,
            "X6 longitude": longitude
        }])

        prediction = model.predict(input_data)[0]

        st.success("Prediction Generated Successfully!")

        st.metric(
            "Estimated Unit Area Price",
            f"{prediction:.2f} (10,000 NTD per Ping)"
        )

        st.write(
            "This prediction is an estimated benchmark. "
            "The final property price should be reviewed "
            "by a real estate professional."
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Source: UCI Real Estate Valuation Dataset | "
    "Historical data: Sindian District, Taiwan (2012–2013)"
)
