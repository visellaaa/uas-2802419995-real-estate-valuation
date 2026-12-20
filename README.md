# Real Estate Valuation: Business Analytics and Machine Learning

## 1. Project Information

| Information | Details |
|---|---|
| Student Name | Evlyne Visella Gunawan |
| Student ID (NIM) | 2802419995 |
| Class | LA18 |
| Course | Business Analytics |
| Project Title | Predicting Real Estate Unit Prices Using Machine Learning: A Business Analytics Approach |

## 2. Project Overview

This project applies Business Analytics and Machine Learning techniques to analyze and predict real estate unit prices using historical property transaction data from Sindian District, New Taipei City, Taiwan.

The main objective is to understand how property characteristics, accessibility, and geographical location relate to property prices and to develop a predictive model that can support more consistent property valuation decisions.

The project follows three Business Analytics approaches: descriptive analytics to identify patterns and relationships in the dataset, predictive analytics to estimate property unit prices using machine learning, and prescriptive analytics to translate analytical results into practical recommendations for real estate valuation.

A Streamlit dashboard is also developed to present analytical findings and allow users to generate interactive property price predictions.

## 3. Dataset Information

**Dataset:** Real Estate Valuation Data Set

**Source:** UCI Machine Learning Repository

**Dataset URL:** https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set

**Original Creator:** I-Cheng Yeh

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

**Dataset Characteristics:**
- 414 observations
- 6 input features
- 1 target variable
- Regression problem
- Historical real estate transactions from Sindian District, New Taipei City, Taiwan (2012–2013)

### Variables

| Variable | Description |
|---|---|
| X1 | Transaction Date |
| X2 | House Age (years) |
| X3 | Distance to the Nearest MRT Station (meters) |
| X4 | Number of Nearby Convenience Stores |
| X5 | Latitude |
| X6 | Longitude |
| Y | House Price of Unit Area (10,000 New Taiwan Dollars per Ping) |

The original dataset was obtained from the UCI Machine Learning Repository. It is real public data, not synthetic or artificially generated data.

**Dataset Citation:**

Yeh, I. (2018). *Real Estate Valuation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J30W.

## 4. Business Problem and Key Questions

The project considers a real estate agency or property valuation team that needs a more consistent approach to estimating property prices.

The main business problem is the difficulty of establishing property prices consistently when properties have different characteristics, accessibility levels, and geographical locations.

### Descriptive Analytics
How do property characteristics, such as house age, distance to the nearest MRT station, and the number of nearby convenience stores, relate to property unit prices?

### Predictive Analytics
How accurately can property unit prices be predicted using building characteristics, accessibility, and geographical location?

### Prescriptive Analytics
How can real estate agents use predicted property unit prices to establish more consistent property pricing recommendations?

## 5. Methodology

The project follows the Business Analytics process:

1. **Business Understanding:** Identify the real estate valuation problem, stakeholders, and analytical objectives.
2. **Data Collection:** Obtain the historical real estate dataset from the UCI Machine Learning Repository.
3. **Data Preprocessing:** Inspect data quality, check missing values and duplicates, identify potential outliers, and transform transaction dates into interpretable time variables.
4. **Descriptive Analytics:** Perform statistical analysis, correlation analysis, and data visualization to identify patterns and relationships.
5. **Predictive Analytics:** Develop and evaluate a Random Forest Regression model against a baseline model.
6. **Prescriptive Analytics:** Translate model results into practical property pricing recommendations.
7. **Dashboard Development:** Build an interactive Streamlit dashboard to communicate findings and generate property price predictions.

### Predictive Model

The project uses Random Forest Regression to predict the target variable, `Y house price of unit area`.

The model uses the following input features:
- House Age
- Distance to the Nearest MRT Station
- Number of Convenience Stores
- Latitude
- Longitude

A time-based train-test split is applied to evaluate the model using historical transaction periods.

## 6. Key Results

### Model Performance

| Evaluation Metric | Baseline Model | Random Forest |
|---|---:|---:|
| MAE | 10.86 | 5.11 |
| RMSE | 13.24 | 7.26 |
| R² | -0.00 | 0.70 |

The Random Forest model achieved an R² score of 0.70 and reduced Mean Absolute Error by approximately 52.97% compared with the baseline model.

### Feature Importance

The most influential features in the Random Forest model were:
1. Distance to the Nearest MRT Station: 58%
2. House Age: 19%
3. Latitude: 12%
4. Longitude: 9%
5. Number of Convenience Stores: 2%

These values represent the model's relative feature importance, not proof of causal relationships.

### Business Implications

The predictive model can serve as an initial property pricing benchmark for real estate agents. Agents can use the estimated prices as supporting information when evaluating properties, while still considering current market conditions and other property-specific factors.

## 7. Interactive Dashboard

The project includes an interactive dashboard developed using Streamlit.

**Public Dashboard:** [OPEN REAL ESTATE VALUATION DASHBOARD] https://visellaaa-uas-2802419995-real-estate-valuat-dashboardapp-jmqej0.streamlit.app/

The dashboard consists of five main sections:

1. **Overview:** Displays the project's key metrics and model performance.
2. **Descriptive Analytics:** Presents statistical summaries, correlation analysis, and transaction trends.
3. **Predictive Analytics:** Displays model evaluation results and feature importance.
4. **Prescriptive Analytics:** Presents model comparisons and business recommendations.
5. **Interactive Prediction:** Allows users to enter property characteristics and generate estimated unit prices. 

The dashboard is hosted on Streamlit Community Cloud, allowing users to access it directly through a web browser without installing additional software.

## 8. Repository Structure

```text
uas-2802419995-real-estate-valuation/
│
├── README.md
├── requirements.txt
│
├── report/
│   └── Report_2802419995_Name.pdf
│
├── notebook/
│   └── 2802419995_analysis.ipynb
│
├── dashboard/
│   ├── app.py
│   ├── real_estate_data.csv
│   ├── random_forest_model.pkl
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── test_results.csv
│   └── screenshots/
│
├── data/
│   ├── raw/
│   │   └── real_estate_raw.xlsx
│   └── processed/
│       └── real_estate_processed.csv
│
└── pipeline/
    └── data_pipeline.png
```

## 9. How to Run the Notebook

The analysis notebook can be opened and executed using Google Colab.

**Steps:**

1. Open the `.ipynb` file from the `notebook/` directory.
2. Download the notebook or open it directly in Google Colab.
3. Upload the required raw dataset if prompted.
4. Install the required Python libraries if they are not already available.
5. Run the notebook cells sequentially to reproduce the data preprocessing, descriptive analytics, predictive modeling, and evaluation results.

Required libraries include:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

## 10. Limitations

This analysis uses 414 historical observations from a single district in New Taipei City, Taiwan, covering transactions from 2012 to 2013.

Therefore, the findings may not represent current real estate market conditions or other geographical locations. The predictive model should be considered a supporting valuation tool rather than a replacement for professional property appraisal.

## 11. Use of AI Tools

AI tools were used as supporting resources during the project to assist with understanding analytical concepts, troubleshooting Python code, improving documentation, and refining the presentation of analytical findings.

The dataset processing, analytical implementation, model evaluation, interpretation of results, and final project decisions were reviewed by the student.

## 12. References

Yeh, I. (2018). *Real Estate Valuation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J30W.

UCI Machine Learning Repository. (2018). *Real Estate Valuation*. https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set.
