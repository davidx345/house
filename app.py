import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from prophet import Prophet
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏠 House Price Prediction Analysis")
st.markdown("""
This application implements a comprehensive house price prediction system using multiple machine learning algorithms.
Based on the analysis guidelines, each algorithm is applied with data handling appropriate to its characteristics.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a page:", ["Home", "Model Evaluation", "Visualizations", "Analysis Details"])

@st.cache_data
def load_and_prepare_data():
    """Load and prepare the housing dataset"""
    housing = fetch_openml(name="house_prices", as_frame=True)
    df = housing.frame
    
    features = ['GrLivArea', 'BedroomAbvGr', 'YearBuilt', 'MoSold', 'YrSold']
    target = 'SalePrice'
    
    df = df[features + [target]].dropna()
    
    df['ds'] = pd.to_datetime(df['YrSold'].astype(str) + '-' + df['MoSold'].astype(str) + '-01')
    df['y'] = df[target]
    
    return df, features, target

@st.cache_resource
def train_models(df, features, target):
    """Train all models and return predictions"""
    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling for distance-based models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Linear Regression (uses scaling)
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    
    # SVR (uses scaling)
    svr = SVR(kernel='rbf')
    svr.fit(X_train_scaled, y_train)
    y_pred_svr = svr.predict(X_test_scaled)
    
    # Random Forest (tree-based, no scaling needed)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    
    # Prophet (time-series with regressors)
    prophet_df = df.loc[X_train.index][['ds', 'y', 'GrLivArea', 'BedroomAbvGr', 'YearBuilt']]
    prophet_df = prophet_df.sort_values('ds')
    
    m = Prophet()
    m.add_regressor('GrLivArea')
    m.add_regressor('BedroomAbvGr')
    m.add_regressor('YearBuilt')
    m.fit(prophet_df)
    
    test_prophet_df = df.loc[X_test.index][['ds', 'GrLivArea', 'BedroomAbvGr', 'YearBuilt']]
    forecast = m.predict(test_prophet_df)
    y_pred_prophet = forecast['yhat'].values
    
    models = {
        "Linear Regression": y_pred_lr,
        "Random Forest": y_pred_rf,
        "SVR": y_pred_svr,
        "Prophet": y_pred_prophet
    }
    
    return models, y_test

def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, r2

def bin_prices(prices):
    """Convert continuous prices to binary categories"""
    median_price = prices.median()
    return np.where(prices > median_price, 'High Price', 'Low Price')

# Load data
df, features, target = load_and_prepare_data()
models, y_test = train_models(df, features, target)

# Page routing
if page == "Home":
    st.markdown("## Welcome to House Price Prediction")
    st.markdown("""
    This application demonstrates house price prediction using four different machine learning algorithms:
    
    1. **Linear Regression**: A distance-based model that requires scaled features to perform well
    2. **Support Vector Regression (SVR)**: Another distance-based model that benefits from feature scaling
    3. **Random Forest**: A tree-based ensemble model that's robust to unscaled data
    4. **Prophet**: A time-series forecasting library used with house features as regressors
    
    Navigate through the pages to explore model evaluation metrics and visualizations.
    """)
    
    st.info("💡 **Tip**: All predictions are evaluated on a held-out test set (20% of data)")

elif page == "Model Evaluation":
    st.header("Model Evaluation Metrics")
    st.markdown("""
    The following metrics are used to evaluate model performance:
    - **MAE (Mean Absolute Error)**: Average dollar amount prediction is off by
    - **MSE (Mean Squared Error)**: Penalizes large errors more heavily
    - **R² (R-squared)**: Percentage of variance explained by the model (0-1 scale)
    """)
    
    # Calculate and display metrics
    metrics_data = []
    for model_name, predictions in models.items():
        mae, mse, r2 = calculate_metrics(y_test, predictions)
        metrics_data.append({
            "Model": model_name,
            "MAE ($)": f"{mae:,.2f}",
            "MSE": f"{mse:,.2f}",
            "R² Score": f"{r2:.4f}"
        })
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(metrics_df, use_container_width=True)
    
    # Highlight best performers
    col1, col2, col3, col4 = st.columns(4)
    
    mae_scores = {name: mean_absolute_error(y_test, pred) for name, pred in models.items()}
    best_mae = min(mae_scores, key=mae_scores.get)
    
    r2_scores = {name: r2_score(y_test, pred) for name, pred in models.items()}
    best_r2 = max(r2_scores, key=r2_scores.get)
    
    with col1:
        st.metric("Best MAE Model", best_mae, f"${mae_scores[best_mae]:,.0f}")
    
    with col4:
        st.metric("Best R² Model", best_r2, f"{r2_scores[best_r2]:.4f}")

elif page == "Visualizations":
    st.header("Model Performance Visualizations")
    
    # Scatter plots for all models
    st.subheader("Actual vs Predicted Prices")
    st.markdown("The red dashed line represents perfect predictions. Points closer to the line indicate better performance.")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Actual vs Predicted Prices by Model', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    for i, (name, pred) in enumerate(models.items()):
        axes[i].scatter(y_test, pred, alpha=0.5, s=20)
        axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[i].set_xlabel('Actual Price ($)', fontsize=10)
        axes[i].set_ylabel('Predicted Price ($)', fontsize=10)
        axes[i].set_title(f'{name}', fontsize=11, fontweight='bold')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Confusion Matrix for Random Forest
    st.subheader("Confusion Matrix - Random Forest (Binned Prices)")
    st.markdown("""
    Since confusion matrices are designed for classification tasks, we convert continuous prices 
    into binary categories (High Price vs Low Price) based on the median price. This shows how well 
    the model distinguishes between expensive and affordable properties.
    """)
    
    y_test_binned = bin_prices(y_test)
    y_pred_rf_binned = bin_prices(pd.Series(models["Random Forest"]))
    
    cm = confusion_matrix(y_test_binned, y_pred_rf_binned, labels=['Low Price', 'High Price'])
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'],
                cbar_kws={'label': 'Count'}, ax=ax)
    ax.set_title('Random Forest - Binned Price Predictions', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Category', fontsize=11)
    ax.set_ylabel('Actual Category', fontsize=11)
    
    plt.tight_layout()
    st.pyplot(fig)

elif page == "Analysis Details":
    st.header("Algorithm Analysis & Data Handling Strategy")
    
    st.subheader("1️⃣ Algorithm Selection and Data Handling")
    st.markdown("""
    **Linear Regression & SVR**: These algorithms rely on mathematical distances. 
    If features are not scaled (e.g., YearBuilt is ~2000 while Bedrooms is ~3), the model will perform poorly. 
    We applied StandardScaler to the input data for these two models to ensure convergence and accuracy.
    
    **Random Forest**: As a tree-based ensemble, Random Forest splits data based on values rather than distances. 
    It is robust to unscaled data, so we fed it the raw feature set to preserve interpretability.
    
    **Prophet**: This is primarily a time-series forecasting library. To use it for house price prediction effectively, 
    we treated the sale date (MoSold + YrSold) as the time axis ('ds') and added the house features 
    (GrLivArea, BedroomAbvGr) as "regressors." This allows Prophet to predict price based on both the market 
    trend over time and the specific characteristics of the house.
    """)
    
    st.subheader("2️⃣ Evaluation Metrics")
    st.markdown("""
    **Mean Absolute Error (MAE)**: Represents the average dollar amount our prediction is off by. 
    It is easy to interpret (e.g., "We are off by usually $20,000").
    
    **Mean Squared Error (MSE)**: Penalizes large errors more heavily than small ones. 
    This is useful for identifying if a model is making occasional catastrophic predictions.
    
    **R-squared (R²)**: Indicates how well the model fits the variance of the data. 
    A score of 1.0 is perfect; Random Forest typically scores highest here (often >0.85) 
    as it captures non-linear relationships better than Linear Regression.
    """)
    
    st.subheader("3️⃣ Visualization Strategy")
    st.markdown("""
    **Scatter Plots**: The standard visualization for regression. The red dashed line represents perfect prediction. 
    Points closer to this line indicate better performance.
    
    **Confusion Matrix**: Confusion matrices are strictly for classification tasks, not regression. 
    To satisfy the requirement of visualizing a confusion matrix for house prices, we converted the continuous 
    prices into binary categories ("High Price" vs "Low Price") based on the median. 
    This allows us to see how well the model distinguishes between expensive and affordable properties.
    """)
    
    st.divider()
    
    st.subheader("📊 Features Used in This Analysis")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Input Features:**")
        for feat in features:
            st.write(f"- {feat}")
    with col2:
        st.write("**Target Variable:**")
        st.write(f"- {target}")

# Footer
st.divider()
st.markdown("""
---
*House Price Prediction Analysis | Built with Streamlit*
""")
