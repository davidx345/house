# House Price Prediction Web Application

A comprehensive house price prediction system built with Streamlit that implements multiple machine learning algorithms including Linear Regression, Support Vector Regression (SVR), Random Forest, and Prophet time-series forecasting.

## Features

- **Multi-Algorithm Comparison**: Linear Regression, SVR, Random Forest, and Prophet
- **Interactive Dashboard**: Navigate between model evaluation, visualizations, and analysis details
- **Comprehensive Metrics**: MAE, MSE, and R² scores for model evaluation
- **Data-Specific Handling**: 
  - Scaled features for distance-based models (Linear Regression, SVR)
  - Raw features for tree-based models (Random Forest)
  - Time-series approach with regressors (Prophet)
- **Rich Visualizations**: Actual vs Predicted scatter plots and confusion matrices

## Installation

### Local Development

1. Clone the repository:
```bash
git clone <repository-url>
cd house-price-prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## Deployment to Streamlit Cloud

### Prerequisites
- GitHub account
- Git installed locally

### Steps

1. **Prepare your repository**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   ```

2. **Push to GitHub**:
   - Create a new repository on GitHub
   - Push your code to the repository

3. **Deploy on Streamlit Cloud**:
   - Go to [Streamlit Cloud](https://streamlit.io/cloud)
   - Click "New app"
   - Connect your GitHub repository
   - Select the branch and path to `app.py`
   - Click "Deploy"

4. **Configuration**:
   - Your app will be deployed at `https://<username>-<repo-name>.streamlit.app`
   - All configuration is handled through `.streamlit/config.toml`

## Project Structure

```
house-price-prediction/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── analysis.txt              # Algorithm analysis and data handling strategy
├── House_Price_Prediction.ipynb  # Original Jupyter notebook
├── .streamlit/
│   └── config.toml          # Streamlit configuration
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## Data

The application uses the "house_prices" dataset from OpenML, which includes:
- **GrLivArea**: Gross living area (sq ft)
- **BedroomAbvGr**: Number of bedrooms
- **YearBuilt**: Year the house was built
- **MoSold**: Month the house was sold
- **YrSold**: Year the house was sold
- **SalePrice**: Target variable (house price)

## Algorithm Details

### Linear Regression
- Distance-based model requiring StandardScaler preprocessing
- Simple and interpretable linear relationships

### Support Vector Regression (SVR)
- Distance-based model with RBF kernel
- Requires StandardScaler preprocessing
- Captures non-linear patterns

### Random Forest
- Tree-based ensemble model
- No scaling required; robust to unscaled data
- Typically achieves highest R² scores (>0.85)

### Prophet
- Time-series forecasting library
- Uses sale date as time axis
- Incorporates house features as regressors
- Models both temporal trends and feature-based variations

## Evaluation Metrics

- **MAE (Mean Absolute Error)**: Average dollar prediction error
- **MSE (Mean Squared Error)**: Penalizes large errors more heavily
- **R² Score**: Variance explained (0-1 scale, higher is better)

## Visualization Strategy

- **Scatter Plots**: Show actual vs predicted prices with perfect prediction line
- **Confusion Matrix**: Binary classification of "High Price" vs "Low Price" (based on median)

## Requirements

- Python 3.8+
- All packages listed in `requirements.txt`

## License

This project is for educational purposes.

## Support

For issues or questions, please refer to:
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Prophet Documentation](https://facebook.github.io/prophet/)
