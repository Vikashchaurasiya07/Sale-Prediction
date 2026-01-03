import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings

# Suppress sklearn version and feature name warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*InconsistentVersionWarning.*')

# Page configuration
st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# Title and description
st.title("📊 Retail Sales Forecasting")
st.markdown("Linear Regression Time Series Prediction Model")
st.markdown("---")

# Load the model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / 'rf_sales_model.pkl'
    
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.warning(f"Joblib failed, trying pickle: {e}")
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            return model
        except Exception as pickle_error:
            st.error(f"❌ Both methods failed - Error: {pickle_error}")
            raise

try:
    model = load_model()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()


@st.cache_resource
def load_training_columns():
    """Load training data and return the processed feature column names used during training.

    This replicates the notebook preprocessing: date features, lag_1 and rolling_7, then
    one-hot encoding for `store` and `item` with `drop_first=True`.
    """
    try:
        train_path = Path(__file__).parent / 'train.csv'
        if not train_path.exists():
            return []

        df = pd.read_csv(train_path)
        # feature engineering (same as notebook)
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        df['month'] = df['date'].dt.month
        df = df.sort_values(by=['store', 'item', 'date'])
        df['lag_1'] = df.groupby(['store', 'item'])['sales'].shift(1)
        # rolling on shifted series to mimic notebook
        df['rolling_7'] = df.groupby(['store', 'item'])['sales'].shift(1).rolling(7).mean()
        df = df.dropna()
        x_train = df.drop(['sales', 'date'], axis=1)
        X_train = pd.get_dummies(x_train, columns=['store', 'item'], drop_first=True)
        return list(X_train.columns)
    except Exception:
        return []


# load training columns for reindexing
training_columns = load_training_columns()

@st.cache_resource
def load_training_data():
    """Return X_train (processed) and y_train built from train.csv using notebook preprocessing."""
    train_path = Path(__file__).parent / 'train.csv'
    if not train_path.exists():
        return None, None
    df = pd.read_csv(train_path)
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['month'] = df['date'].dt.month
    df = df.sort_values(by=['store', 'item', 'date'])
    df['lag_1'] = df.groupby(['store', 'item'])['sales'].shift(1)
    df['rolling_7'] = df.groupby(['store', 'item'])['sales'].shift(1).rolling(7).mean()
    df = df.dropna()
    y = df['sales']
    X = df.drop(['sales', 'date'], axis=1)
    X = pd.get_dummies(X, columns=['store', 'item'], drop_first=True)
    return X, y
# Sidebar
st.sidebar.title("📖 Instructions")
st.sidebar.info("""
This app predicts retail sales using a Linear Regression model trained on time series data.

**Features used:**
- Store ID
- Item ID
- Day of Week (0-6)
- Is Weekend (0 or 1)
- Month (1-12)
- Lag-1 Sales (previous day sales)
- Rolling-7 Average (7-day rolling average)

Enter the values and click 'Predict' to get the sales forecast.
""")

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Model Info")
st.sidebar.write("**Model Type:** Linear Regression")
st.sidebar.write("**Training Data:** Time series retail sales")
st.sidebar.write("**Features:** 7 engineered features")

# Main content
st.header("🎯 Enter Features for Prediction")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Temporal Features")
    day_of_week = st.slider("Day of Week (0=Mon, 6=Sun)", min_value=0, max_value=6, value=0)
    is_weekend = st.radio("Is Weekend?", options=[0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    month = st.slider("Month", min_value=1, max_value=12, value=1)

with col2:
    st.subheader("Identifiers & Historical Data")
    store = st.number_input("Store ID", min_value=1, value=1, step=1)
    item = st.number_input("Item ID", min_value=1, value=1, step=1)
    lag_1 = st.number_input("Previous Day Sales (Lag-1)", min_value=0.0, value=100.0, step=1.0)
    rolling_7 = st.number_input("7-Day Rolling Average", min_value=0.0, value=100.0, step=1.0)

st.markdown("---")

if st.button("🚀 Make Prediction", use_container_width=True):
    try:
        input_data = pd.DataFrame({
            'store': [store],
            'item': [item],
            'day_of_week': [day_of_week],
            'is_weekend': [is_weekend],
            'month': [month],
            'lag_1': [lag_1],
            'rolling_7': [rolling_7]
        })
        
        X_processed = pd.get_dummies(input_data, columns=['store', 'item'], drop_first=True)
        # Reindex to training columns so all expected dummy columns are present
        if training_columns:
            X_processed = X_processed.reindex(columns=training_columns, fill_value=0)
        prediction = model.predict(X_processed)[0]
        
        st.success("✅ Prediction Complete!")
        
        col_result1, col_result2, col_result3 = st.columns(3)
        
        with col_result1:
            st.metric(label="Predicted Sales", value=f"${prediction:,.2f}")
        
        with col_result2:
            st.metric(label="Model Type", value="Linear Regression")
        
        with col_result3:
            st.metric(label="Status", value="Ready")
        
        st.markdown("---")
        st.subheader("📋 Prediction Summary")
        
        summary_df = pd.DataFrame({
            'Feature': ['Store', 'Item', 'Day of Week', 'Is Weekend', 'Month', 'Lag-1 Sales', 'Rolling-7 Avg'],
            'Value': [store, item, day_of_week, is_weekend, month, lag_1, rolling_7]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.subheader("💡 Interpretation")
        
        if prediction < 50:
            st.warning("⚠️ Low predicted sales - Consider promotional activities")
        elif prediction > 200:
            st.success("✨ High predicted sales - Stock up accordingly")
        else:
            st.info("📊 Normal sales range expected")
            
    except Exception as e:
        st.error(f"❌ Error making prediction: {e}")
        st.info("Make sure all input values are valid numbers")

st.markdown("---")
st.caption("🔧 Retail Sales Forecasting System | Linear Regression Model | Trained on Time Series Data")


# --- Evaluation Panel ---
st.markdown("---")
st.header("📊 Model Evaluation")
eval_mode = st.radio("Select view", options=["None", "Quick Metrics", "Cross-Validation", "Diagnostics", "Coefficients"], index=0)

X_train_full, y_train_full = load_training_data()

if eval_mode == "Quick Metrics":
    if X_train_full is None:
        st.warning("Training data (`train.csv`) not found in project folder.")
    else:
        # align columns used during training to model if necessary
        try:
            # Ensure X_train_full columns align with the model's expected features
            X_train = X_train_full.copy()
            # Predict on training set
            y_pred_train = model.predict(X_train)
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            mae = mean_absolute_error(y_train_full, y_pred_train)
            # compute RMSE as sqrt of MSE to avoid relying on 'squared' kwarg
            rmse = np.sqrt(mean_squared_error(y_train_full, y_pred_train))
            r2 = r2_score(y_train_full, y_pred_train)
            eps = 1e-9
            mape = (np.abs((y_train_full - y_pred_train) / (y_train_full + eps))).mean() * 100

            st.subheader("Training metrics")
            st.write({"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE(%)": mape})
        except Exception as e:
            st.error(f"Could not compute metrics: {e}")

elif eval_mode == "Cross-Validation":
    if X_train_full is None:
        st.warning("Training data (`train.csv`) not found in project folder.")
    else:
        st.subheader("TimeSeriesSplit Cross-Validation (RMSE)")
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_squared_error
        tscv = TimeSeriesSplit(n_splits=5)
        scores = []
        X_idx = X_train_full.reset_index(drop=True)
        y_idx = y_train_full.reset_index(drop=True)
        for train_idx, val_idx in tscv.split(X_idx):
            X_tr, X_val = X_idx.iloc[train_idx], X_idx.iloc[val_idx]
            y_tr, y_val = y_idx.iloc[train_idx], y_idx.iloc[val_idx]
            try:
                model_clone = type(model)()
                model_clone.fit(X_tr, y_tr)
                # compute RMSE for the fold
                fold_mse = mean_squared_error(y_val, model_clone.predict(X_val))
                scores.append(np.sqrt(fold_mse))
            except Exception as e:
                st.error(f"CV fold failed: {e}")
                scores = []
                break
        if scores:
            st.write({"fold_RMSEs": scores, "mean_RMSE": float(np.mean(scores))})

elif eval_mode == "Diagnostics":
    if X_train_full is None:
        st.warning("Training data (`train.csv`) not found in project folder.")
    else:
        st.subheader("Residual Diagnostics")
        y_pred_train = model.predict(X_train_full)
        residuals = y_train_full - y_pred_train
        try:
            import matplotlib.pyplot as plt
        except Exception:
            st.warning("matplotlib not available — skipping plots. Install with: pip install matplotlib")
            res_series = pd.Series(residuals)
            acf_vals = [res_series.autocorr(lag=i) for i in range(1, 13)]
            st.write({"Residuals_mean": float(np.mean(residuals)), "Residuals_std": float(np.std(residuals)), "ACF_lags_1-12": acf_vals})
        else:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].scatter(y_pred_train, residuals, alpha=0.4)
            axes[0].axhline(0, color='r')
            axes[0].set_title('Residuals vs Predicted')
            axes[1].hist(residuals, bins=30)
            axes[1].set_title('Residuals distribution')
            # compute ACF manually for a few lags (residuals as pandas Series)
            res_series = pd.Series(residuals)
            acf_vals = [res_series.autocorr(lag=i) for i in range(1, 13)]
            axes[2].bar(range(1, 13), acf_vals)
            axes[2].set_title('Residual ACF (lags 1-12)')
            st.pyplot(fig)
        # Durbin-Watson
        dw_num = np.sum(np.diff(residuals) ** 2)
        dw_den = np.sum(residuals ** 2)
        dw = float(dw_num / (dw_den + 1e-9))
        st.write({"Durbin-Watson": dw})

elif eval_mode == "Coefficients":
    st.subheader("Model Coefficients (Linear model)")
    if X_train_full is None:
        st.warning("Training data (`train.csv`) not found in project folder.")
    else:
        try:
            coef = pd.Series(model.coef_, index=X_train_full.columns).sort_values(key=lambda s: s.abs(), ascending=False)
            st.dataframe(coef.to_frame('coefficient'))
            try:
                import matplotlib.pyplot as plt
            except Exception:
                st.warning("matplotlib not available — skipping coefficient plot. Install with: pip install matplotlib")
            else:
                fig = coef.abs().head(30).plot.bar(figsize=(10, 4)).figure
                st.pyplot(fig)
        except Exception as e:
            st.error(f"Could not show coefficients: {e}")
