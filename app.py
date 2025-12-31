
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib, io

st.set_page_config(page_title="Energy Forecaster (Full)", layout="wide")

# Utility functions
def load_csv(path_or_buffer):
    return pd.read_csv(path_or_buffer)

def aggregate_monthly(df, datetime_col, value_col):
    df = df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
    df = df.dropna(subset=[datetime_col])
    df = df.set_index(datetime_col)
    monthly = df[[value_col]].resample('M').sum().rename(columns={value_col: 'consumption'})
    monthly = monthly.dropna()
    return monthly

def create_features(monthly, n_lags=12):
    df = monthly.copy()
    for lag in range(1, n_lags+1):
        df[f'lag_{lag}'] = df['consumption'].shift(lag)
    df['rolling_3'] = df['consumption'].shift(1).rolling(3).mean()
    df['rolling_6'] = df['consumption'].shift(1).rolling(6).mean()
    df['month'] = df.index.month
    df['month_sin'] = np.sin(2*np.pi*df['month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['month']/12)
    df['days'] = df.index.days_in_month
    df = df.dropna()
    return df

def train_models(X_train, y_train):
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    return rf, lr

def rf_prediction_interval(rf, X, lower_pct=10, upper_pct=90):
    all_preds = np.array([est.predict(X) for est in rf.estimators_])
    mean = all_preds.mean(axis=0)
    lower = np.percentile(all_preds, lower_pct, axis=0)
    upper = np.percentile(all_preds, upper_pct, axis=0)
    return mean, lower, upper

# Sidebar
st.sidebar.title("Upload & Settings")
uploaded = st.sidebar.file_uploader("Upload CSV (with datetime & consumption columns)", type=['csv'])
use_sample = st.sidebar.checkbox("Use sample synthetic data", value=False)
datetime_col = st.sidebar.text_input("Datetime column (optional)", value="date")
value_col = st.sidebar.text_input("Consumption column (optional)", value="consumption")
n_lags = st.sidebar.number_input("Lag months", min_value=1, max_value=24, value=12)
test_months = st.sidebar.number_input("Test months", min_value=1, max_value=12, value=6)
unit_price = st.sidebar.number_input("Per-unit cost (₹ or $ per kWh)", min_value=0.0, value=7.5, step=0.1)
alert_threshold = st.sidebar.number_input("IoT alert threshold (kWh)", min_value=0.0, value=400.0, step=1.0)
simulate_appliance = st.sidebar.slider("Simulate extra appliance usage (kWh)", min_value=0.0, max_value=200.0, value=0.0, step=1.0)
simulate_temp_effect = st.sidebar.slider("Simulate temperature effect (% increase)", min_value=-50, max_value=100, value=0, step=1)

if use_sample:
    # create synthetic monthly data
    idx = pd.date_range(start='2018-01-31', end='2024-07-31', freq='M')
    months = idx.month.to_numpy()
    base = 250 + 40*np.sin(2*np.pi*(months-1)/12)
    noise = np.random.normal(0, 12, len(idx))
    cons = np.round(base + noise + np.linspace(0,20,len(idx)),2)
    df_raw = pd.DataFrame({'date': idx, 'consumption': cons})
    st.success("Sample data loaded.")
elif uploaded is not None:
    df_raw = load_csv(uploaded)
    st.success("CSV loaded.")
else:
    df_raw = None

st.title("🔋 Smart Energy Consumption Forecaster (Full Features)")

if df_raw is not None:
    st.subheader("Raw data (preview)")
    st.dataframe(df_raw.head())

    try:
        monthly = aggregate_monthly(df_raw, datetime_col, value_col)
    except Exception as e:
        st.error(f"Error aggregating monthly: {e}")
        monthly = None

    if monthly is not None and len(monthly) >= (n_lags + test_months + 1):
        st.subheader("Monthly aggregated data (last 12 months)")
        st.dataframe(monthly.tail(12))

        df_feat = create_features(monthly, n_lags=n_lags)

        # train-test split (time-based)
        X = df_feat.drop(columns=['consumption'])
        y = df_feat['consumption']
        X_train = X.iloc[:-test_months]
        X_test = X.iloc[-test_months:]
        y_train = y.iloc[:-test_months]
        y_test = y.iloc[-test_months:]

        with st.spinner("Training models..."):
            rf_model, lr_model = train_models(X_train, y_train)

        # predictions and intervals
        rf_mean, rf_low, rf_high = rf_prediction_interval(rf_model, X_test)
        lr_preds = lr_model.predict(X_test)

        # metrics
        mae_rf = mean_absolute_error(y_test, rf_mean)
        import numpy as np
        mse_rf = mean_squared_error(y_test, rf_mean)
        rmse_rf = np.sqrt(mse_rf)


        mae_lr = mean_absolute_error(y_test, lr_preds)
        from sklearn.metrics import mean_squared_error
        import numpy as np

        mse_lr = mean_squared_error(y_test, lr_preds)
        rmse_lr = np.sqrt(mse_lr)

        

        st.markdown("### 🔎 Model Performance (on last {} months)".format(test_months))
        st.write({"RandomForest MAE (kWh)": f"{mae_rf:.2f}", "RandomForest RMSE (kWh)": f"{rmse_rf:.2f}",
                  "LinearRegression MAE (kWh)": f"{mae_lr:.2f}", "LinearRegression RMSE (kWh)": f"{rmse_lr:.2f}"})

        # Actual vs Predicted plot with intervals
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(y_test.index, y_test.values, marker='o', label='Actual')
        ax.plot(y_test.index, rf_mean, marker='o', label='RF Predicted')
        ax.fill_between(y_test.index, rf_low, rf_high, color='grey', alpha=0.2, label='RF 10-90 pct interval')
        ax.set_title("Actual vs RF Predicted (with interval)")
        ax.set_ylabel("Consumption (kWh)")
        ax.legend()
        st.pyplot(fig)

        # seasonal trend
        st.markdown("### 📊 Seasonal Trend (Average by Month)")
        month_means = monthly.groupby(monthly.index.month)['consumption'].mean()
        fig2, ax2 = plt.subplots(figsize=(8,3))
        ax2.bar(range(1,13), month_means.values)
        ax2.set_xticks(range(1,13))
        ax2.set_xlabel("Month")
        ax2.set_ylabel("Avg kWh")
        st.pyplot(fig2)

        # anomaly detection (residuals > 2*std)
        residuals = y_test.values - rf_mean
        thresh = np.std(residuals) * 2
        anomalies = y_test.index[np.abs(residuals) > thresh]
        st.markdown("### ⚠️ Anomaly Detection (past test months)")
        if len(anomalies) > 0:
            st.write("Anomalies detected at months:", list(anomalies.strftime('%Y-%m')))
        else:
            st.write("No anomalies detected in the test window.")

        # Predict next month and intervals
        last_row = df_feat.iloc[-1:]
        X_next = last_row.drop(columns=['consumption']).copy()
        # simulate appliance extra usage by increasing predicted kWh later
        rf_next_mean = rf_model.predict(X_next)[0]
        # apply temp and appliance simulation adjustments
        rf_next_mean_adj = rf_next_mean * (1 + simulate_temp_effect/100.0) + simulate_appliance
        # compute interval for next by sampling trees
        next_tree_preds = np.array([est.predict(X_next) for est in rf_model.estimators_]).flatten()
        next_low = np.percentile(next_tree_preds, 10)
        next_high = np.percentile(next_tree_preds, 90)
        # adjust interval with simulation (approx)
        next_low_adj = next_low * (1 + simulate_temp_effect/100.0) + simulate_appliance
        next_high_adj = next_high * (1 + simulate_temp_effect/100.0) + simulate_appliance

        next_month = monthly.index.max() + pd.offsets.MonthEnd(1)
        st.markdown("### 📈 Next Month Forecast")
        st.write(f"Predicted consumption for {next_month.date()}: **{rf_next_mean_adj:.2f} kWh**")
        st.write(f"Prediction interval (10%-90%): {next_low_adj:.2f} — {next_high_adj:.2f} kWh")
        st.write(f"Estimated bill at ₹{unit_price:.2f}/kWh: **₹{rf_next_mean_adj*unit_price:.2f}** (Best-case: ₹{next_low_adj*unit_price:.2f}, Worst-case: ₹{next_high_adj*unit_price:.2f})")

        # IoT alert simulation
        st.markdown("### 🔔 IoT Alert Simulation")
        if rf_next_mean_adj > alert_threshold:
            st.error(f"Alert: Predicted consumption ({rf_next_mean_adj:.2f} kWh) exceeds threshold ({alert_threshold} kWh).")
        else:
            st.success(f"Predicted consumption ({rf_next_mean_adj:.2f} kWh) is within threshold ({alert_threshold} kWh).")

        # Download CSV of predictions (test period)
        results = pd.DataFrame({
            'actual': y_test.values,
            'predicted': rf_mean,
            'lower_10pct': rf_low,
            'upper_90pct': rf_high
        }, index=y_test.index)
        csv = results.to_csv(index=True).encode()
        st.download_button("Download recent predictions CSV", data=csv, file_name="predictions_recent.csv", mime="text/csv")

        # Save model
        if st.button("Save RandomForest model (rf_model.pkl)"):
            joblib.dump(rf_model, "rf_model.pkl")
            st.success("Model saved to rf_model.pkl in app folder.")

    else:
        st.error("Not enough monthly data after aggregation. Need at least n_lags + test_months + 1 months.")
else:
    st.info("Please upload CSV or enable 'Use sample synthetic data' in the sidebar.")
