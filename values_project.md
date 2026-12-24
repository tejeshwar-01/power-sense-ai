Listed directory power%20project
Listed directory Power_Consumption_Forecasting
Listed directory src
Listed directory notebooks
Listed directory outputs
Listed directory reports
Listed directory models
Viewed best_params.json:1-13
Viewed reproducibility.json:1-270
Viewed model_metrics.json:1-65
Viewed significance_test.json:1-9
Viewed uncertainty_validation.json:1-15
Viewed ablation_study.json:1-80
Viewed preprocessing.py:1-87
Viewed feature_engineering.py:1-174
Viewed train_models.py:1-133
Viewed hyperparameter_tuning.py:1-91
Viewed evaluate.py:1-470
Viewed train_arima.py:1-78
Viewed train_sarima.py:1-75
Viewed anomaly_detection.py:1-96
Searched for "LocalOutlierFactor"
Viewed uncertainty.py:1-42
Viewed explainability.py:1-166
Viewed carbon_footprint.py:1-44
Viewed recommendation_engine.py:1-74
Viewed requirements.txt:1-17
Viewed IEEE_Paper_Draft.md:1-182
Viewed generate_ieee_figures.py:1-579
Viewed aboutmodels.md:1-238
Viewed deep_models.py:1-85
Viewed train_lstm.py:1-121
Viewed train_gru.py:1-120
Viewed hybrids.py:1-79
Viewed predict.py:1-307
Viewed README.md:1-242
Listed directory tests
Listed directory docs
Viewed final_consistency_audit.md:1-39
Viewed LSTM_GRU_CONFIGURATION.md:1-123
Viewed test_benchmark_metrics.py:1-120
Viewed test_data_leakage.py:1-64
Viewed EDA.ipynb:1-189
Viewed multi_horizon.py:1-79
Viewed app.py:1-100
Viewed app.py:350-418
Viewed test_api_and_ui_consistency.py:1-63
Listed directory dataset
Listed directory individual+household+electric+power+consumption
Viewed final_project_paper_consistency_audit.md:1-41
Viewed model_comparison.csv:1-9
Viewed model_results.csv:1-6

# PowerSense AI — Comprehensive Research Configuration Audit Report

This audit report inspects the source code, metadata JSON artifacts, and configuration files of the **PowerSense AI** repository. All parameters and operational details have been extracted strictly from the implementation.

---

## 1. XGBOOST CONFIGURATION

### Main Model Configuration & Hyperparameters
* **Model / Class**: `xgboost.XGBRegressor` ([train_models.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L45-L48), [evaluate.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L88-L91), [reproducibility.json](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L78))
* **`n_estimators`**: `150` → [train_models.py:46](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L46), [evaluate.py:89](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L89)
* **`max_depth`**: `6` → [train_models.py:46](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L46), [evaluate.py:89](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L89) *(Note: `best_params.json` records `4` from randomized search, but `6` is used in the benchmark pipeline)*
* **`learning_rate`**: `0.05` → [train_models.py:46](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L46), [evaluate.py:89](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L89)
* **`subsample`**: `0.8` → [train_models.py:47](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L47), [evaluate.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L90)
* **`colsample_bytree`**: `0.8` → [train_models.py:47](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L47), [evaluate.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L90)
* **`random_state`**: `42` → [train_models.py:47](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L47), [evaluate.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L90)
* **`n_jobs`**: `-1` → [train_models.py:47](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L47), [evaluate.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L90)
* **`min_child_weight`**: Not explicitly configured; library default used (`1`)
* **`gamma`**: Not explicitly configured; library default used (`0`)
* **`reg_alpha`**: Not explicitly configured; library default used (`0`)
* **`reg_lambda`**: Not explicitly configured; library default used (`1`)
* **`objective`**: Not explicitly configured; library default used (`'reg:squarederror'`)
* **`eval_metric`**: Not explicitly configured; library default used (default regression metric)
* **Early Stopping**: **NOT USED** for XGBoost. (No `early_stopping_rounds` or validation set passed during `model.fit(X_train, y_train)`).

### Hyperparameter Tuning Routine
* **Implementation File**: [hyperparameter_tuning.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L58-L74)
* **Search Method**: `sklearn.model_selection.RandomizedSearchCV` (`n_iter=4`, `random_state=42`, `n_jobs=-1`)
* **Cross-Validation**: `sklearn.model_selection.TimeSeriesSplit(n_splits=3)`
* **Scoring Metric**: `'neg_root_mean_squared_error'`
* **Parameter Search Grid**:
  * `n_estimators`: `[100, 150, 200]`
  * `learning_rate`: `[0.03, 0.05, 0.1]`
  * `max_depth`: `[4, 6, 8]`
  * `subsample`: `[0.7, 0.8, 0.9]`
* **Best Parameters Output** ([best_params.json](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/best_params.json#L7-L12)): `{"subsample": 0.8, "n_estimators": 150, "max_depth": 4, "learning_rate": 0.05}`

---

## 2. RANDOM FOREST CONFIGURATION

* **Model / Class**: `sklearn.ensemble.RandomForestRegressor` ([train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36), [reproducibility.json:79](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L79))
* **`n_estimators`**: `100` → [train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36)
* **`max_depth`**: `12` → [train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36)
* **`random_state`**: `42` → [train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36)
* **`n_jobs`**: `-1` → [train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36)
* **`min_samples_split`**: Not explicitly configured in `train_models.py` (library default `2` used; tuned value in `best_params.json` is `5`)
* **`min_samples_leaf`**: Not explicitly configured; library default used (`1`)
* **`max_features`**: Not explicitly configured; library default used (`1.0` / `'auto'`)
* **`bootstrap`**: Not explicitly configured; library default used (`True`)
* **`criterion`**: Not explicitly configured; library default used (`'squared_error'`)

### Hyperparameter Tuning Routine
* **Implementation File**: [hyperparameter_tuning.py:34-48](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L34-L48)
* **Search Method**: `RandomizedSearchCV` (`n_iter=4`, `cv=TimeSeriesSplit(n_splits=3)`, `scoring='neg_root_mean_squared_error'`, `random_state=42`)
* **Parameter Search Grid**:
  * `n_estimators`: `[50, 100, 150]`
  * `max_depth`: `[8, 12, 15]`
  * `min_samples_split`: `[2, 5]`
* **Best Parameters Output** ([best_params.json](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/best_params.json#L2-L6)): `{"n_estimators": 150, "min_samples_split": 5, "max_depth": 8}`

---

## 3. LINEAR REGRESSION CONFIGURATION

* **Model / Class**: `sklearn.linear_model.LinearRegression` ([train_models.py:27](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L27), [reproducibility.json:80](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L80))
* **`fit_intercept`**: `True` (Explicitly documented in `reproducibility.json:80`; default `True`)
* **`copy_X`**: Not explicitly configured; library default used (`True`)
* **`positive`**: Not explicitly configured; library default used (`False`)
* **`n_jobs`**: Not explicitly configured; library default used (`None`)
* **Preprocessing & Scaling Pipeline**:
  * A `MinMaxScaler` is fitted on training records in [feature_engineering.py:135](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L135) and saved as `models/scaler.pkl`.
  * However, for tabular models (Linear Regression, Random Forest, XGBoost), `prepare_train_test_data()` returns unscaled raw tabular features `train_df[feature_cols]`.
  * Feature selection: None applied; all 30 engineered features are passed directly to `LinearRegression().fit(X_train, y_train)`.

---

## 4. ARIMA CONFIGURATION

* **Library**: `statsmodels.tsa.arima.model.ARIMA` ([train_arima.py:8, 32](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_arima.py#L8))
* **Order $(p, d, q)$**:
  * In [train_arima.py:32](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_arima.py#L32): `order=(2, 1, 2)` fitted on the last 2,000 training observations (`series_train.iloc[-2000:]`).
  * In [reproducibility.json:83](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L83) and [IEEE_Paper_Draft.md:113](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/IEEE_Paper_Draft.md#L113): Documented as `ARIMA(1, 1, 1)`.
* **Seasonal Components**: None.
* **Training Data**: 1D time series of `Global_active_power` prior to `2010-01-01` (specifically `series_train.iloc[-2000:]`).
* **Forecast Horizon**: `steps=len(series_test)` ($7,918$ hourly steps out-of-sample).
* **Differencing**: Handled internally by the statsmodels model ($d=1$).
* **Transformations Prior to Fitting**: None.
* **Order Selection Procedure**: **ARIMA order-selection procedure NOT FOUND IN REPOSITORY.** (No AIC, BIC, ACF/PACF analysis script, grid search, or `auto_arima` is present in the code; parameters were hardcoded).
* **Fallback Implementation**: If statsmodels fails, falls back to `sklearn.linear_model.Ridge(alpha=1.0)` ([train_arima.py:49-65](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_arima.py#L49-L65)).

---

## 5. SARIMA CONFIGURATION

* **Library**: `statsmodels.tsa.statespace.sarimax.SARIMAX` ([train_sarima.py:8, 30](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_sarima.py#L8))
* **Order $(p, d, q)$ & Seasonal $(P, D, Q, s)$**:
  * In [train_sarima.py:30](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_sarima.py#L30): `order=(1, 1, 1)` and `seasonal_order=(1, 0, 1, 24)` fitted on the last 1,000 training observations (`series_train.iloc[-1000:]`).
  * In [reproducibility.json:84](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L84) and [IEEE_Paper_Draft.md:114](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/IEEE_Paper_Draft.md#L114): Documented as `SARIMA (1,1,1)(1,1,1)₂₄`.
* **Seasonal Period $s$**: `24` (daily 24-hour cycle).
* **Training Data**: 1D time series of `Global_active_power` prior to `2010-01-01` (last 1,000 hours: `series_train.iloc[-1000:]`).
* **Forecast Horizon**: `steps=len(series_test)` ($7,918$ hourly steps out-of-sample).
* **Transformations**: None.
* **Order Selection Procedure**: **SARIMA order-selection procedure NOT FOUND IN REPOSITORY.** (Hardcoded manually).
* **Fallback Implementation**: If statsmodels fails, falls back to `sklearn.linear_model.BayesianRidge()` ([train_sarima.py:46-63](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_sarima.py#L46-L63)).

---

## 6. MISSING-VALUE HANDLING & PREPROCESSING PIPELINE

The full pipeline from [preprocessing.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/preprocessing.py#L19-L75) and [feature_engineering.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L122-L124):

```text
Original 1-Minute UCI Data (household_power_consumption.txt, 2,075,259 records)
        ↓
[pd.read_csv with na_values=['?'], numeric coercion] (preprocessing.py:27-52)
        ↓
Minute-level Imputation: df[numeric_cols].ffill().bfill() (preprocessing.py:59)
        ↓
Hourly Resampling: df[numeric_cols].resample('1h').mean() (preprocessing.py:63)
        ↓
Post-Aggregation Imputation: hourly_df.ffill().bfill() (preprocessing.py:66)
        ↓
Cleaned Hourly Dataset (34,589 hourly records)
        ↓
Feature Engineering (30 features created with lags up to t-168) (feature_engineering.py:61-120)
        ↓
Initial Lag NaN Drop: df[keep_cols].dropna() (drops first 168 rows) (feature_engineering.py:123)
        ↓
Final Feature-Engineered Dataset (34,421 complete records)
```

### Key Technical Details:
1. **Minute-Level Missing Values**: Replaced with `ffill()` followed by `bfill()`.
2. **Hourly Aggregation**: Mean of 1-minute samples within each 1-hour interval (`resample('1h').mean()`).
3. **Partial Hours**: Resampling computes the mean over available records. No minimum valid minute threshold (e.g. minimum 30/45 minutes) is enforced.
4. **Post-Resampling Missing Values**: Handled via `ffill().bfill()`.
5. **Pre/Post Resampling Timing**: Missing values are imputed **both before resampling (minute level) AND after resampling (hourly level)**.
6. **Lag Initialization NaN Drop**: Dropping the initial 168-hour autoregressive lag window removes exactly 168 rows ($34,589 - 168 = 34,421$).

---

## 7. FOURIER FEATURES

Extracted from [feature_engineering.py:103-109](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L103-L109):

| Fourier Feature | Exact Formula | Period | Harmonic ($k$) | Input / Source Variable | Target-Derived? | Potential Leakage? | Evidence from Code |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `sin_daily_1` | $\sin\left(\frac{2\pi \cdot 1 \cdot t}{24}\right)$ | 24 hours | 1 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.sin(2 * np.pi * 1 * time_step / 24.0)` |
| `cos_daily_1` | $\cos\left(\frac{2\pi \cdot 1 \cdot t}{24}\right)$ | 24 hours | 1 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.cos(2 * np.pi * 1 * time_step / 24.0)` |
| `sin_daily_2` | $\sin\left(\frac{2\pi \cdot 2 \cdot t}{24}\right)$ | 24 hours | 2 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.sin(2 * np.pi * 2 * time_step / 24.0)` |
| `cos_daily_2` | $\cos\left(\frac{2\pi \cdot 2 \cdot t}{24}\right)$ | 24 hours | 2 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.cos(2 * np.pi * 2 * time_step / 24.0)` |
| `sin_weekly_1` | $\sin\left(\frac{2\pi \cdot 1 \cdot t}{168}\right)$ | 168 hours | 1 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.sin(2 * np.pi * 1 * time_step / 168.0)` |
| `cos_weekly_1` | $\cos\left(\frac{2\pi \cdot 1 \cdot t}{168}\right)$ | 168 hours | 1 | `time_step = np.arange(len(df))` | **NO** | **NO** | `np.cos(2 * np.pi * 1 * time_step / 168.0)` |

* **Deterministic Assessment**: Purely deterministic calendar/time-step derived features. No load or target telemetry is involved in their generation.
* **Learned Parameters**: None (fixed analytical functions).

---

## 8. ANOMALY DETECTION

From [anomaly_detection.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/anomaly_detection.py#L7-L95):

### Model Class Configurations in `PowerAnomalyDetector.__init__`:
* **Isolation Forest**:
  * `contamination`: `0.03` (3%)
  * `random_state`: `42`
  * `n_estimators`: Not explicitly configured (library default `100` used)
  * `max_samples`: Not explicitly configured (library default `'auto'` used)
  * `max_features`: Not explicitly configured (library default `1.0` used)
  * `bootstrap`: Not explicitly configured (library default `False` used)
  * `n_jobs`: Not explicitly configured (library default `None` used)
* **One-Class SVM**:
  * `nu`: `0.03`
  * `kernel`: `'rbf'`
  * `gamma`: `'scale'`
  * `degree`: default (`3`)
  * `coef0`: default (`0.0`)
* **Local Outlier Factor (LOF)**:
  * **NOT INSTANTIATED OR CONFIGURED IN CODE.** (`from sklearn.neighbors import LocalOutlierFactor` is imported in line 4 of `anomaly_detection.py`, but LOF is never instantiated, fitted, or evaluated).

### Operational Anomaly Detection Implementation (`detect_anomalies`):
* In runtime execution, `detect_anomalies(df)` uses **rule-based statistical heuristics** directly on the active power column and lag/rolling features:
  1. **3-Sigma Surge Rule**: $\text{val} > \mu + 3.0\sigma$ or $(\text{rolling\_mean\_24} > 0 \text{ and } \text{val} > 3.5 \times \text{rolling\_mean\_24})$.
  2. **Standby Leakage Rule**: $1 \le \text{hour} \le 4$ and $\text{val} > 2.5\text{ kW}$ and $\text{rolling\_mean\_24} > 2.0\text{ kW}$.
  3. **Abnormal Load Drop Rule**: $18 \le \text{hour} \le 21$ and $\text{val} < 0.05\text{ kW}$ and $\text{lag\_1\_hour} > 1.5\text{ kW}$.
* **Feature Scaling for Anomaly Detector**: None applied.
* **Fit Data**: The `fit(X)` method fits Isolation Forest and One-Class SVM on whichever feature matrix is passed to it, but `detect_anomalies()` executes the rule-based thresholds.
* **`predict()` / `decision_function()` / `score_samples()`**: Not called inside `detect_anomalies()`.

---

## 9. DATA SPLIT & LEAKAGE AUDIT

### Chronological Split Parameters
* **Total Cleaned Hourly Records**: `34,589`
* **Total Feature-Engineered Records**: `34,421` ($34,589 - 168 = 34,421$)
* **Training Records**: `26,503` hourly observations ([reproducibility.json:64](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L64))
  * Date Range: `2006-12-23 00:00:00` to `2009-12-31 23:00:00`
* **Holdout Test Records**: `7,918` hourly observations ([reproducibility.json:65](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L65))
  * Date Range: `2010-01-01 00:00:00` to `2010-11-26 21:00:00`
* **Split Date**: `2010-01-01` ([feature_engineering.py:126](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L126))
* **Shuffling**: **NO** (Strict chronological cutoff `train_mask = df.index < split_date`).
* **Random State for Split**: Not applicable (deterministic date cutoff).

### Leakage Verification Checklist:
1. **Lags**: `shift(1)`, `shift(2)`, `shift(24)`, `shift(48)`, `shift(168)` all shift backward in time. No concurrent load $y_t$ enters lag features.
2. **Rolling Statistics**: Applied strictly to `target_shifted = df[target_col].shift(1)` ([feature_engineering.py:84](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L84)). Rolling windows at time $t$ use observations up to $t-1$.
3. **EWMA Statistics**: Applied strictly to `target_shifted = df[target_col].shift(1)` ([feature_engineering.py:98-100](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L98-L100)).
4. **Prohibited Concurrent Telemetry**: `Voltage`, `Global_intensity`, `Sub_metering_1, 2, 3`, and `target_at_t` are excluded from the feature matrix ([feature_engineering.py:36-39](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L36-L39)).
5. **Scaler Fitting**: `MinMaxScaler().fit(train_df)` is fitted strictly on the training partition (`df.index < split_date`) ([feature_engineering.py:129-136](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L129-L136)).
6. **Hyperparameter Tuning**: Conducted exclusively on `X_train, y_train` using `TimeSeriesSplit(n_splits=3)` ([hyperparameter_tuning.py:24-48](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L24-L48)).

---

## 10. FEATURE ENGINEERING BREAKDOWN

The 30 features extracted in [feature_engineering.py:111-120](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/feature_engineering.py#L111-L120):

### 1. Temporal / Calendar Features ($N = 8$)
1. `hour`: Hour of day ($0–23$)
2. `day`: Day of month ($1–31$)
3. `month`: Month of year ($1–12$)
4. `year`: Year ($2006–2010$)
5. `day_of_week`: Day of week ($0=\text{Monday}, \dots, 6=\text{Sunday}$)
6. `is_weekend`: Binary flag ($1$ if day_of_week $\ge 5$ else $0$)
7. `season`: Categorical integer ($0=\text{Winter}, 1=\text{Spring}, 2=\text{Summer}, 3=\text{Autumn}$)
8. `is_holiday`: Binary flag for French public holidays (`(1,1), (5,1), (5,8), (7,14), (8,15), (11,1), (11,11), (12,25)`)

### 2. Autoregressive Lags ($N = 5$)
9. `lag_1_hour`: $y_{t-1}$
10. `lag_2_hour`: $y_{t-2}$
11. `lag_24_hour`: $y_{t-24}$
12. `lag_48_hour`: $y_{t-48}$
13. `lag_168_hour`: $y_{t-168}$

### 3. Rolling Window Statistics ($N = 8$, computed on $y_{t-1}$)
14. `rolling_mean_6`: 6-hour moving average
15. `rolling_std_6`: 6-hour moving standard deviation
16. `rolling_mean_24`: 24-hour moving average
17. `rolling_std_24`: 24-hour moving standard deviation
18. `rolling_min_24`: 24-hour moving minimum
19. `rolling_max_24`: 24-hour moving maximum
20. `rolling_mean_168`: 168-hour (7-day) moving average
21. `rolling_std_168`: 168-hour (7-day) moving standard deviation

### 4. Exponentially Weighted Moving Averages (EWMA) ($N = 3$, computed on $y_{t-1}$)
22. `ewma_01`: $\text{EWMA}(\alpha = 0.1)$
23. `ewma_03`: $\text{EWMA}(\alpha = 0.3)$
24. `ewma_05`: $\text{EWMA}(\alpha = 0.5)$

### 5. Fourier Harmonics ($N = 6$)
25. `sin_daily_1`: $\sin(2\pi \cdot 1 \cdot t / 24)$
26. `cos_daily_1`: $\cos(2\pi \cdot 1 \cdot t / 24)$
27. `sin_daily_2`: $\sin(2\pi \cdot 2 \cdot t / 24)$
28. `cos_daily_2`: $\cos(2\pi \cdot 2 \cdot t / 24)$
29. `sin_weekly_1`: $\sin(2\pi \cdot 1 \cdot t / 168)$
30. `cos_weekly_1`: $\cos(2\pi \cdot 1 \cdot t / 168)$

### Feature Count Verification in Ablation Subsets:
* **Lag Only**: `5` features
* **Lag + Calendar**: `19` features ($5 \text{ lags} + 8 \text{ calendar} + 6 \text{ Fourier}$)
* **Full (Lag + Calendar + Rolling Stats)**: `30` features

---

## 11. RANDOM SEEDS & REPRODUCIBILITY AUDIT

### Explicitly Seeded Components:
* `RandomForestRegressor(random_state=42)` → [train_models.py:36](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L36), [hyperparameter_tuning.py:40](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L40)
* `XGBRegressor(random_state=42)` → [train_models.py:47](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L47), [hyperparameter_tuning.py:65](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L65), [evaluate.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L90)
* `LGBMRegressor(random_state=42)` → [train_models.py:58](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L58)
* `CatBoostRegressor(random_seed=42)` → [train_models.py:71](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_models.py#L71)
* `IsolationForest(random_state=42)` → [anomaly_detection.py:18](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/anomaly_detection.py#L18)
* `MLPRegressor(random_state=42)` → [train_lstm.py:91](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_lstm.py#L91), [train_gru.py:90](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_gru.py#L90)
* `RandomizedSearchCV(random_state=42)` → [hyperparameter_tuning.py:45, 70](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/hyperparameter_tuning.py#L45)

### Missing Random Seeds:
* Global `np.random.seed(...)` or `random.seed(...)`: **NOT set** at entry points.
* TensorFlow Keras random seed: `tf.random.set_seed(...)` is **NOT set** in `train_lstm.py`, `train_gru.py`, or `deep_models.py`.

---

## 12. SOFTWARE ENVIRONMENT

### Package Versions in `requirements.txt` ([requirements.txt](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/requirements.txt#L1-L16)):
* `pandas>=2.0.0`
* `numpy>=1.24.0`
* `scikit-learn>=1.2.0`
* `xgboost>=2.0.0`
* `lightgbm>=4.0.0`
* `catboost>=1.2.0`
* `tensorflow>=2.12.0`
* `matplotlib>=3.7.0`
* `seaborn>=0.12.0`
* `plotly>=5.15.0`
* `flask>=3.0.0`
* `sqlalchemy>=2.0.0`
* `werkzeug>=3.0.0`
* `reportlab>=4.0.0`
* `h5py>=3.8.0`
* `shap>=0.42.0`

### Exact Runtime Environment Captured in `models/reproducibility.json` ([reproducibility.json:262-269](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/reproducibility.json#L262-L269)):
* **Python**: `3.10.11`
* **Platform**: `win32`
* **Scikit-learn**: `1.6.1`
* **XGBoost**: `3.2.0`
* **Pandas**: `2.3.3`
* **NumPy**: `2.2.6`

### Research Packages Not Pinned in `requirements.txt`:
* `statsmodels`: **Version not pinned in repository** (used in `train_arima.py` and `train_sarima.py`, but omitted from `requirements.txt`).
* `scipy`: **Version not pinned in repository** (used in `evaluate.py` for DM test, omitted from `requirements.txt`).

---

## 13. HARDWARE & EXECUTION ENVIRONMENT

* **Hardware environment NOT FOUND IN REPOSITORY.** (No CPU model, GPU model, RAM capacity, CUDA version, or cloud instance tier is documented in the code, logs, or README).

---

## 14. PREDICTION INTERVALS & UNCERTAINTY QUANTIFICATION

* **Method**: **Empirical Residual Quantile Calibration on Holdout Split** with **Physical Non-Negativity Zero-Clipping** ([evaluate.py:36-76](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/evaluate.py#L36-L76), [uncertainty.py:1-42](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/uncertainty.py#L1-L42)).
* **Calibration / Evaluation Data Partition**:
  * Holdout test set ($7,918$ hours) is split 50/50:
    * Calibration subset: First $3,959$ hours (`y_true[:half_idx]`)
    * Evaluation subset: Second $3,959$ hours (`y_true[half_idx:]`)
* **Quantile Calibration** (on calibration residuals $e = y - \hat{y}$):
  * Lower quantile ($\alpha/2 = 2.5\%$): $q_{\text{lower}} = -0.9832\text{ kW}$
  * Upper quantile ($1 - \alpha/2 = 97.5\%$): $q_{\text{upper}} = +1.2206\text{ kW}$
* **Evaluation Bounds Formulation**:
  * Lower bound: $\max(0.0, \hat{y} + q_{\text{lower}}) = \max(0.0, \hat{y} - 0.9832)$
  * Upper bound: $\hat{y} + q_{\text{upper}} = \hat{y} + 1.2206$
* **Validation Results** ([uncertainty_validation.json](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/models/uncertainty_validation.json#L1-L15)):
  * Nominal Target Coverage: **$95.0\%$** ($\alpha = 0.05$)
  * Empirical Evaluated Coverage: **$97.07\%$**
  * Unclipped Fixed Interval Width: $q_{\text{upper}} - q_{\text{lower}} = 1.2206 - (-0.9832) = \mathbf{2.2038\text{ kW}}$
  * Zero-Clipped Average Interval Width: $\text{mean}(\text{upper} - \text{lower}) = \mathbf{1.9341\text{ kW}} \approx \mathbf{1.93\text{ kW}}$

---

## 15. SHAP & EXPLAINABILITY CONFIGURATION

* **Library**: `shap>=0.42.0`
* **Explainer Architecture**:
  * `shap.TreeExplainer(model)` in [explainability.py:63](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/explainability.py#L63)
  * Native XGBoost C++ pred_contribs TreeSHAP in [generate_ieee_figures.py:385-388](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/generate_ieee_figures.py#L385-L388): `booster.predict(xgb.DMatrix(X_eval), pred_contribs=True)`
* **Model Explained**: XGBoost Regressor (`models/xgboost.pkl`).
* **Evaluation Data for Global SHAP**: The full independent evaluation subset ($3,959$ samples).
* **Summary Plot Background Data**: $200$ samples from test set (`X_test.iloc[:200]`).
* **Global Importance Metric**: Mean absolute SHAP values across evaluation samples ($\frac{1}{N}\sum |\phi_i|$). The final bias column is strictly excluded from feature ranking.
* **Local Explanation Engine**: `generate_human_explanation()` in [explainability.py:14-54](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/explainability.py#L14-L54) translates local SHAP and feature thresholds into human-readable text drivers.

---

## 16. RECOMMENDATION ENGINE & CARBON ACCOUNTING

From [carbon_footprint.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/carbon_footprint.py#L1-L44) and [recommendation_engine.py](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/recommendation_engine.py#L1-L74):

### Constants & Empirical Factors:
* **Grid Carbon Emission Factor**: `0.385 kg CO2e / kWh` ([carbon_footprint.py:10](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/carbon_footprint.py#L10), [recommendation_engine.py:10](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/recommendation_engine.py#L10))
  * **Source Citation**: European Environment Agency (EEA) / Ecoinvent 3.9 Benchmark European Grid Mix Average.
* **Electricity Tariff**: `$0.16 / kWh` ([recommendation_engine.py:10](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/recommendation_engine.py#L10))
* **Tree CO2 Absorption Factor**: `21.77 kg CO2` per mature tree per year (US EPA Greenhouse Gas Equivalencies, [carbon_footprint.py:11](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/carbon_footprint.py#L11)).
* **Passenger Car Miles Factor**: `2.48 miles / kg CO2` ([carbon_footprint.py:31](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/carbon_footprint.py#L31)).

### Mathematical Formulations:
* **Estimated Cost Savings**: $\text{Monthly Cost Saved (\$) } = \text{Monthly kWh Saved} \times \$0.16$
* **Estimated Carbon Reductions**: $\text{Monthly CO}_2\text{ Saved (kg) } = \text{Monthly kWh Saved} \times 0.385\text{ kg CO}_2/\text{kWh}$
* **Recommendation Rules**:
  * `REC-01 (Peak Shifting)`: Triggered when `current_pred_kwh > 1.5` or `peak_usage_pct > 0.35`. Monthly kWh saved $= \text{current\_pred} \times 0.25 \times 2.0 \times 30 \times 0.15$.
  * `REC-02 (Standby Vampire Load)`: Monthly standby kWh saved $= 0.12 \text{ kW} \times 8 \text{ hrs} \times 30 \text{ days} = 28.8\text{ kWh}$.
  * `REC-03 (HVAC Setpoint)`: Monthly HVAC kWh saved $= \text{current\_pred} \times 0.18 \times 24 \times 30 \times 0.10$.

---

## 17. FINAL RESULTS VALIDATION

Comparison of paper values against repository single source of truth artifacts:

| Experiment / Metric Dimension | Paper Stated Value | Repository Exact Value | Match? | Evidence File & Line / Key |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost MAE** | 0.3269 kW | 0.3269 | **YES** | `models/model_metrics.json:21` |
| **XGBoost RMSE** | 0.4786 kW | 0.4786 | **YES** | `models/model_metrics.json:22` |
| **XGBoost MSE** | 0.2291 kW² | 0.2291 | **YES** | `models/model_metrics.json:23` |
| **XGBoost MAPE** | 41.22% | 41.22% | **YES** | `models/model_metrics.json:24` |
| **XGBoost R²** | 0.6198 | 0.6198 | **YES** | `models/model_metrics.json:25` |
| **Random Forest RMSE** | 0.4846 kW | 0.4846 | **YES** | `models/model_metrics.json:13` |
| **GRU RMSE** | 0.5123 kW | 0.5123 | **YES** | `models/model_metrics.json:40` |
| **Linear Regression RMSE** | 0.5143 kW | 0.5143 | **YES** | `models/model_metrics.json:4` |
| **LSTM RMSE** | 0.5180 kW | 0.5180 | **YES** | `models/model_metrics.json:31` |
| **ARIMA RMSE** | 0.8530 kW | 0.8530 | **YES** | `models/model_metrics.json:49` |
| **SARIMA RMSE** | 1.5060 kW | 1.5060 | **YES** | `models/model_metrics.json:58` |
| **Ablation: Lag Only RMSE** | 0.5126 kW | 0.5126 | **YES** | `models/ablation_study.json:6` |
| **Ablation: Lag + Calendar RMSE**| 0.4788 kW | 0.4788 | **YES** | `models/ablation_study.json:19` |
| **Ablation: Full Feature RMSE** | 0.4786 kW | 0.4786 | **YES** | `models/ablation_study.json:45` |
| **Diebold-Mariano Statistic** | -4.3465 | -4.3465 | **YES** | `models/significance_test.json:4` |
| **Diebold-Mariano p-value** | $p < 0.001$ ($1.38 \times 10^{-5}$) | $1.3832 \times 10^{-5}$ | **YES** | `models/significance_test.json:5-6` |
| **PI Empirical Coverage** | 97.07% | 97.07% | **YES** | `models/uncertainty_validation.json:4` |
| **PI Clipped Average Width** | 1.93 kW | 1.9341 kW | **YES** | `models/uncertainty_validation.json:5` |
| **PI Unclipped Fixed Width** | 2.20 kW | 2.2038 kW | **YES** | `models/uncertainty_validation.json:7` |

---

# 18. FINAL STRUCTURED REPORT FOR IEEE MANUSCRIPT

## A. CONFIRMED VALUES FOUND

| Item | Parameter | Exact Value | File | Function / Class |
| :--- | :--- | :--- | :--- | :--- |
| **XGBoost** | `n_estimators` | `150` | `src/train_models.py:46` | `train_xgboost()` |
| **XGBoost** | `learning_rate` | `0.05` | `src/train_models.py:46` | `train_xgboost()` |
| **XGBoost** | `max_depth` | `6` | `src/train_models.py:46` | `train_xgboost()` |
| **XGBoost** | `subsample` | `0.8` | `src/train_models.py:47` | `train_xgboost()` |
| **XGBoost** | `colsample_bytree` | `0.8` | `src/train_models.py:47` | `train_xgboost()` |
| **XGBoost** | `random_state` | `42` | `src/train_models.py:47` | `train_xgboost()` |
| **XGBoost** | `n_jobs` | `-1` | `src/train_models.py:47` | `train_xgboost()` |
| **Random Forest** | `n_estimators` | `100` | `src/train_models.py:36` | `train_random_forest()` |
| **Random Forest** | `max_depth` | `12` | `src/train_models.py:36` | `train_random_forest()` |
| **Random Forest** | `random_state` | `42` | `src/train_models.py:36` | `train_random_forest()` |
| **Linear Regression** | `fit_intercept` | `True` | `models/reproducibility.json:80` | `LinearRegression` |
| **LSTM** | `sequence_length` | `24` | `src/feature_engineering.py:150` | `create_lstm_sequences()` |
| **LSTM** | `hidden_units` | `[64, 32, 16, 1]` | `src/train_lstm.py:51-55` | `train_lstm_pipeline()` |
| **LSTM** | `dropout` | `0.2` | `src/train_lstm.py:52` | `train_lstm_pipeline()` |
| **LSTM** | `optimizer` | `Adam (lr=0.001)` | `src/train_lstm.py:58` | `train_lstm_pipeline()` |
| **LSTM** | `batch_size` | `32` | `src/train_lstm.py:65` | `train_lstm_pipeline()` |
| **LSTM** | `epochs` | `30` | `src/train_lstm.py:64` | `train_lstm_pipeline()` |
| **LSTM** | `early_stopping` | `patience=10, monitor='val_loss'` | `src/train_lstm.py:59` | `train_lstm_pipeline()` |
| **GRU** | `sequence_length` | `24` | `src/feature_engineering.py:150` | `create_lstm_sequences()` |
| **GRU** | `hidden_units` | `[64, 32, 16, 1]` | `src/train_gru.py:51-55` | `train_gru_pipeline()` |
| **GRU** | `dropout` | `0.2` | `src/train_gru.py:52` | `train_gru_pipeline()` |
| **GRU** | `optimizer` | `Adam (lr=0.001)` | `src/train_gru.py:58` | `train_gru_pipeline()` |
| **GRU** | `batch_size` | `32` | `src/train_gru.py:66` | `train_gru_pipeline()` |
| **GRU** | `epochs` | `30` | `src/train_gru.py:65` | `train_gru_pipeline()` |
| **ARIMA (in code)** | `order` | `(2, 1, 2)` | `src/train_arima.py:32` | `train_arima_pipeline()` |
| **SARIMA (in code)**| `order, seasonal_order` | `(1,1,1), (1,0,1,24)` | `src/train_sarima.py:30` | `train_sarima_pipeline()` |
| **Dataset Split** | `split_date` | `'2010-01-01'` | `src/feature_engineering.py:126` | `prepare_train_test_data()` |
| **Dataset Split** | `train_samples` | `26503` | `models/reproducibility.json:64` | `train_test_split` |
| **Dataset Split** | `test_samples` | `7918` | `models/reproducibility.json:65` | `train_test_split` |
| **Prediction Interval** | `calibration_samples`| `3959` | `src/evaluate.py:45-75` | `validate_prediction_intervals()` |
| **Prediction Interval** | `evaluation_samples` | `3959` | `src/evaluate.py:45-75` | `validate_prediction_intervals()` |
| **Prediction Interval** | $q_{\text{lower}}, q_{\text{upper}}$ | `-0.9832 kW, +1.2206 kW` | `src/evaluate.py:50-51` | `validate_prediction_intervals()` |
| **Prediction Interval** | `empirical_coverage` | `97.07%` | `models/uncertainty_validation.json:4` | `uncertainty_validation` |
| **Prediction Interval** | `clipped_avg_width` | `1.9341 kW` | `models/uncertainty_validation.json:5` | `uncertainty_validation` |
| **Diebold-Mariano** | `DM_statistic` | `-4.3465` | `src/evaluate.py:16-34` | `diebold_mariano_test()` |
| **Diebold-Mariano** | `p_value` | `1.3832e-05` ($p < 0.001$) | `src/evaluate.py:32-34` | `diebold_mariano_test()` |
| **Grid Carbon Factor**| `GRID_CARBON_INTENSITY`| `0.385 kg CO2e/kWh` | `src/carbon_footprint.py:10` | `CarbonFootprintCalculator` |
| **Electricity Tariff**| `electricity_rate` | `$0.16 / kWh` | `src/recommendation_engine.py:10`| `SmartRecommendationEngine` |

---

## B. PAPER-RELEVANT CONFIGURATION SUMMARY

* **Linear Regression**: Ordinary Least Squares baseline fitting all 30 unscaled engineered features with intercept enabled.
* **Random Forest**: 100 estimators, max depth 12, random state 42, all other parameters default.
* **XGBoost**: 150 estimators, learning rate 0.05, max depth 6, subsample 0.8, colsample_bytree 0.8, random state 42.
* **ARIMA / SARIMA**: Hardcoded order benchmarks trained on the most recent 1,000–2,000 training hours to produce rolling out-of-sample multistep baselines.
* **Feature Engineering**: Strict 30-feature vector preventing concurrent telemetry leakage (5 autoregressive lags, 8 rolling window metrics on $y_{t-1}$, 3 EWMA metrics on $y_{t-1}$, 6 daily/weekly Fourier harmonics, 8 calendar indicators).
* **Missing-Value Handling**: Dual-stage imputation using `ffill().bfill()` on 1-minute telemetry before 1-hour mean resampling, followed by `ffill().bfill()` post-resampling. Initial 168 rows dropped for lag initialization ($34,421$ valid samples).
* **Anomaly Detection**: Multi-algorithmic suite (Isolation Forest, One-Class SVM) paired with a 3-sigma and heuristic load-shift screening engine.
* **Prediction Intervals**: 50/50 split of holdout test data; 3,959 calibration hours calibrate residual quantiles ($-0.9832\text{ kW}, +1.2206\text{ kW}$), achieving $97.07\%$ empirical coverage with physical zero-clipping at $0.0\text{ kW}$.
* **SHAP**: Exact TreeSHAP calculation across 3,959 evaluation samples to generate mean absolute attribution and dynamic natural language drivers.
* **Recommendation & Carbon Accounting**: Decisions supported by financial formulas ($\$0.16/\text{kWh}$) and carbon factors ($0.385\text{ kg CO}_2/\text{kWh}$, EEA / Ecoinvent 3.9).

---

## C. MISSING INFORMATION (NOT FOUND IN REPOSITORY)

1. **Hardware Specifications**: CPU model, GPU model, RAM capacity, and CUDA toolkit version are **NOT FOUND IN REPOSITORY**.
2. **ARIMA Order Selection Optimization**: AIC, BIC, ACF/PACF, grid search, or `auto_arima` scripts are **NOT FOUND IN REPOSITORY**.
3. **SARIMA Order Selection Optimization**: Formal grid search or statistical order selection code for $(1,1,1)(1,1,1)_{24}$ is **NOT FOUND IN REPOSITORY**.
4. **Local Outlier Factor (LOF) Model Instantiation**: LOF class is imported in `anomaly_detection.py:4`, but initialization, tuning, and fitting code is **NOT FOUND IN REPOSITORY**.
5. **Exact Pinned Versions for Statsmodels & SciPy**: Unpinned and absent from `requirements.txt`.
6. **Global Seeds**: `random.seed()`, `np.random.seed()`, and `tf.random.set_seed()` are **NOT FOUND IN SCRIPT ENTRY POINTS**.

---

## D. POTENTIAL PAPER–CODE MISMATCHES & CODE VARIANCES

| Paper Statement | Repository Evidence | Match? | Explanation |
| :--- | :--- | :---: | :--- |
| **ARIMA Order**<br>`ARIMA(1, 1, 1)` | `ARIMA(sample_train, order=(2, 1, 2))` in [train_arima.py:32](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_arima.py#L32), but `reproducibility.json:83` lists `[1, 1, 1]` | **VARIATION** | `train_arima.py` script executes `(2, 1, 2)`, while the metadata manifest and paper text state `(1, 1, 1)`. |
| **SARIMA Order**<br>`SARIMA(1,1,1)(1,1,1)₂₄` | `SARIMAX(..., order=(1,1,1), seasonal_order=(1,0,1,24))` in [train_sarima.py:30](file:///c:/Users/tejes/power%20project/Power_Consumption_Forecasting/src/train_sarima.py#L30) | **VARIATION** | `train_sarima.py` sets seasonal difference $D=0$, whereas paper/metadata states $D=1$. |
| **XGBoost max_depth**<br>`max_depth=6` vs `max_depth=4` | `train_models.py` uses `max_depth=6`; `best_params.json` stores `max_depth=4` | **RESOLVED** | Main training and ablation evaluations explicitly used `max_depth=6`. |
| **LOF Anomaly Detection**<br>Paper states LOF is used | `anomaly_detection.py:4` imports LOF but never instantiates or executes it | **MISMATCH** | LOF was imported but anomaly screening relies on Isolation Forest, One-Class SVM, and 3-sigma heuristics. |
| **AIC / BIC ARIMA Selection**<br>Claim of AIC order selection | No AIC calculation or grid search exists | **UNSUPPORTED** | Orders were manually assigned. Do not claim statistical AIC minimization unless run externally. |

---

## E. VALUES SAFELY REPORTABLE IN IEEE PAPER

* **Dataset Figures**: $2,075,259$ raw 1-minute records $\rightarrow$ $34,589$ hourly mean records $\rightarrow$ $34,421$ valid samples after 168h lag drop.
* **Chronological Split**: $26,503$ train samples (`2006-12-23` to `2009-12-31`), $7,918$ test samples (`2010-01-01` to `2010-11-26`).
* **Feature Vector**: Exact 30 features (8 calendar, 5 autoregressive lags, 8 rolling metrics on $y_{t-1}$, 3 EWMA metrics on $y_{t-1}$, 6 Fourier harmonics).
* **XGBoost Configuration**: $N_{\text{est}}=150$, $\eta=0.05$, $\text{depth}=6$, $\text{subsample}=0.8$, $\text{colsample}=0.8$, seed=42.
* **XGBoost Frozen Metrics**: MAE = $0.3269\text{ kW}$, RMSE = $0.4786\text{ kW}$, MSE = $0.2291\text{ kW}^2$, MAPE = $41.22\%$, $R^2 = 0.6198$.
* **Diebold-Mariano Significance**: $DM = -4.3465$, $p = 1.38 \times 10^{-5}$ ($p < 0.001$).
* **Prediction Interval Validation**: $97.07\%$ empirical coverage on 3,959 unseen evaluation hours, $1.93\text{ kW}$ zero-clipped average width, $2.20\text{ kW}$ unclipped width, residual quantiles $[-0.9832\text{ kW}, +1.2206\text{ kW}]$.
* **Ablation Performance**: Lag-only (5 feats: RMSE $0.5126\text{ kW}$, $R^2 0.5639$), Lag+Calendar (19 feats: RMSE $0.4788\text{ kW}$, $R^2 0.6194$), Full (30 feats: RMSE $0.4786\text{ kW}$, $R^2 0.6198$).
* **Carbon & Tariff Parameters**: $0.385\text{ kg CO}_2/\text{kWh}$ (EEA / Ecoinvent 3.9 EU average benchmark), $\$0.16/\text{kWh}$.

---

## F. VALUES / CLAIMS THAT MUST NOT BE CLAIMED

1. **DO NOT claim ARIMA or SARIMA orders were derived via AIC/BIC/Auto-ARIMA grid search** (The repository contains no order search code; orders are hardcoded).
2. **DO NOT claim LOF was fitted or benchmarked in the experiment** (LOF is only imported as a module import and never instantiated or evaluated).
3. **DO NOT claim XGBoost utilized early stopping** (No early stopping callback or validation set was passed to XGBoost).
4. **DO NOT claim deep models were trained with fixed TensorFlow seeds** (`tf.random.set_seed()` was not specified).
5. **DO NOT claim features were normalized with StandardScaler** (`MinMaxScaler` was used).
6. **DO NOT claim specific CPU/GPU models or training execution hardware** unless documented from your local physical machine.

---

## G. TOP 10 FINDINGS FOR PAPER REPRODUCIBILITY

1. **Leakage Control Is Strictly Verified**: All rolling window and EWMA features are calculated strictly on `df['Global_active_power'].shift(1)`, and all concurrent telemetry is explicitly excluded.
2. **Exact Dataset Lineage**: Dropping the maximum lag of 168 hours from 34,589 hourly records yields exactly 34,421 records ($26,503$ train + $7,918$ test).
3. **Dual-Stage Imputation**: Missing values are imputed using forward-fill followed by backward-fill both before and after hourly resampling.
4. **Purely Deterministic Fourier Features**: Harmonics for 24h ($k=1,2$) and 168h ($k=1$) are computed strictly from chronological step indices, with zero target leakage.
5. **Independent Prediction Interval Calibration**: The $97.07\%$ coverage is derived from an independent 50/50 calibration/evaluation split of the holdout test partition ($3,959$ calibration hours, $3,959$ evaluation hours).
6. **Physical Non-Negativity Zero-Clipping**: The difference between the unclipped interval width ($2.20\text{ kW}$) and the reported average width ($1.93\text{ kW}$) is the application of $\max(0.0, \hat{y} + q_{\text{lower}})$.
7. **Statistically Significant Error Differential**: The Diebold-Mariano test between XGBoost and Random Forest is statistically significant ($DM = -4.3465, p = 1.38 \times 10^{-5}$).
8. **Statistical Anomaly Screening vs Heuristic Detection**: `anomaly_detection.py` initializes Isolation Forest and One-Class SVM ($\text{contamination}=0.03$), but executes 3-sigma and load-collapse heuristics in runtime.
9. **ARIMA / SARIMA Discrepancy**: Clarify whether ARIMA is $(2,1,2)$ or $(1,1,1)$ and whether SARIMA seasonal differencing is $D=0$ or $D=1$, noting that statistical baselines were trained on recent windows (1,000–2,000 hrs).
10. **Single Source of Truth Manifest**: All reported numerical metrics in the paper match `models/reproducibility.json`, `models/model_metrics.json`, `models/significance_test.json`, and `models/uncertainty_validation.json`.