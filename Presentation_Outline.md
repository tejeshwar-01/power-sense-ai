# B.Tech Project Seminar & Viva Presentation Outline
## Title: Machine Learning-Based Power Consumption Forecasting for Smart Energy Management

---

### Slide 1: Title Slide
- **Project Title:** Machine Learning-Based Power Consumption Forecasting for Smart Energy Management
- **Presenter:** Final Year B.Tech Student
- **Domain:** Artificial Intelligence, Smart Grid Analytics, Time-Series Load Forecasting
- **Key Deliverables:** Zero-Leakage Pipeline, 7 Model Benchmark, TimeSeriesSplit Tuning, SHAP XAI, Flask Web App, Research Paper Draft

---

### Slide 2: Problem Statement & Technical Audit
- **Grid Challenge:** Rapid urbanization and EV adoption lead to unpredictable load surges and distribution transformer overloads.
- **Data Leakage Audit:** Identified that using concurrent intensity ($I_t$) or voltage ($V_t$) to predict power ($P_t = V_t \cdot I_t$) causes artificial $R^2 > 0.99$ leakage.
- **Solution:** Designed a zero-leakage pipeline using strictly past historical lags ($y_{t-1}, y_{t-24}, y_{t-48}, y_{t-168}$) and temporal features.

---

### Slide 3: Objectives & Proposed Pipeline
- Convert high-frequency smart meter telemetry (1-minute resolution $\rightarrow$ Hourly averages).
- Implement strict chronological train/test split (Train: 2006–2009, Test: 2010).
- Optimize tree hyperparameters via `TimeSeriesSplit` cross-validation.
- Train and compare **Linear Regression**, **Random Forest**, **XGBoost**, **LSTM**, **GRU**, **ARIMA**, and **SARIMA**.
- Integrate **SHAP Explainable AI** for model decision attributions.
- Deploy an interactive **Flask Web Application** for real-time load forecasting.

---

### Slide 4: Dataset Description & Preprocessing
- **Dataset:** UCI Individual Household Electric Power Consumption Dataset.
- **Scale:** 2,075,259 raw minute observations (~133 MB).
- **Missing Values:** Imputed using forward and backward fill.
- **Hourly Resampling:** Converted into 34,589 clean hourly mean records.

---

### Slide 5: Feature Engineering System (Zero Leakage)
1. **Temporal Features:** Hour of day (0-23), Day of month, Month (1-12), Day of week (0-6), Weekend Flag, Season (0-3).
2. **Historical Lags:** `lag_1_hour`, `lag_24_hour`, `lag_48_hour`, `lag_168_hour`.
3. **Past Rolling Averages:** `rolling_mean_24`, `rolling_std_24`, `rolling_mean_168`.
4. **Scaler:** `MinMaxScaler` fitted exclusively on training set (Dec 2006 – Dec 2009).

---

### Slide 6: Model Architectures & Tuning
- **Statistical Baselines:** ARIMA(2,1,2) and SARIMA(1,1,1)x(1,0,1,24).
- **Machine Learning Models:**
  - *Linear Regression:* Baseline parametric regression.
  - *Random Forest:* Tuned 150 decision trees (`max_depth=8`, `min_samples_split=5`).
  - *XGBoost:* Tuned Gradient Boosted Trees (`n_estimators=150`, `max_depth=4`, `learning_rate=0.05`).
- **Deep Learning Architectures:**
  - *LSTM:* 2-layer sequential network (`LSTM 64 -> Dropout 0.2 -> LSTM 32 -> Dense 16 -> Output 1`).
  - *GRU:* 2-layer Gated Recurrent Unit network (`GRU 64 -> Dropout 0.2 -> GRU 32 -> Dense 16 -> Output 1`).

---

### Slide 7: Experimental Results & Model Benchmark
Evaluated on unseen test set (Jan 2010 – Nov 2010, 7,918 samples):

| Model Architecture | MAE (kWh) | RMSE (kWh) | MSE (kWh²) | MAPE (%) | $R^2$ Score | Train Time (s) | Pred Latency (ms) | Selection Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.3716 | 0.5260 | 0.2767 | 48.63% | 0.5407 | 0.15s | 0.001ms | Baseline |
| Random Forest | 0.3395 | 0.4942 | 0.2442 | 43.39% | 0.5971 | 12.40s | 0.012ms | 2 |
| **XGBoost Regressor** | **0.3385** | **0.4884** | **0.2385** | **43.22%** | **0.6102** | **3.20s** | **0.003ms** | 🏆 **1 (Best Model)** |
| LSTM Neural Net | 0.3888 | 0.5180 | 0.2683 | 50.65% | 0.5682 | 19.23s | 0.002ms | 4 |
| GRU Neural Net | 0.3622 | 0.5123 | 0.2624 | 47.12% | 0.5745 | 16.83s | 0.004ms | 3 |
| ARIMA | 0.7286 | 0.8530 | 0.7276 | 82.50% | -0.2078 | 3.34s | 0.031ms | Statistical Baseline |
| SARIMA | 1.3336 | 1.5060 | 2.2680 | 145.20% | -2.7634 | 7.80s | 0.054ms | Seasonal Baseline |

---

### Slide 8: Explainable AI (SHAP Feature Attribution)
- **Top Feature Contributions:**
  1. `lag_1_hour` & `rolling_mean_24` (Immediate past trend): $\approx 55\%$ influence.
  2. `lag_24_hour` (Daily cycle periodicity): $\approx 22\%$ influence.
  3. `hour` & `season` (Diurnal/seasonal cycle): $\approx 23\%$ influence.
- **Value:** Explains peak load triggers transparently to smart grid operators.

---

### Slide 9: Flask Web Application & Demo
- **Glassmorphism UI:** Modern dark mode interface with responsive grid layouts.
- **Batch CSV Upload:** Process smart meter CSV files for automated multi-hour forecasting.
- **Single Sequence Input Form:** Instant prediction with Chart.js forecast curves.
- **Analytics Dashboard:** View residual error distribution plots, SHAP feature importances, and training loss curves.

---

### Slide 10: Conclusion & Project Summary
- **Summary:** Built an audited, data-leakage-free load forecasting system achieving $R^2 = 0.6102$ and $\text{RMSE} = 0.4884\text{ kWh}$.
- **Future Improvements:** Integrating external weather telemetry (Temperature/Humidity) and Quantile Boosting for probabilistic uncertainty bounds.
