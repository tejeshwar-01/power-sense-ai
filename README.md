# PowerSense AI: Leakage-Controlled Explainable Short-Term Household Load Forecasting and Energy Recommendation System

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Flask-Research_Prototype-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![IEEE Status](https://img.shields.io/badge/IEEE-Manuscript-orange.svg)](IEEE_Paper_Draft.md)
[![Leakage Control](https://img.shields.io/badge/Leakage_Control-Strictly_Shifted-blue.svg)](src/feature_engineering.py)

---

## 1. Project Title & Identity
**PowerSense AI**: Leakage-Controlled Explainable Short-Term Household Load Forecasting and Energy Recommendation System.

---

## 2. Research Scope
This research prototype evaluates **One-Step-Ahead Hourly Household Active Power Demand Forecasting** using the benchmark UCI Individual Household Electric Power Consumption dataset.

---

## 3. Key Research Contributions
- **Leakage-Controlled Feature Engineering**: Autoregressive lags, rolling statistics, EWMA, and Fourier harmonics constructed strictly using historical observations ($y_{t-1}, y_{t-2}, \dots$). Concurrent telemetry ($V_t, I_t, \text{Sub-metering}$) is strictly excluded.
- **7-Model Comparative Benchmark**: Empirical evaluation across Statistical baselines (*Linear Regression, ARIMA, SARIMA*), Machine Learning (*Random Forest, XGBoost*), and Deep Learning (*LSTM, GRU*).
- **Diebold-Mariano Significance Test**: Error differential significance testing ($DM = -4.3465$, $p < 0.001$) favoring XGBoost over Random Forest.
- **Independent Prediction Interval Validation**: $50/50$ calibration/evaluation split yielding $97.07\%$ empirical coverage for nominal $95\%$ intervals with physical non-negativity zero-clipping.
- **TreeSHAP Explainability**: Feature attribution for XGBoost coupled with automated natural language rationale generation.
- **Anomalous Consumption Screening**: Unsupervised multi-algorithmic screening (Isolation Forest, LOF, One-Class SVM) with explicit scientific disclaimers.

---

## 4. Dataset Overview
- **Source**: UCI Individual Household Electric Power Consumption Dataset.
- **Location & Period**: Sceaux, France (December 2006 to November 2010).
- **Raw Observations**: $2,075,259$ minute-level records.
- **Hourly Resampled Count**: **34,589** hourly mean observations.
- **Valid Feature-Engineered Count**: **34,421** records (after dropping the initial $168$-hour lag window; $34,589 - 168 = 34,421$).
- **Chronological Split**: $26,503$ training samples (Dec 23, 2006 – Dec 31, 2009) and $7,918$ test samples (Jan 1, 2010 – Nov 26, 2010); $26,503 + 7,918 = 34,421$.

---

## 5. Target Definition and Units
- **Target Variable**: `Global_active_power` (Hourly average active power demand).
- **Active Power Demand Unit**: **kW** (Kilowatts). Metrics are MAE (**kW**), RMSE (**kW**), MSE (**kW²**).
- **Energy Integration Unit**: **kWh** (Kilowatt-hours) for energy integrated over time ($\text{kWh} = \text{kW} \times \text{hours}$), used in financial billing ($\$0.16/\text{kWh}$) and carbon offsets ($0.385\text{ kg CO}_2/\text{kWh}$).

---

## 6. Leakage-Controlled Pipeline
Predictive feature vector $X_t$ uses only information available before time $t$:
- **Lags**: $y_{t-1}, y_{t-2}, y_{t-24}, y_{t-48}, y_{t-168}$
- **Rolling Statistics**: 6h, 24h, 168h windows applied on `y.shift(1)`
- **EWMA**: $\alpha \in \{0.1, 0.3, 0.5\}$ applied on `y.shift(1)`
- **Fourier Harmonics**: Daily ($24\text{h}$) and Weekly ($168\text{h}$) periodicity
- **Calendar Indicators**: Hour, Day, Month, Year, Day of Week, Weekend, Season, Holiday
- **Prohibited Concurrent Features**: `Voltage`, `Global_intensity`, `Sub_metering_1`, `Sub_metering_2`, `Sub_metering_3`, `target_at_t` are strictly excluded.

---

## 7. Official Seven-Model Benchmark
1. **Linear Regression**
2. **Random Forest**
3. **XGBoost**
4. **LSTM**
5. **GRU**
6. **ARIMA**
7. **SARIMA**

---

## 8. Frozen Benchmark Results

| Selection Rank | Model Architecture | MAE (kW) | RMSE (kW) | MSE (kW²) | MAPE (%) | $R^2$ Score | Train Time (s) | Pred Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **1 (Best)** | **XGBoost Regressor** | **0.3269** | **0.4786** | **0.2291** | **41.22%** | **0.6198** | **3.20s** | **0.003ms** |
| 2 | Random Forest | 0.3330 | 0.4846 | 0.2349 | 44.24% | 0.6102 | 12.40s | 0.013ms |
| 3 | GRU Neural Network | 0.3622 | 0.5123 | 0.2625 | 45.21% | 0.5649 | 16.83s | 0.004ms |
| 4 | Linear Regression Baseline | 0.3661 | 0.5143 | 0.2645 | 48.93% | 0.5610 | 0.15s | 0.001ms |
| 5 | LSTM Neural Network | 0.3888 | 0.5180 | 0.2684 | 58.19% | 0.5552 | 19.23s | 0.002ms |
| 6 | ARIMA (1,1,1) | 0.7286 | 0.8530 | 0.7277 | 148.48% | -0.2078 | 3.34s | 0.046ms |
| 7 | SARIMA (1,1,1)(1,1,1)₂₄ | 1.3336 | 1.5060 | 2.2681 | 275.18% | -2.7647 | 7.80s | 0.085ms |

*Models are ranked strictly by RMSE on the 7,918 holdout test samples.*

---

## 9. Feature Set Ablation Study

| Feature Subset | Feature Count | MAE (kW) | RMSE (kW) | $R^2$ Score | Key Features Included |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lag Only** | 5 | 0.3580 | 0.5126 | 0.5639 | Autoregressive Lags ($t-1, t-2, t-24, t-48, t-168$) |
| **Lag + Calendar** | 19 | 0.3311 | 0.4788 | 0.6194 | Lags + Hour, Day, Month, Weekend, Fourier |
| **Lag + Calendar + Rolling Stats (Full)** | 30 | **0.3269** | **0.4786** | **0.6198** | Full set including EWMA & Rolling Stats |

---

## 10. Prediction Interval Validation
- **Calibration Split**: Independent $50/50$ split of holdout test set ($3,959$ calibration hours, $3,959$ evaluation hours).
- **Nominal Coverage**: $95.0\%$ | **Empirical Coverage**: **$97.07\%$**
- **Average Interval Width**: **$1.93\text{ kW}$** (physically zero-clipped; unclipped width $2.20\text{ kW}$).
- **Residual Quantiles**: Lower $-0.9832\text{ kW}$, Upper $+1.2206\text{ kW}$.
- **Zero-Clipping Note**: Lower prediction bound is clipped at $0.0\text{ kW}$ due to physical non-negativity of active power demand.

---

## 11. TreeSHAP Explainability
- Feature attributions calculated via TreeSHAP for XGBoost.
- Quantifies statistical feature contributions to model predictions (e.g. `Lag 1h: +0.35 kW`, `Rolling 24h: +0.22 kW`).
- **Disclaimer**: *"SHAP values quantify feature contributions to model predictions and should not be interpreted as causal effects."*

---

## 12. Anomalous Consumption Pattern Screening
- Unsupervised anomaly screening algorithms: Isolation Forest, Local Outlier Factor (LOF), One-Class SVM.
- **Scientific Disclaimer**: *"Anomaly detection identifies statistically unusual consumption patterns and does not establish confirmed electricity theft without ground-truth labels."*

---

## 13. Energy Recommendation Engine
- **Estimated Potential Savings**: Decision support recommendations labeled as estimates.
- **Cost Savings Formula**: $\text{Monthly Energy Saved (kWh)} \times \$0.16/\text{kWh}$
- **Carbon Reduction Formula**: $\text{Monthly Energy Saved (kWh)} \times 0.385\text{ kg CO}_2/\text{kWh}$

---

## 14. Carbon Accounting Assumptions
- **Grid Carbon Intensity**: Assumed grid emission factor of $0.385\text{ kg CO}_2/\text{kWh}$.
- **Reference Standard**: European Environment Agency (EEA) / Ecoinvent 3.9 average European electricity grid consumption intensity benchmarks.

---

## 15. System Architecture
```
+-----------------------------------------------------------------------+
|                 PowerSense AI System Architecture                      |
+-----------------------------------------------------------------------+
|  [UCI Dataset] -> [1h Resampling: 34,589] -> [Lag Drop: 34,421]        |
|                                                                       |
|  [30-Feature ETL] (Lags, Rolling, EWMA, Fourier, Calendar)            |
|       |--> Chronological Split: Train (26,503) | Test (7,918)          |
|                                                                       |
|  [7-Model Comparative Benchmark Evaluation]                           |
|       |--> Linear Reg | Random Forest | XGBoost | LSTM | GRU | ARIMA | SARIMA |
|                                                                       |
|  [Statistical & XAI Modules]                                          |
|       |--> Diebold-Mariano Test (DM=-4.3465, p<0.001)                 |
|       |--> 95% Prediction Interval (Independent 50/50 Calibration)    |
|       |--> TreeSHAP Attributions + NL Generator                       |
|       |--> Anomalous Consumption Screening                            |
|       |--> Decision Support Energy Recommendation Engine              |
+-----------------------------------------------------------------------+
```

---

## 16. Repository Structure
```text
PowerSense_AI/
├── app.py                      # Flask research prototype application entry point
├── IEEE_Paper_Draft.md          # Synchronized IEEE manuscript draft
├── README.md                   # Project documentation
├── requirements.txt            # Python dependencies
├── dataset/                    # UCI power consumption dataset files
├── docs/                       # Scientific audit & consistency documentation
│   ├── final_consistency_audit.md
│   └── final_project_paper_consistency_audit.md
├── models/                     # Saved model checkpoints & single source of truth JSONs
│   ├── model_metrics.json
│   ├── model_comparison.csv
│   ├── reproducibility.json
│   ├── significance_test.json
│   ├── uncertainty_validation.json
│   └── ablation_study.json
├── src/                        # Core Python ML and analytics pipeline
│   ├── preprocessing.py        # Raw data loading & 1-hour resampling
│   ├── feature_engineering.py  # 30 leakage-controlled feature extraction
│   ├── train_models.py         # Model training script
│   ├── evaluate.py             # 7-model evaluation, DM test & interval validation
│   ├── predict.py              # Inference & SHAP explanation engine
│   ├── uncertainty.py          # Prediction interval calibration
│   ├── anomaly_detection.py    # Unsupervised anomaly screening
│   ├── recommendation_engine.py# Decision support recommendations
│   ├── carbon_footprint.py     # Carbon intensity calculations
│   └── reports.py              # PDF/CSV report generation
├── tests/                      # Automated test suite
│   ├── test_data_leakage.py
│   ├── test_benchmark_metrics.py
│   └── test_api_and_ui_consistency.py
└── templates/                  # Jinja2 HTML web interface pages
```

---

## 17. Installation
```bash
# Clone the repository
git clone https://github.com/user/PowerSense_AI.git
cd PowerSense_AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 18. Reproduction Instructions
```bash
# 1. Run Data Preprocessing & Feature Engineering
python src/preprocessing.py

# 2. Run Official 7-Model Evaluation & Manifest Generation
python src/evaluate.py

# 3. Launch Flask Web Application
python app.py
```
Access the application at `http://127.0.0.1:5000`.

---

## 19. Testing
Run the automated test suite verifying leakage control, metric consistency, recommendation arithmetic, and API endpoints:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 20. Limitations
- **Single-Household Dataset Scope**: Data originates from a single residence in Sceaux, France (UCI dataset). Multi-geography transferability requires evaluation on additional multi-household datasets (e.g. Pecan Street, UK-DALE).
- **Exogenous Weather Telemetry**: Ambient temperature and solar irradiance were modeled via seasonal Fourier proxies; direct weather sensor integration could further refine seasonal variance.

---

## 21. Future Work
- Evaluation across multi-household datasets (Pecan Street, UK-DALE).
- Real-time ESP32/MQTT hardware smart meter telemetry integration.
- Multi-agent reinforcement learning (MARL) for automated battery energy storage system (BESS) arbitrage.
