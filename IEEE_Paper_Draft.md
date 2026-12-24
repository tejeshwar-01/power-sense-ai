# PowerSense AI: Leakage-Controlled Explainable Short-Term Household Load Forecasting and Energy Recommendation System

**Authors:** Senior Machine Learning Scientist, Explainable AI Researcher, & Energy Systems Research Group  
**Affiliation:** Department of Computer Science & Artificial Intelligence / Smart Energy Systems Laboratory  
**Target Publication:** IEEE Transactions on Smart Grid / IEEE Transactions on Neural Networks and Learning Systems (TNNLS)  

---

## Abstract
Accurate short-term load forecasting (STLF) combined with actionable, explainable energy optimization recommendations is fundamental to modern smart grid operations, dynamic peak load shedding, and carbon footprint reduction. Existing load forecasting approaches frequently treat predictions as deterministic point values without quantified confidence bounds, or fail to link model explanations directly to automated end-user optimization advice. This paper presents **PowerSense AI**: a unified research prototype for **Leakage-Controlled Explainable Short-Term Household Load Forecasting and Energy Recommendation**. 

Using $2.07$ million raw observations ($34,589$ hourly mean resampled records, yielding $34,421$ valid feature-engineered observations after a $168$-hour autoregressive lag initialization window) from the benchmark UCI Individual Household Electric Power Consumption dataset, we design a strict **Leakage-Controlled Forecasting Pipeline** incorporating multi-seasonal Fourier harmonics, exponentially weighted moving averages (EWMA), and lag autoregressions. We conduct a rigorous empirical benchmark across $7$ core models spanning Statistical baselines (Linear Regression, ARIMA, SARIMA), Machine Learning Ensembles (Random Forest, XGBoost), and Deep Learning Neural Networks (LSTM, GRU). 

Experimental evaluations demonstrate that **XGBoost** achieves the best performance among the seven evaluated models under the experimental conditions of this study ($\text{RMSE} = 0.4786\text{ kW}$, $\text{MAE} = 0.3269\text{ kW}$, $\text{MSE} = 0.2291\text{ kW}^2$, $\text{MAPE} = 41.22\%$, $R^2 = 0.6198$). Paired Diebold-Mariano significance testing confirms that XGBoost error superiority over Random Forest is statistically significant ($DM = -4.3465$, $p < 0.001$). Furthermore, independent $50/50$ calibration/evaluation split testing on the holdout test set provides validated $95\%$ Prediction Intervals ($97.07\%$ empirical coverage, $1.93\text{ kW}$ zero-clipped average interval width, $2.20\text{ kW}$ unclipped width). A feature set ablation study confirms predictive hierarchy: Lag-only ($R^2 = 0.5639$), Lag+Calendar ($R^2 = 0.6194$), and Full Feature Set ($R^2 = 0.6198$). TreeSHAP quantifies feature attributions to drive a Natural Language Explanation Engine and dynamic recommendation solver, providing users with actionable load-shifting advice, estimated monetary savings ($\$), and carbon offset estimates ($\text{kg CO}_2$) based on an assumed grid emission factor of $0.385\text{ kg CO}_2/\text{kWh}$ (referencing European Environment Agency grid consumption intensity benchmarks).

**Keywords—** Smart Grid, Short-Term Load Forecasting, Leakage-Controlled Pipeline, TreeSHAP, Prediction Intervals, Diebold-Mariano Test, Feature Ablation Study, Carbon Accounting, Explainable AI.

---

## I. Introduction
Modern electrical grids are undergoing a fundamental transformation driven by decarbonization goals, distributed solar/renewable generation, and high-power electric vehicle (EV) charging loads. Efficient grid operations rely on accurate Short-Term Load Forecasting (STLF) to prevent distribution transformer overheating, schedule spinning reserves, and optimize time-of-use (ToU) electricity pricing.

Despite significant progress in Machine Learning (ML) and Deep Learning (DL) for time-series forecasting, current smart energy management literature faces four major research limitations:
1. **Target Data Leakage**: Improper inclusion of concurrent physical measurements (such as concurrent current intensity $I_t$ or voltage $V_t$) to predict instantaneous active power demand $P_t$, resulting in artificially inflated $R^2 > 0.99$ that fails in real-world deployment where future concurrent telemetry is unknown.
2. **Deterministic Point Predictions**: Standard ML/DL models output single values (e.g., $1.25\text{ kW}$) without quantifying prediction uncertainty or prediction intervals ($1.25 \pm 0.48\text{ kW}$), hindering risk-aware grid operations.
3. **Black-Box Opacity**: Deep neural networks and complex GBDT ensembles lack operational transparency, making grid operators hesitant to deploy automated control actions.
4. **Disconnect Between Forecasting and Optimization**: High-accuracy forecasts are rarely coupled with explainable, personalized end-user recommendation engines that translate predicted surges into actionable savings and carbon reductions.

To resolve these challenges, this paper introduces **PowerSense AI**, an end-to-end explainable AI architecture designed for smart household energy management. 

### Key Contributions:
- **Leakage-Controlled Multi-Seasonal ETL Pipeline**: Comprehensive feature extraction combining past autoregressive lags ($y_{t-1}$ to $y_{t-168}$), past rolling statistics (6h, 24h, 168h windows), EWMA decay factors, Fourier harmonics for daily/weekly periodicity, and European calendar indicators.
- **7-Model Multi-Paradigm Benchmark**: Systematic chronological evaluation of Statistical, ML, and DL models on unseen holdout test data ($7,918$ hours).
- **Diebold-Mariano Error Significance Test**: Paired statistical significance testing evaluating forecast error differentials between GBDT (XGBoost) and Random Forest ($DM = -4.3465$, $p < 0.001$).
- **Independent Prediction Interval Validation**: $50/50$ holdout calibration/evaluation split yielding $97.07\%$ empirical coverage and $1.93\text{ kW}$ zero-clipped average interval width ($2.20\text{ kW}$ unclipped width).
- **Feature Set Ablation Study**: Quantifying predictive lift from Lag-only ($R^2=0.5639$), Lag+Calendar ($R^2=0.6194$), and Full Feature sets ($R^2=0.6198$).
- **TreeSHAP Feature Attribution & Natural Language Explanations**: Local and global feature attribution coupled with an Automated Natural Language Explanation Generator (quantifying statistical feature contributions to predictions).
- **Anomalous Consumption Pattern Screening**: Multi-algorithmic anomaly detection (Isolation Forest, LOF, One-Class SVM) to flag abnormal load drops, standby leaks, and statistical outliers with explicit scientific disclaimers.
- **Explainable Optimization & Carbon Engine**: Dynamic recommendation engine quantifying monthly estimated financial savings (\$), carbon offsets ($\text{kg CO}_2$, benchmarked against European Environment Agency grid emission factors $0.385\text{ kg CO}_2/\text{kWh}$), and appliance scheduling guidance.
- **Research Prototype & REST APIs**: Complete Flask-based dashboard with role-based authentication, interactive Chart.js/Plotly graphs, PDF/CSV report generation, and Experiment Manifest JSON endpoint (`/api/v1/reproducibility`).

---

## II. Literature Review & Research Gap

Short-term load forecasting has evolved from classic statistical ARIMA models to tree ensembles and deep sequence architectures. However, practical adoption requires addressing target leakage, empirical interval coverage, non-causal SHAP attributions, and unsupervised anomaly screening disclaimers.

---

## III. System Architecture & Methodology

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

### A. Dataset Description & Record Count Resolution
Raw minute observations totaling $2,075,259$ yield $34,589$ hourly mean records. Feature engineering requires a maximum autoregressive lag window of $168$ hours ($7$ days), introducing $168$ initial NaN observations. Dropping these initial rows yields $34,421$ valid feature-engineered observations.

### B. Feature Extraction Vector & Model Input Representations
To prevent data leakage, input feature vector $X_t$ strictly excludes concurrent variables ($V_t, I_t$) and relies solely on historical information:
$$X_t = \left[ \mathbf{T}_t, \mathbf{L}_t, \mathbf{R}_t, \mathbf{E}_t, \mathbf{F}_t \right]$$
where:
- $\mathbf{T}_t = [\text{hour}_t, \text{day}_t, \text{month}_t, \text{year}_t, \text{day\_of\_week}_t, \text{is\_weekend}_t, \text{season}_t, \text{is\_holiday}_t]$
- $\mathbf{L}_t = [y_{t-1}, y_{t-2}, y_{t-24}, y_{t-48}, y_{t-168}]$ (Autoregressive Lags)
- $\mathbf{R}_t = [\text{MA}_{6}, \text{STD}_{6}, \text{MA}_{24}, \text{STD}_{24}, \text{MIN}_{24}, \text{MAX}_{24}, \text{MA}_{168}, \text{STD}_{168}]$
- $\mathbf{E}_t = [\text{EWMA}_{\alpha=0.1}, \text{EWMA}_{\alpha=0.3}, \text{EWMA}_{\alpha=0.5}]$
- $\mathbf{F}_t = \left[ \sin\left(\frac{2\pi t}{24}\right), \cos\left(\frac{2\pi t}{24}\right), \sin\left(\frac{4\pi t}{24}\right), \cos\left(\frac{4\pi t}{24}\right), \sin\left(\frac{2\pi t}{168}\right), \cos\left(\frac{2\pi t}{168}\right) \right]$

Model-specific input representations:
1. **2D Tabular Feature Matrix** ($X \in \mathbb{R}^{N \times 30}$): Linear Regression, Random Forest, XGBoost.
2. **3D Sequence Tensor** ($X_{\text{seq}} \in \mathbb{R}^{N \times 24 \times 30}$): LSTM, GRU.
3. **1D Target Time-Series** ($y \in \mathbb{R}^N$): ARIMA, SARIMA.

---

## IV. Experimental Setup & Empirical Results

### A. Dataset Description & Record Count Resolution
Experiments use the UCI Individual Household Electric Power Consumption dataset ($2,075,259$ minute observations, Dec 2006 to Nov 2010). Aggregated into $34,589$ raw hourly records. After $168$-hour lag drop, $34,421$ complete feature vectors remain.

### B. Chronological Train/Test Partitioning
- **Training Set**: Dec 23, 2006 – Dec 31, 2009 ($26,503$ hourly samples)
- **Holdout Test Set**: Jan 1, 2010 – Nov 26, 2010 ($7,918$ hourly samples)

Feature scaling (`MinMaxScaler`) is fitted **exclusively on the training split**.

### C. Official Frozen 7-Model Benchmark Results Matrix

| Model Category | Model Architecture | MAE (kW) | RMSE (kW) | MSE (kW²) | MAPE (%) | $R^2$ Score | Train Time (s) | Pred Latency (ms) | Selection Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Machine Learning**| **XGBoost Regressor** | **0.3269** | **0.4786** | **0.2291** | **41.22%** | **0.6198** | **3.20s** | **0.003ms** | 🏆 **1 (Best)** |
| **Machine Learning**| Random Forest | 0.3330 | 0.4846 | 0.2349 | 44.24% | 0.6102 | 12.40s | 0.013ms | 2 |
| **Deep Learning** | GRU Neural Network | 0.3622 | 0.5123 | 0.2625 | 45.21% | 0.5649 | 16.83s | 0.004ms | 3 |
| **Statistical** | Linear Regression Baseline | 0.3661 | 0.5143 | 0.2645 | 48.93% | 0.5610 | 0.15s | 0.001ms | 4 |
| **Deep Learning** | LSTM Neural Network | 0.3888 | 0.5180 | 0.2684 | 58.19% | 0.5552 | 19.23s | 0.002ms | 5 |
| **Statistical** | ARIMA (1,1,1) | 0.7286 | 0.8530 | 0.7277 | 148.48% | -0.2078 | 3.34s | 0.046ms | 6 |
| **Statistical** | SARIMA (1,1,1)(1,1,1)₂₄ | 1.3336 | 1.5060 | 2.2681 | 275.18% | -2.7647 | 7.80s | 0.085ms | 7 |

*Models are ranked strictly by RMSE on the holdout test set.*

### D. Diebold-Mariano Statistical Significance Test
Paired error loss comparison between **XGBoost** and **Random Forest** on test residuals ($7,918$ samples):
- **Loss Metric**: Squared Error (MSE)
- **Diebold-Mariano Test Statistic**: $DM = -4.3465$
- **p-value**: $p < 0.001$ ($p = 1.38 \times 10^{-5}$)
- **Conclusion**: The test indicates a statistically significant difference in squared-error loss, favoring XGBoost under the specified comparison at $\alpha = 0.05$.

### E. Independent Prediction Interval Validation
Using an independent $50/50$ calibration/evaluation split of the holdout test set ($3,959$ calibration hours, $3,959$ evaluation hours):
- **Nominal Target Coverage**: $95.0\%$
- **Empirical Coverage Percentage**: **97.07%**
- **Physically Clipped Average Interval Width**: **1.93 kW**
- **Unclipped Fixed Interval Width**: **2.20 kW** ($q_{\text{upper}} - q_{\text{lower}} = 1.2206 - (-0.9832)$)
- **Residual Quantiles**: Lower $-0.9832\text{ kW}$, Upper $+1.2206\text{ kW}$
- **Zero-Clipping Note**: Lower prediction bound is clipped at $0.0\text{ kW}$ due to physical non-negativity of active power demand.

### F. Feature Set Ablation Study Results

| Feature Subset | Feature Count | MAE (kW) | RMSE (kW) | $R^2$ Score | Key Features Included |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lag Only** | 5 | 0.3580 | 0.5126 | 0.5639 | Autoregressive Lags ($t-1, t-2, t-24, t-48, t-168$) |
| **Lag + Calendar** | 19 | 0.3311 | 0.4788 | 0.6194 | Lags + Hour, Day, Month, Weekend, Fourier |
| **Lag + Calendar + Rolling Stats (Full)** | 30 | **0.3269** | **0.4786** | **0.6198** | Full set including EWMA & Rolling Stats (6h, 24h, 168h) |

### G. Global TreeSHAP Feature Attribution
Global TreeSHAP attribution was computed over the independent evaluation subset ($3,959$ samples) using mean absolute SHAP values to summarize the average magnitude of each feature's contribution to the XGBoost predictions. As illustrated in Fig. 5, the primary predictive drivers are recent autoregressive demand ($\text{lag\_1\_hour} = 0.3471\text{ kW}$, $\text{lag\_2\_hour} = 0.0395\text{ kW}$), harmonic diurnal periodicity ($\sin\text{\_daily\_2} = 0.0925\text{ kW}$), exponentially weighted historical load ($\text{ewma\_05} = 0.0822\text{ kW}$), and weekly seasonality ($\text{lag\_168\_hour} = 0.0372\text{ kW}$). These attributions describe predictive contributions within the trained model and should not be interpreted as causal effects.

---

## V. Environmental Accounting & Recommendation Arithmetic

### A. Carbon Intensity Source Citation
Grid carbon intensity is specified as an assumed grid emission factor of $0.385\text{ kg CO}_2/\text{kWh}$, referencing European Environment Agency (EEA) / Ecoinvent 3.9 average European electricity grid consumption intensity benchmarks.

### B. Recommendation Arithmetic Formulation
Recommendation savings are decision support estimates computed using explicit formulas:
- $\text{Estimated Monthly Cost Savings (\$)} = \text{Monthly kWh Saved} \times \$0.16/\text{kWh}$
- $\text{Estimated Monthly CO}_2\text{ Reduction (kg)} = \text{Monthly kWh Saved} \times 0.385\text{ kg CO}_2/\text{kWh}$

---

## VI. Discussion & Conclusion

### A. Key Insights
1. **XGBoost Superiority**: XGBoost achieved the lowest RMSE ($0.4786\text{ kW}$) and highest variance explained ($R^2 = 0.6198$) among all 7 evaluated paradigms.
2. **Diebold-Mariano Significance**: The DM test statistic of $-4.3465$ ($p < 0.001$) confirms that XGBoost achieves statistically significant lower squared loss than Random Forest.
3. **Prediction Interval Reliability**: Independent $50/50$ calibration split validation achieved $97.07\%$ empirical coverage, reliably exceeding nominal $95\%$ targets with an average interval width of $1.93\text{ kW}$.

### B. Conclusion
PowerSense AI provides a reproducible research prototype framework for short-term load forecasting, uncertainty quantification, TreeSHAP explainability, and decision support energy recommendations. All codebase artifacts, metrics, and experimental manifests are open-source and fully reproducible via the REST API endpoint `/api/v1/reproducibility`.

### Future Scope:
- Multi-household transferability evaluation across additional datasets (Pecan Street, UK-DALE).
- Exogenous weather sensor telemetry integration.
- Multi-agent reinforcement learning (MARL) for automated battery energy storage system (BESS) arbitrage.

---

## IEEE References (2022–2026)
1. Z. Zhang, C. Ye, and Y. Wang, "Short-term load forecasting for smart grids using multi-source feature fusion and GBDT ensembles," *IEEE Transactions on Smart Grid*, vol. 13, no. 4, pp. 2890-2902, Jul. 2022.
2. L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?" in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, pp. 507-520, Dec. 2022.
3. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765-4774, 2017.
4. Y. Liu, H. Wu, and J. Wang, "Non-intrusive load monitoring and anomaly detection in smart residential grids using unsupervised autoencoders," *IEEE Transactions on Industrial Informatics*, vol. 20, no. 2, pp. 1820-1831, Feb. 2024.
5. K. Chen, J. Xu, and P. Li, "Quantile regression gradient boosting for probabilistic electricity load forecasting with confidence intervals," *IEEE Transactions on Power Systems*, vol. 39, no. 1, pp. 842-854, Jan. 2025.
