3. What each model is doing
Linear Regression

Very simple baseline:

y=β
0
	​

+β
1
	​

x
1
	​

+β
2
	​

x
2
	​

+⋯

Good for establishing a baseline.

Advantages

Extremely fast
Easy to explain
Good baseline

Disadvantages

Electricity demand is nonlinear
Doesn't naturally capture complex temporal relationships

Verdict: useful baseline, unlikely to be your final best model.

Random Forest

Builds many decision trees and averages their predictions.

It can capture nonlinear relationships between:

Lag 1
Lag 24
Lag 48
Lag 168
Rolling Mean
Hour

Advantages

Robust
Easy to train
Handles nonlinear relationships
Good with tabular lag features

Disadvantages

Larger models
Usually less efficient than XGBoost for this type of structured prediction

Verdict: strong benchmark model.

4. XGBoost

This is particularly interesting for your architecture.

XGBoost builds trees sequentially, where later trees try to correct errors made by earlier trees.

Your feature vector could essentially be:

X
t
	​

=[y
t−1
	​

,y
t−24
	​

,y
t−48
	​

,y
t−168
	​

,RollingMean
24
	​

,Hour
t
	​

]

and the target is:

y
t
	​


This makes XGBoost a very natural model for your manually engineered lag features.

Advantages

Excellent for tabular data
Handles nonlinear relationships
Fast inference
Usually easier to deploy than LSTM/GRU
Works very well with SHAP
Handles feature interactions

Disadvantages

Doesn't inherently understand sequence structure like LSTM
Requires good feature engineering
Long temporal dependencies need to be represented through features

Verdict: probably your strongest practical model, assuming your validation metrics support it.

5. LSTM

LSTM is designed specifically for sequential/time-series data.

It remembers information from previous observations using its recurrent structure.

Conceptually:

t-168 ──┐
t-48  ──┤
t-24  ──┤ → LSTM → Prediction
t-1   ──┘

Unlike ordinary regression, LSTM can learn temporal relationships rather than relying entirely on manually engineered relationships.

The Emshagin, Halim & Kashef study you mentioned is relevant here. Their household smart-meter experiments compared customized LSTM and GRU models and benchmarked them against ARIMA; they reported that LSTM performed better than GRU for their household-level forecasting problem.

Verdict: very strong candidate when you have enough sequential training data.

6. GRU

GRU is related to LSTM but has a simpler gating architecture.

Generally:

LSTM → more complex
GRU  → simpler/faster

GRU can perform very well, but the household smart-meter study you cited found LSTM superior to GRU on its dataset.

Verdict: good alternative to LSTM, but don't automatically assume it beats LSTM.

7. ARIMA

ARIMA is a classical statistical time-series model.

It works particularly well when the time series has strong statistical structure.

But modern electricity consumption can contain:

nonlinear behavior
weather effects
user behavior
holidays
weekday/weekend differences
sudden peaks

Those characteristics can make pure ARIMA less competitive.

Your ARIMA model is nevertheless important because it gives you a classical statistical baseline.

Verdict: baseline/benchmark rather than likely winner for your full feature set.

8. SARIMA

SARIMA extends ARIMA by explicitly modelling seasonality.

For hourly electricity consumption, seasonality can occur at:

24 hours  → daily
168 hours → weekly

So SARIMA is more appropriate than plain ARIMA when strong seasonal behavior exists.

Verdict: good classical benchmark, but computationally heavier and less flexible than modern ML approaches.

9. What previous research tells us

This is where your project becomes interesting.

Emshagin, Halim & Kashef — 2022

Their household smart-meter study compared LSTM, GRU and ARIMA and reported:

LSTM>GRU
	​


for their household forecasting experiment.

So your inclusion of LSTM + GRU + ARIMA is academically justified.

Semmelmann, Henni & Weinhardt — 2022

This is especially relevant to your project.

They proposed a hybrid Bi-LSTM + XGBoost approach for energy-community forecasting. Their model separated general load patterns from peak loads and then used XGBoost to refine peak-load predictions. They reported that the hybrid approach outperformed standard load profiles and LSTM-based forecasting.

This is important because your project already has:

LSTM
+
XGBoost
+
smart-meter data

That means your architecture is aligned with an established research direction.

But there is an important distinction:

Your current dashboard appears to select XGBoost as a model.

The Semmelmann approach is a true hybrid, where LSTM and XGBoost play complementary roles.

So you should not call your current model "LSTM-XGBoost Hybrid" unless your code actually combines their outputs/features.