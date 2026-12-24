"""
generate_ieee_figures.py
========================
PowerSense AI: IEEE Publication Figures Generator

Reproducible script for generating the 6 final IEEE-paper figures directly
from project artifacts, trained models, test sets, and official benchmark results.

Output Files (both vector PDF and high-res 300+ DPI PNG):
- fig1_system_architecture.pdf / .png
- fig2_actual_vs_xgboost.pdf / .png
- fig3_model_rmse_comparison.pdf / .png
- fig4_feature_ablation.pdf / .png
- fig5_global_treeshap.pdf / .png
- fig6_prediction_interval.pdf / .png

Data Lineage:
- Dataset: dataset/hourly_power_consumption.csv (Hourly mean Global Active Power in kW)
- Feature Engineering: src/feature_engineering.py (Leakage-controlled features)
- Trained Models: models/xgboost.pkl, models/scaler.pkl
- Benchmark Metrics: models/model_metrics.json
- Ablation Study: models/ablation_study.json
- Prediction Interval Validation: models/uncertainty_validation.json
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import xgboost as xgb

# Set IEEE Scientific Styling
plt.rcParams.update({
    'font.sans-serif': 'DejaVu Sans',
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.5,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'grid.color': '#e0e0e0',
    'grid.linestyle': '--',
    'grid.linewidth': 0.6,
    'grid.alpha': 0.7,
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))

from feature_engineering import create_features, prepare_train_test_data

# Ensure output directories exist
OUTPUT_DIRS = [
    BASE_DIR,
    os.path.join(BASE_DIR, "outputs", "graphs"),
    os.path.join(BASE_DIR, "static", "images"),
]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)


def save_figure(fig, fig_basename):
    """Saves figure in all target locations as both PDF and PNG."""
    for d in OUTPUT_DIRS:
        pdf_path = os.path.join(d, f"{fig_basename}.pdf")
        png_path = os.path.join(d, f"{fig_basename}.png")
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
        fig.savefig(png_path, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {fig_basename}.pdf and {fig_basename}.png (300 DPI)")


# ==============================================================================
# FIGURE 1: SYSTEM ARCHITECTURE DIAGRAM
# ==============================================================================
def generate_fig1_architecture():
    """
    Fig. 1. PowerSense AI System Architecture Diagram.
    Strictly follows IEEE scientific style with single leakage-controlled callout,
    no 'Zero Data Leakage', no 'Electricity Theft Detection', no duplicate RMSE metric.
    """
    fig, ax = plt.subplots(figsize=(10, 11), facecolor='white')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 110)
    ax.axis('off')

    # Color Palette - Professional IEEE Monochrome & Slate
    c_hdr = '#1e293b'
    c_box = '#f8fafc'
    c_border = '#334155'
    c_accent = '#2563eb'
    c_green = '#15803d'
    c_amber = '#d97706'
    c_callout_bg = '#fef3c7'
    c_callout_border = '#b45309'

    # Title
    ax.text(50, 106, "PowerSense AI: System Architecture & Workflow Pipeline",
            ha='center', va='center', fontsize=13, fontweight='bold', color=c_hdr)

    def draw_box(x, y, w, h, text, subtitle=None, bg_color=c_box, border_color=c_border, lw=1.2, is_dark=False):
        rect = patches.FancyBboxPatch((x, y), w, h,
                                      boxstyle="round,pad=0.5,rounding_size=1.5",
                                      facecolor=bg_color, edgecolor=border_color, linewidth=lw)
        ax.add_patch(rect)
        title_color = '#ffffff' if is_dark else '#0f172a'
        sub_color = '#f1f5f9' if is_dark else '#475569'
        if subtitle:
            ax.text(x + w/2, y + h*0.64, text, ha='center', va='center', fontsize=9.5, fontweight='bold', color=title_color)
            ax.text(x + w/2, y + h*0.28, subtitle, ha='center', va='center', fontsize=8.0, color=sub_color)
        else:
            weight = 'bold' if is_dark else 'normal'
            size = 9.5 if is_dark else 9.0
            ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=size, fontweight=weight, color=title_color)

    def draw_arrow(x1, y1, x2, y2, color='#475569', lw=1.5):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor=color, edgecolor=color, width=lw, headwidth=6, headlength=7, shrink=0.05))

    # Stage 1: Data Ingestion
    draw_box(15, 96, 70, 6.2, "UCI Household Electric Power Consumption Dataset",
             subtitle="2,075,259 raw 1-minute telemetry records (Dec 2006 – Nov 2010)", bg_color='#f1f5f9')
    draw_arrow(50, 96, 50, 89.5)

    # Stage 2: Hourly Resampling & Imputation
    draw_box(15, 83.5, 70, 6.0, "Hourly Resampling & Linear Interpolation",
             subtitle="34,589 hourly records (mean active power in kW; missing data <1.25%)", bg_color='#f1f5f9')
    draw_arrow(50, 83.5, 50, 77)

    # Stage 3: Feature Engineering Box (Expanded)
    draw_box(10, 64, 80, 13, "Leakage-Controlled Feature Engineering (30 Features)",
             subtitle="• Autoregressive Lags: t-1, t-2, t-24, t-48, t-168\n• Rolling Window Statistics (6h, 24h, 168h mean, std, min, max) & EWMA (0.1, 0.3, 0.5)\n• Calendar & Fourier Harmonics (Daily & Weekly Sine/Cosine, Holiday, Season)",
             bg_color='#eff6ff', border_color=c_accent, lw=1.5)
    
    # Single Clean Callout Box for Leakage Control
    callout_rect = patches.FancyBboxPatch((12, 56.5), 76, 5.0,
                                          boxstyle="round,pad=0.4,rounding_size=1.0",
                                          facecolor=c_callout_bg, edgecolor=c_callout_border, linewidth=1.0)
    ax.add_patch(callout_rect)
    ax.text(50, 59.0, "Leakage-Controlled Forecasting Pipeline:\nConcurrent measurements at time t are excluded from predictive features.",
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#92400e')

    draw_arrow(50, 56.5, 50, 51)

    # Stage 4: Chronological Train/Test Split
    draw_box(15, 45, 70, 6.0, "Chronological Train/Test Split (No Shuffling)",
             subtitle="Train: Dec 2006 – Dec 2009 (26,503 hrs) | Holdout Test: Jan 2010 – Nov 2010 (7,918 hrs)", bg_color='#f1f5f9')
    draw_arrow(50, 45, 50, 39.5)

    # Stage 5: Seven-Model Forecasting Benchmark
    draw_box(10, 33.5, 80, 6.0, "Seven-Model Forecasting Benchmark",
             subtitle="Linear Regression • Random Forest • XGBoost • LSTM • GRU • ARIMA • SARIMA",
             bg_color='#f8fafc', border_color=c_border)
    draw_arrow(50, 33.5, 50, 28)

    # Stage 6: XGBoost Selected Model (Clean, without duplicate RMSE)
    draw_box(25, 22, 50, 6.0, "XGBoost Selected Model",
             subtitle="Best Holdout RMSE",
             bg_color='#ecfdf5', border_color=c_green, lw=1.5)

    # Three Parallel Branches from XGBoost
    draw_arrow(35, 22, 18, 18)
    draw_arrow(50, 22, 50, 18)
    draw_arrow(65, 22, 82, 18)

    # Stage 7: Three Parallel Analytical Outputs
    draw_box(3, 11, 29, 7.0, "TreeSHAP Explainability",
             subtitle="Global Mean Absolute SHAP\n& Natural Language Driver", bg_color='#f8fafc')
    draw_box(35.5, 11, 29, 7.0, "95% Prediction Interval",
             subtitle="Empirical Residual Calibration\n(97.07% Evaluated Coverage)", bg_color='#f8fafc')
    draw_box(68, 11, 29, 7.0, "Anomalous Consumption Screening",
             subtitle="Isolation Forest / LOF / OCSVM\n(Outlier & Leak Filtering)", bg_color='#f8fafc')

    # Arrows to Decision Support Layer
    draw_arrow(17.5, 11, 28, 9.5)
    draw_arrow(50, 11, 50, 9.5)
    draw_arrow(82.5, 11, 72, 9.5)

    # Stage 8: Decision-Support Layer
    draw_box(5, 2.0, 90, 7.2, "Decision-Support & Deployment Layer",
             subtitle="Dynamic Energy Optimization Recommendations  •  Carbon Accounting  •  REST API / Web Dashboard",
             bg_color='#1e293b', border_color='#0f172a', is_dark=True)

    save_figure(fig, 'fig1_system_architecture')


# ==============================================================================
# FIGURE 2: ACTUAL VS XGBOOST FORECAST OVER REPRESENTATIVE 7-DAY WINDOW
# ==============================================================================
def generate_fig2_actual_vs_xgboost(df_featured, X_test, y_test, xgb_model, fcols):
    """
    Fig. 2. Actual versus XGBoost one-step-ahead hourly active-power forecasts
    over a representative seven-day holdout evaluation window (Feb 1–7, 2010).
    Uses correct varying prediction interval bounds:
    lower = max(0.0, y_hat - 0.9832)
    upper = y_hat + 1.2206
    """
    # Filter February 1–7, 2010 from holdout test set
    feb_mask = (y_test.index >= '2010-02-01 00:00:00') & (y_test.index <= '2010-02-07 23:00:00')
    y_feb = y_test[feb_mask]
    X_feb = X_test[feb_mask][fcols]

    if len(y_feb) != 168:
        print(f"Warning: Feb 1-7 slice contains {len(y_feb)} hours (expected 168).")

    # Compute actual XGBoost model predictions
    preds_feb = xgb_model.predict(X_feb)

    # Calibrated 95% Prediction Interval bounds
    lower_bound = np.maximum(0.0, preds_feb - 0.9832)
    upper_bound = preds_feb + 1.2206

    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor='white')

    dates = y_feb.index

    # 1. Shaded 95% Prediction Interval
    ax.fill_between(dates, lower_bound, upper_bound, color='#bae6fd', alpha=0.55,
                    label='95% Calibrated Prediction Interval', zorder=2)

    # 2. Actual Load (Solid Black Line)
    ax.plot(dates, y_feb.values, color='#0f172a', linewidth=1.6, label='Actual Load', zorder=4)

    # 3. XGBoost Forecast (Dashed Amber/Orange Line)
    ax.plot(dates, preds_feb, color='#d97706', linestyle='--', linewidth=1.8, label='XGBoost Forecast', zorder=5)

    # Formatting
    ax.set_ylabel('Active Power (kW)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Date / Time', fontsize=11, fontweight='bold')
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(0, max(np.max(upper_bound), np.max(y_feb.values)) * 1.08)

    # Format Date Ticks: Feb 1 to Feb 7
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))

    ax.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#cbd5e1', fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.5, zorder=1)

    save_figure(fig, 'fig2_actual_vs_xgboost')


# ==============================================================================
# FIGURE 3: SEVEN-MODEL RMSE COMPARISON
# ==============================================================================
def generate_fig3_benchmark(metrics_dict):
    """
    Fig. 3. Holdout RMSE comparison across the seven evaluated forecasting models.
    Strictly 7 official models with exact values from model_metrics.json.
    Lower RMSE indicates better forecasting performance.
    """
    official_models = [
        'XGBoost',
        'Random Forest',
        'GRU',
        'Linear Regression',
        'LSTM',
        'ARIMA',
        'SARIMA'
    ]

    rmse_values = [metrics_dict[m]['RMSE'] for m in official_models]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor='white')

    # Color palette: Highlight top performers
    colors = ['#1e40af', '#3b82f6', '#0284c7', '#64748b', '#94a3b8', '#cbd5e1', '#e2e8f0']

    y_pos = np.arange(len(official_models))
    bars = ax.barh(y_pos, rmse_values, color=colors, edgecolor='#334155', height=0.6, zorder=3)

    # Invert y-axis so best model is at top
    ax.invert_yaxis()

    ax.set_yticks(y_pos)
    ax.set_yticklabels(official_models, fontsize=10, fontweight='bold')
    ax.set_xlabel('RMSE (kW) [Lower is better]', fontsize=11, fontweight='bold')
    ax.set_title('Seven-Model Forecasting Benchmark', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlim(0, 1.75)

    # Numerical callouts at the end of each bar
    for bar, val in zip(bars, rmse_values):
        ax.text(val + 0.025, bar.get_y() + bar.get_height()/2,
                f"{val:.4f} kW", va='center', ha='left', fontsize=9.5, fontweight='semibold', color='#0f172a')

    # Annotation callout for XGBoost superiority (clean offset to right)
    ax.text(0.72, 0, "◄ Best Model (Lowest Holdout Error)",
            va='center', ha='left', fontsize=9, fontweight='bold', color='#1e40af')

    ax.grid(axis='x', linestyle='--', alpha=0.6, zorder=1)

    save_figure(fig, 'fig3_model_rmse_comparison')


# ==============================================================================
# FIGURE 4: FEATURE SET ABLATION STUDY (TWO-PANEL)
# ==============================================================================
def generate_fig4_ablation(ablation_dict):
    """
    Fig. 4. XGBoost feature-ablation results showing the effect of autoregressive lags,
    calendar features, and rolling/EWMA statistics on holdout forecasting performance.
    Two-panel figure:
    (a) RMSE (kW), lower is better
    (b) R² Score, higher is better
    All bars visible with clear scaling and numerical annotations.
    """
    subsets = ['Lag Only', 'Lag + Calendar', 'Full Feature Set']
    rmse_vals = [
        ablation_dict['Lag Only']['RMSE'],
        ablation_dict['Lag + Calendar']['RMSE'],
        ablation_dict['Lag + Calendar + Rolling Stats (Full)']['RMSE']
    ]
    r2_vals = [
        ablation_dict['Lag Only']['R2 Score'],
        ablation_dict['Lag + Calendar']['R2 Score'],
        ablation_dict['Lag + Calendar + Rolling Stats (Full)']['R2 Score']
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), facecolor='white')

    bar_colors = ['#94a3b8', '#38bdf8', '#0284c7']
    x = np.arange(len(subsets))
    width = 0.5

    # Panel (a): RMSE (kW) - Lower is better
    bars1 = ax1.bar(x, rmse_vals, width, color=bar_colors, edgecolor='#334155', zorder=3)
    ax1.set_title('(a) Holdout RMSE (kW) [Lower is better]', fontsize=10.5, fontweight='bold', pad=10)
    ax1.set_ylabel('RMSE (kW)', fontsize=10.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(subsets, fontsize=9.5, fontweight='semibold')
    ax1.set_ylim(0, 0.62)
    ax1.grid(axis='y', linestyle='--', alpha=0.6, zorder=1)

    for bar, val in zip(bars1, rmse_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.015,
                 f"{val:.4f}", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#0f172a')

    # Panel (b): R² Score - Higher is better
    bars2 = ax2.bar(x, r2_vals, width, color=bar_colors, edgecolor='#334155', zorder=3)
    ax2.set_title('(b) Holdout $R^2$ Score [Higher is better]', fontsize=10.5, fontweight='bold', pad=10)
    ax2.set_ylabel('$R^2$ Score', fontsize=10.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(subsets, fontsize=9.5, fontweight='semibold')
    ax2.set_ylim(0, 0.75)
    ax2.grid(axis='y', linestyle='--', alpha=0.6, zorder=1)

    for bar, val in zip(bars2, r2_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.015,
                 f"{val:.4f}", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#0f172a')

    plt.tight_layout()
    save_figure(fig, 'fig4_feature_ablation')


# ==============================================================================
# FIGURE 5: GLOBAL TREESHAP FEATURE ATTRIBUTION
# ==============================================================================
def generate_fig5_global_treeshap(X_test, xgb_model, fcols):
    """
    Fig. 5. Global TreeSHAP feature attribution for the XGBoost model based on
    mean absolute SHAP values over the independent evaluation subset (3,959 samples).
    Computed using native XGBoost C++ pred_contribs TreeSHAP implementation.
    Bias/base-value column is strictly excluded from feature ranking.
    """
    half_idx = len(X_test) // 2
    X_eval = X_test.iloc[half_idx:][fcols]

    # Native XGBoost Booster TreeSHAP
    booster = xgb_model.get_booster()
    deval = xgb.DMatrix(X_eval)
    contribs = booster.predict(deval, pred_contribs=True)

    # Exclude the final bias column (pred_contribs returns [N x (D + 1)])
    shap_matrix = contribs[:, :-1]

    # Mean Absolute SHAP Attribution over all evaluation samples
    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)

    # Create sorted dataframe
    df_shap = pd.DataFrame({
        'feature': fcols,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=True)  # Ascending for horizontal bar plot

    # Select top 15 features
    top15 = df_shap.tail(15)

    fig, ax = plt.subplots(figsize=(9, 6.2), facecolor='white')

    y_pos = np.arange(len(top15))
    bars = ax.barh(y_pos, top15['mean_abs_shap'], color='#0284c7', edgecolor='#0369a1', height=0.65, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top15['feature'], fontsize=9.5, fontweight='semibold')
    ax.set_xlabel('Mean Absolute SHAP Attribution (kW)', fontsize=11, fontweight='bold')
    ax.set_title('Global TreeSHAP Feature Attribution for XGBoost', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlim(0, max(top15['mean_abs_shap']) * 1.18)

    # Numerical callouts
    for bar, val in zip(bars, top15['mean_abs_shap']):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va='center', ha='left', fontsize=9, color='#0f172a')

    ax.grid(axis='x', linestyle='--', alpha=0.6, zorder=1)

    save_figure(fig, 'fig5_global_treeshap')

    return df_shap.sort_values('mean_abs_shap', ascending=False)


# ==============================================================================
# FIGURE 6: PREDICTION INTERVAL VALIDATION
# ==============================================================================
def generate_fig6_prediction_interval(X_test, y_test, xgb_model, fcols, unc_meta):
    """
    Fig. 6. XGBoost forecast and empirically calibrated 95% prediction interval
    over a representative seven-day window from the independent evaluation subset.
    Calculates coverage and width over the FULL 3,959-hour evaluation subset.
    Representative visualization window: July 1–7, 2010.
    """
    half_idx = len(y_test) // 2
    X_eval = X_test.iloc[half_idx:][fcols]
    y_eval = y_test.iloc[half_idx:]

    # Compute predictions for all 3,959 evaluation samples
    preds_eval = xgb_model.predict(X_eval)

    # Calibration quantiles from independent 50% calibration subset:
    # q_lower = -0.9832 kW, q_upper = +1.2206 kW
    q_lower = -0.9832
    q_upper = 1.2206

    lower_eval = np.maximum(0.0, preds_eval + q_lower)
    upper_eval = preds_eval + q_upper

    # Full evaluation set metrics
    in_interval = (y_eval.values >= lower_eval) & (y_eval.values <= upper_eval)
    eval_coverage = float(np.mean(in_interval) * 100)
    eval_avg_width = float(np.mean(upper_eval - lower_eval))

    print(f"\n[Validation Metric Check over {len(y_eval)} evaluation hours]")
    print(f"Empirical Coverage: {eval_coverage:.2f}% (Expected: 97.07%)")
    print(f"Average Clipped Width: {eval_avg_width:.4f} kW (Expected: 1.9341 kW)")

    # Representative 7-Day Window: July 1–7, 2010
    jul_mask = (y_eval.index >= '2010-07-01 00:00:00') & (y_eval.index <= '2010-07-07 23:00:00')
    y_jul = y_eval[jul_mask]
    preds_jul = preds_eval[jul_mask]
    lower_jul = lower_eval[jul_mask]
    upper_jul = upper_eval[jul_mask]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor='white')

    dates = y_jul.index

    # 1. Shaded 95% Prediction Interval
    ax.fill_between(dates, lower_jul, upper_jul, color='#bae6fd', alpha=0.55,
                    label='95% Calibrated Prediction Interval', zorder=2)

    # 2. Actual Load (Solid Black Line)
    ax.plot(dates, y_jul.values, color='#0f172a', linewidth=1.6, label='Actual Load', zorder=4)

    # 3. XGBoost Forecast (Dashed Amber Line)
    ax.plot(dates, preds_jul, color='#d97706', linestyle='--', linewidth=1.8, label='XGBoost Forecast', zorder=5)

    # Summary Annotation Box
    annot_text = (
        f"Evaluation Subset (N = {len(y_eval):,} hrs):\n"
        f"• Nominal Target Coverage: 95.0%\n"
        f"• Empirical Coverage: {eval_coverage:.2f}%\n"
        f"• Avg. Interval Width: {eval_avg_width:.2f} kW\n"
        f"• Zero-Clipped: max(0, $\\hat{{y}} - 0.9832$)"
    )
    ax.text(0.02, 0.95, annot_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=0.95),
            fontsize=8.5, color='#1e293b', zorder=6)

    # Formatting
    ax.set_ylabel('Active Power (kW)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Date / Time', fontsize=11, fontweight='bold')
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(0, max(np.max(upper_jul), np.max(y_jul.values)) * 1.15)

    # Date Ticks: Jul 1 to Jul 7
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))

    ax.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#cbd5e1', fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.5, zorder=1)

    save_figure(fig, 'fig6_prediction_interval')

    return eval_coverage, eval_avg_width, len(y_eval)


# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    print("=" * 70)
    print("PowerSense AI: Generating Final IEEE Publication Figures")
    print("=" * 70)

    # Load dataset & run feature engineering
    hourly_csv = os.path.join(BASE_DIR, "dataset", "hourly_power_consumption.csv")
    if not os.path.exists(hourly_csv):
        raise FileNotFoundError(f"Missing dataset at {hourly_csv}")

    print(f"1. Loading dataset from {hourly_csv}...")
    df_hourly = pd.read_csv(hourly_csv, index_col='Datetime', parse_dates=True)
    df_featured = create_features(df_hourly)

    scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
    X_train, y_train, X_test, y_test, scaler, fcols = prepare_train_test_data(
        df_featured, target_col='Global_active_power', split_date='2010-01-01', scaler_path=scaler_path
    )

    # Load trained XGBoost model
    xgb_path = os.path.join(BASE_DIR, "models", "xgboost.pkl")
    with open(xgb_path, 'rb') as f:
        xgb_model = pickle.load(f)

    # Load JSON artifacts
    metrics_path = os.path.join(BASE_DIR, "models", "model_metrics.json")
    with open(metrics_path, 'r') as f:
        metrics_dict = json.load(f)

    ablation_path = os.path.join(BASE_DIR, "models", "ablation_study.json")
    with open(ablation_path, 'r') as f:
        ablation_dict = json.load(f)

    unc_path = os.path.join(BASE_DIR, "models", "uncertainty_validation.json")
    with open(unc_path, 'r') as f:
        unc_meta = json.load(f)

    print("\n2. Generating Figure 1: System Architecture Diagram...")
    generate_fig1_architecture()

    print("\n3. Generating Figure 2: Actual vs XGBoost Forecast (Feb 1–7, 2010)...")
    generate_fig2_actual_vs_xgboost(df_featured, X_test, y_test, xgb_model, fcols)

    print("\n4. Generating Figure 3: Seven-Model RMSE Benchmark Comparison...")
    generate_fig3_benchmark(metrics_dict)

    print("\n5. Generating Figure 4: Feature Set Ablation Study (Two-Panel)...")
    generate_fig4_ablation(ablation_dict)

    print("\n6. Generating Figure 5: Global TreeSHAP Feature Attribution...")
    df_shap_ranked = generate_fig5_global_treeshap(X_test, xgb_model, fcols)

    print("\n7. Generating Figure 6: Prediction Interval Validation (Jul 1–7, 2010)...")
    cov, width, n_samples = generate_fig6_prediction_interval(X_test, y_test, xgb_model, fcols, unc_meta)

    print("\n" + "=" * 70)
    print("All 6 IEEE publication figures generated successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
