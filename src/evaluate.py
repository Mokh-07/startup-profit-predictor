"""
Evaluation Module
=================

Functions for evaluating regression models, computing metrics,
and generating evaluation reports.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def compute_regression_metrics(y_true, y_pred):
    """
    Compute comprehensive regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted values.

    Returns
    -------
    dict
        Dictionary of metric names and values.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    rmse_sigma = rmse / np.std(y_true)

    return {
        "R²": r2,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE (%)": mape,
        "RMSE/σ": rmse_sigma,
    }


def print_metrics(metrics, model_name="Model"):
    """
    Pretty-print evaluation metrics.

    Parameters
    ----------
    metrics : dict
        Metrics dictionary from compute_regression_metrics.
    model_name : str
        Name of the model for the header.
    """
    print(f"\n{'=' * 50}")
    print(f"📊 Evaluation: {model_name}")
    print(f"{'=' * 50}")
    for name, value in metrics.items():
        if "%" in name:
            print(f"   {name:12s} = {value:.2f}%")
        else:
            print(f"   {name:12s} = {value:.4f}")
    print(f"{'=' * 50}\n")


def normality_analysis(y):
    """
    Perform normality analysis on the target variable.

    Parameters
    ----------
    y : array-like
        Target values.

    Returns
    -------
    dict
        Normality test results.
    """
    skewness = stats.skew(y)
    kurtosis_val = stats.kurtosis(y, fisher=False)

    shapiro_stat, shapiro_p = stats.shapiro(y)
    normal_stat, normal_p = stats.normaltest(y)

    results = {
        "skewness": skewness,
        "kurtosis": kurtosis_val,
        "shapiro_stat": shapiro_stat,
        "shapiro_pvalue": shapiro_p,
        "normaltest_stat": normal_stat,
        "normaltest_pvalue": normal_p,
        "is_normal_shapiro": shapiro_p > 0.05,
        "is_normal_dagostino": normal_p > 0.05,
    }

    print("\n📈 Normality Analysis:")
    print(f"   Skewness  = {skewness:.4f} ({'right-skewed' if skewness > 0 else 'left-skewed'})")
    print(f"   Kurtosis  = {kurtosis_val:.4f} ({'platykurtic' if kurtosis_val < 3 else 'leptokurtic'})")
    print(f"   Shapiro   p-value = {shapiro_p:.4f} ({'✅ Normal' if shapiro_p > 0.05 else '❌ Not Normal'})")
    print(f"   D'Agostino p-value = {normal_p:.4f} ({'✅ Normal' if normal_p > 0.05 else '❌ Not Normal'})")

    return results


def plot_residuals(y_true, y_pred, save_path=None):
    """
    Generate residual diagnostic plots.

    Parameters
    ----------
    y_true : array-like
        True values.
    y_pred : array-like
        Predicted values.
    save_path : str, optional
        File path to save the figure.
    """
    residuals = np.array(y_true) - np.array(y_pred)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel("Predicted Values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted")

    # Histogram of residuals
    axes[1].hist(residuals, bins=15, edgecolor='black', alpha=0.7, color='steelblue')
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Residuals")

    # Q-Q Plot
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q Plot")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Residual plot saved: {save_path}")

    plt.show()


def plot_actual_vs_predicted(y_true, y_pred, model_name="Model", save_path=None):
    """
    Plot actual vs predicted values.

    Parameters
    ----------
    y_true : array-like
        True values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Model name for the title.
    save_path : str, optional
        File path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(y_true, y_pred, alpha=0.7, edgecolors='k', linewidth=0.5, color='steelblue')

    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label="Perfect Prediction")

    ax.set_xlabel("Actual Profit ($)")
    ax.set_ylabel("Predicted Profit ($)")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved: {save_path}")

    plt.show()
