"""
Model Training Module
=====================

Functions for training, selecting, and saving regression models
using OLS backward elimination and scikit-learn.
"""

import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from src.data_loader import load_config


def backward_elimination(X, y, significance_level=0.05):
    """
    Perform backward elimination for feature selection using OLS.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Feature matrix (should include constant column).
    y : np.ndarray or pd.Series
        Target vector.
    significance_level : float
        P-value threshold for feature removal.

    Returns
    -------
    dict
        Results including selected indices, final model summary, and history.
    """
    X_arr = np.array(X)
    n_features = X_arr.shape[1]
    feature_indices = list(range(n_features))
    history = []

    print("\n" + "=" * 60)
    print("🔍 BACKWARD ELIMINATION")
    print(f"   Significance level: {significance_level}")
    print("=" * 60)

    while True:
        X_opt = X_arr[:, feature_indices]
        model = sm.OLS(y, X_opt).fit()

        max_pvalue = max(model.pvalues)
        max_idx = np.argmax(model.pvalues)

        history.append({
            "features": feature_indices.copy(),
            "r_squared": model.rsquared,
            "adj_r_squared": model.rsquared_adj,
            "max_pvalue": max_pvalue,
        })

        if max_pvalue > significance_level:
            removed = feature_indices[max_idx]
            print(f"   ❌ Removed feature index {removed} (p-value = {max_pvalue:.6f})")
            feature_indices.pop(max_idx)
        else:
            print(f"\n   ✅ Final features: {feature_indices}")
            print(f"   📈 R² = {model.rsquared:.4f} | Adj. R² = {model.rsquared_adj:.4f}")
            break

    print("=" * 60)

    return {
        "selected_indices": feature_indices,
        "model": model,
        "summary": model.summary(),
        "history": history,
    }


def train_full_model(X, y, test_size=0.15, random_state=815):
    """
    Train a linear regression model using all features.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    test_size : float
        Test split proportion.
    random_state : int
        Random seed.

    Returns
    -------
    dict
        Trained model and metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))

    print(f"\n📊 Full Model Results:")
    print(f"   R² (train) = {r2_train:.4f} ({r2_train*100:.2f}%)")
    print(f"   R² (test)  = {r2_test:.4f} ({r2_test*100:.2f}%)")
    print(f"   RMSE       = {rmse:.2f}")

    return {
        "model": model,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse": rmse,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def train_simple_model(df, feature="R&D Spend", target="Profit",
                       test_size=0.15, random_state=725):
    """
    Train a simple linear regression using a single feature (R&D Spend).

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame.
    feature : str
        Feature column name.
    target : str
        Target column name.
    test_size : float
        Test split proportion.
    random_state : int
        Random seed.

    Returns
    -------
    dict
        Trained model, metrics, and equation.
    """
    X = df[[feature]]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    ratio = rmse / np.std(y_test)

    equation = f"Profit = {model.intercept_:.2f} + {model.coef_[0]:.4f} × {feature}"

    print(f"\n📊 Simple Model Results ({feature}):")
    print(f"   R² (train)    = {r2_train:.4f} ({r2_train*100:.2f}%)")
    print(f"   R² (test)     = {r2_test:.4f} ({r2_test*100:.2f}%)")
    print(f"   RMSE/σ ratio  = {ratio:.4f} ({ratio*100:.2f}%)")
    print(f"   📐 Equation: {equation}")

    return {
        "model": model,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse": rmse,
        "ratio": ratio,
        "equation": equation,
    }


def save_model(model, filepath):
    """
    Save a trained model to disk using joblib.

    Parameters
    ----------
    model : object
        Trained model to save.
    filepath : str
        Output file path.
    """
    joblib.dump(model, filepath)
    print(f"💾 Model saved: {filepath}")


def load_model(filepath):
    """
    Load a trained model from disk.

    Parameters
    ----------
    filepath : str
        Path to the saved model file.

    Returns
    -------
    object
        Loaded model.
    """
    model = joblib.load(filepath)
    print(f"📂 Model loaded: {filepath}")
    return model
