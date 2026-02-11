"""
Prediction Module
=================

Functions to make predictions using saved models.
"""

import numpy as np
import pandas as pd
import joblib

from src.data_loader import load_config


def predict_with_full_model(rd_spend, administration, marketing_spend, state,
                            models_dir="models/"):
    """
    Predict startup profit using the full regression model.

    Parameters
    ----------
    rd_spend : float
        R&D spending amount.
    administration : float
        Administration spending amount.
    marketing_spend : float
        Marketing spending amount.
    state : str
        State name (California, Florida, or New York).
    models_dir : str
        Directory containing saved models.

    Returns
    -------
    float
        Predicted profit.
    """
    model = joblib.load(f"{models_dir}model_complet.pkl")
    le = joblib.load(f"{models_dir}label_encoder.pkl")
    ct = joblib.load(f"{models_dir}column_transformer.pkl")

    # Prepare input
    input_df = pd.DataFrame({
        "R&D Spend": [rd_spend],
        "Administration": [administration],
        "Marketing Spend": [marketing_spend],
        "State": [state],
    })

    # Encode
    input_df["State"] = le.transform(input_df["State"])
    input_transformed = ct.transform(input_df)

    prediction = model.predict(input_transformed)[0]
    return prediction


def predict_with_simple_model(rd_spend, models_dir="models/"):
    """
    Predict startup profit using only R&D Spend.

    Parameters
    ----------
    rd_spend : float
        R&D spending amount.
    models_dir : str
        Directory containing saved models.

    Returns
    -------
    float
        Predicted profit.
    """
    model = joblib.load(f"{models_dir}model_rd_only.pkl")
    prediction = model.predict([[rd_spend]])[0]
    return prediction


def batch_predict(df, model_type="simple", models_dir="models/"):
    """
    Predict profit for multiple startups at once.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with startup data.
    model_type : str
        "simple" for R&D-only model, "full" for complete model.
    models_dir : str
        Directory containing saved models.

    Returns
    -------
    np.ndarray
        Array of predicted profits.
    """
    if model_type == "simple":
        model = joblib.load(f"{models_dir}model_rd_only.pkl")
        return model.predict(df[["R&D Spend"]])

    elif model_type == "full":
        model = joblib.load(f"{models_dir}model_complet.pkl")
        le = joblib.load(f"{models_dir}label_encoder.pkl")
        ct = joblib.load(f"{models_dir}column_transformer.pkl")

        df = df.copy()
        df["State"] = le.transform(df["State"])
        X = ct.transform(df.drop(columns=["Profit"], errors="ignore"))
        return model.predict(X)

    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'simple' or 'full'.")


if __name__ == "__main__":
    # Quick demo
    print("=" * 50)
    print("🔮 PREDICTION DEMO")
    print("=" * 50)

    # Simple model prediction
    rd = 100000
    profit = predict_with_simple_model(rd)
    print(f"\n📊 Simple Model:")
    print(f"   R&D Spend = ${rd:,.2f}")
    print(f"   Predicted Profit = ${profit:,.2f}")

    # Full model prediction
    profit_full = predict_with_full_model(
        rd_spend=100000,
        administration=120000,
        marketing_spend=300000,
        state="New York"
    )
    print(f"\n📊 Full Model:")
    print(f"   Predicted Profit = ${profit_full:,.2f}")
