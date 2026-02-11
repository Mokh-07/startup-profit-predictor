"""
Training Script
===============

End-to-end script to train both regression models
and save them to the models/ directory.

Usage:
    python scripts/train.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data_loader import load_config, load_data, validate_data
from src.preprocessing import full_preprocessing_pipeline, split_train_test
from src.model import (
    backward_elimination,
    train_full_model,
    train_simple_model,
    save_model,
)
from src.evaluate import (
    compute_regression_metrics,
    print_metrics,
    normality_analysis,
)


def main():
    print("=" * 60)
    print("🚀 STARTUP PROFIT PREDICTOR — TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load configuration
    config = load_config()

    # 2. Load and validate data
    df = load_data(config=config)
    validate_data(df, config=config)

    # 3. Normality analysis on target
    normality_analysis(df[config["data"]["target_column"]])

    # 4. Preprocessing
    result = full_preprocessing_pipeline(df, config=config)
    X, y = result["X"], result["y"]
    le, ct = result["label_encoder"], result["column_transformer"]

    # 5. Backward elimination
    X_with_const = np.column_stack([np.ones(len(X)), X])
    backward_elimination(X_with_const, y, config["model"]["significance_level"])

    # 6. Train full model
    print("\n" + "=" * 60)
    print("🏗️  TRAINING FULL MODEL (all features)")
    print("=" * 60)

    full_result = train_full_model(
        X, y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["full_model"]["random_state"],
    )

    metrics_full = compute_regression_metrics(
        full_result["y_test"],
        full_result["model"].predict(full_result["X_test"])
    )
    print_metrics(metrics_full, "Full Model (all features)")

    # 7. Train simple model
    print("=" * 60)
    print("🏗️  TRAINING SIMPLE MODEL (R&D Spend only)")
    print("=" * 60)

    simple_result = train_simple_model(
        df,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["simple_model"]["random_state"],
    )

    # 8. Save everything
    print("\n" + "=" * 60)
    print("💾 SAVING MODELS")
    print("=" * 60)

    models_dir = config["output"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)

    save_model(full_result["model"], f"{models_dir}model_complet.pkl")
    save_model(simple_result["model"], f"{models_dir}model_rd_only.pkl")
    save_model(le, f"{models_dir}label_encoder.pkl")
    save_model(ct, f"{models_dir}column_transformer.pkl")

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
