"""
Unit Tests — Preprocessing Module
==================================

Run with: python -m pytest tests/ -v
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data, validate_data, load_config
from src.preprocessing import (
    encode_categorical,
    apply_one_hot_encoding,
    split_features_target,
    split_train_test,
)


@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""
    return pd.DataFrame({
        "R&D Spend": [165349.2, 162597.7, 153441.51, 144372.41, 142107.34],
        "Administration": [136897.8, 151377.59, 101145.55, 118671.85, 91391.77],
        "Marketing Spend": [471784.1, 443898.53, 407934.54, 383199.62, 366168.42],
        "State": ["New York", "California", "Florida", "New York", "Florida"],
        "Profit": [192261.83, 191792.06, 191050.39, 182901.99, 166187.94],
    })


@pytest.fixture
def config():
    """Load project configuration."""
    return load_config()


class TestDataLoader:
    """Tests for data loading functions."""

    def test_load_data(self, config):
        df = load_data(config=config)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 50
        assert len(df.columns) == 5

    def test_load_data_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_data(filepath="nonexistent.csv")

    def test_validate_data(self, config):
        df = load_data(config=config)
        report = validate_data(df, config=config)
        assert report["n_rows"] == 50
        assert report["duplicates"] == 0


class TestPreprocessing:
    """Tests for preprocessing functions."""

    def test_encode_categorical(self, sample_data):
        df_encoded, le = encode_categorical(sample_data, column="State")
        assert df_encoded["State"].dtype in [np.int32, np.int64]
        assert len(le.classes_) == 3

    def test_split_features_target(self, sample_data):
        X, y = split_features_target(sample_data, target_column="Profit")
        assert "Profit" not in X.columns
        assert len(y) == 5
        assert X.shape[1] == 4

    def test_split_train_test(self, sample_data):
        X, y = split_features_target(sample_data, target_column="Profit")
        X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.4, random_state=42)
        assert len(X_train) == 3
        assert len(X_test) == 2
        assert len(y_train) == 3
        assert len(y_test) == 2

    def test_one_hot_encoding(self, sample_data):
        df_encoded, _ = encode_categorical(sample_data, column="State")
        X = df_encoded.drop(columns=["Profit"])
        X_ohe, ct = apply_one_hot_encoding(X, categorical_indices=[3])
        assert X_ohe.shape[1] == 5  # 2 OHE + 3 numeric


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
