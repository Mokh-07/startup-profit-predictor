"""
Preprocessing Module
====================

Data preprocessing, feature engineering, and transformation functions
for the 50 Startups regression pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

from src.data_loader import load_config


def encode_categorical(df, column="State"):
    """
    Encode a categorical column using LabelEncoder.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Name of the categorical column.

    Returns
    -------
    tuple
        (modified DataFrame, fitted LabelEncoder)
    """
    le = LabelEncoder()
    df = df.copy()
    df[column] = le.fit_transform(df[column])
    print(f"✅ LabelEncoded '{column}': {list(le.classes_)}")
    return df, le


def apply_one_hot_encoding(X, categorical_indices=None):
    """
    Apply OneHotEncoding to categorical features using ColumnTransformer.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    categorical_indices : list of int, optional
        Indices of categorical columns. Defaults to [3] (State column).

    Returns
    -------
    tuple
        (transformed X as DataFrame, fitted ColumnTransformer)
    """
    if categorical_indices is None:
        categorical_indices = [3]

    ct = ColumnTransformer(
        transformers=[
            ("state", OneHotEncoder(drop="first", sparse_output=False), categorical_indices)
        ],
        remainder="passthrough"
    )

    X_transformed = ct.fit_transform(X)
    feature_names = ct.get_feature_names_out()
    X_df = pd.DataFrame(X_transformed, columns=feature_names)

    print(f"✅ OneHotEncoding applied: {X_df.shape[1]} features")
    return X_df, ct


def split_features_target(df, target_column="Profit"):
    """
    Split DataFrame into features (X) and target (y).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    target_column : str
        Name of the target column.

    Returns
    -------
    tuple
        (X, y) as DataFrames/Series.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    print(f"✅ Features: {list(X.columns)} | Target: '{target_column}'")
    return X, y


def split_train_test(X, y, test_size=0.15, random_state=42):
    """
    Split data into training and testing sets.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    test_size : float
        Proportion of data for testing.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"✅ Train/Test split: {len(X_train)} train / {len(X_test)} test "
          f"(test_size={test_size}, seed={random_state})")
    return X_train, X_test, y_train, y_test


def full_preprocessing_pipeline(df, config=None):
    """
    Execute the complete preprocessing pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame.
    config : dict, optional
        Configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing all preprocessed components.
    """
    if config is None:
        config = load_config()

    print("\n" + "=" * 60)
    print("🔄 PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Split features and target
    X, y = split_features_target(df, config["data"]["target_column"])

    # Step 2: Encode categorical
    X, le = encode_categorical(X, column="State")

    # Step 3: OneHotEncoding
    X, ct = apply_one_hot_encoding(X, categorical_indices=[3])

    print("=" * 60)
    print("✅ Preprocessing complete!\n")

    return {
        "X": X,
        "y": y,
        "label_encoder": le,
        "column_transformer": ct,
    }
