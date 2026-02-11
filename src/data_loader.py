"""
Data Loader Module
==================

Functions to load and validate the 50 Startups dataset.
"""

import os
import pandas as pd
import yaml


def load_config(config_path="config/config.yaml"):
    """
    Load project configuration from YAML file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Configuration dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(filepath=None, config=None):
    """
    Load the 50 Startups dataset from CSV.

    Parameters
    ----------
    filepath : str, optional
        Path to the CSV file.
    config : dict, optional
        Configuration dictionary. If provided and filepath is None,
        the path is read from config.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    ValueError
        If required columns are missing.
    """
    if filepath is None:
        if config is None:
            config = load_config()
        filepath = config["data"]["raw_path"]

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    df = pd.read_csv(filepath)
    print(f"✅ Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    return df


def validate_data(df, config=None):
    """
    Validate the dataset structure and content.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    config : dict, optional
        Configuration dictionary.

    Returns
    -------
    dict
        Validation report with statistics.
    """
    if config is None:
        config = load_config()

    report = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "duplicates": df.duplicated().sum(),
    }

    # Check required columns
    required = config["data"]["feature_columns"] + [config["data"]["target_column"]]
    missing_cols = [col for col in required if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print(f"✅ Validation passed: {report['n_rows']} rows, "
          f"{report['n_columns']} columns, "
          f"{report['duplicates']} duplicates")

    return report


if __name__ == "__main__":
    config = load_config()
    df = load_data(config=config)
    report = validate_data(df, config=config)
    print("\n📊 Dataset info:")
    print(df.describe())
