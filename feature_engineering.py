

import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

logging.basicConfig(
    filename="feature_engineering_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config(config_path="config.json"):
    if not isinstance(config_path, (str, Path)):
        raise TypeError("Configuration path must be a string or Path.")

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError("Configuration file not found.")

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    required = [
        "data_file",
        "output_directory",
        "processed_file",
        "target_column",
        "test_size",
        "random_state",
        "model_features",
        "engineered_features"
    ]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration setting: {key}")

    if not isinstance(config["test_size"], (int, float)):
        raise TypeError("test_size must be numeric.")

    if not 0 < config["test_size"] < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not isinstance(config["model_features"], list):
        raise TypeError("model_features must be a list.")

    if not isinstance(config["engineered_features"], list):
        raise TypeError("engineered_features must be a list.")

    return config


def load_data(config):
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a dictionary.")

    data = pd.read_csv(config["data_file"])

    if data.empty:
        raise ValueError("Dataset is empty.")

    required_columns = [
        "Book_ID",
        "Category",
        "Monthly_Issues",
        "Available_Copies",
        "Total_Copies",
        "Rating",
        "Added_Date"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing column: {column}")

    if data[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    numeric_columns = [
        "Book_ID",
        "Monthly_Issues",
        "Available_Copies",
        "Total_Copies",
        "Rating"
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"{column} must contain numeric values.")

    if (data["Total_Copies"] <= 0).any():
        raise ValueError("Total copies must be greater than zero.")

    if (data["Available_Copies"] < 0).any():
        raise ValueError("Available copies cannot be negative.")

    if (data["Available_Copies"] > data["Total_Copies"]).any():
        raise ValueError("Available copies cannot exceed total copies.")

    if (data["Monthly_Issues"] < 0).any():
        raise ValueError("Monthly issues cannot be negative.")

    if (data["Rating"] < 0).any() or (data["Rating"] > 5).any():
        raise ValueError("Ratings must be between 0 and 5.")

    data["Added_Date"] = pd.to_datetime(
        data["Added_Date"], errors="raise"
    )

    return data


def extract_features(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if data.empty:
        raise ValueError("Cannot engineer features from empty data.")

    required = [
        "Monthly_Issues",
        "Available_Copies",
        "Total_Copies",
        "Added_Date"
    ]

    for column in required:
        if column not in data.columns:
            raise ValueError(f"Missing feature column: {column}")

    result = data.copy()

    result["Availability_Ratio"] = (
        result["Available_Copies"] / result["Total_Copies"]
    )

    result["Issue_Ratio"] = (
        result["Monthly_Issues"] / result["Total_Copies"]
    )

    result["Used_Copies"] = (
        result["Total_Copies"] - result["Available_Copies"]
    )

    result["Added_Year"] = result["Added_Date"].dt.year
    result["Added_Month"] = result["Added_Date"].dt.month
    result["Added_Quarter"] = result["Added_Date"].dt.quarter

    reference_date = pd.Timestamp("2026-12-09")

    result["Book_Age_Days"] = (
        reference_date - result["Added_Date"]
    ).dt.days

    return result


def compare_models(data, config):
    target = config["target_column"]

    baseline_features = config["model_features"]
    engineered_features = config["engineered_features"]

    for column in [target] + baseline_features + engineered_features:
        if column not in data.columns:
            raise ValueError(f"Model column not found: {column}")

    if len(data) < 5:
        raise ValueError("At least 5 records are required.")

    if data[baseline_features + engineered_features + [target]].isnull().any().any():
        raise ValueError("Model data contains missing values.")

    X_base = data[baseline_features]
    X_engineered = data[engineered_features]
    y = data[target]

    X_base_train, X_base_test, y_train, y_test = train_test_split(
        X_base,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"]
    )

    X_eng_train, X_eng_test, _, _ = train_test_split(
        X_engineered,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"]
    )

    baseline_model = LinearRegression()
    baseline_model.fit(X_base_train, y_train)

    engineered_model = LinearRegression()
    engineered_model.fit(X_eng_train, y_train)

    baseline_predictions = baseline_model.predict(X_base_test)
    engineered_predictions = engineered_model.predict(X_eng_test)

    baseline_r2 = r2_score(y_test, baseline_predictions)
    engineered_r2 = r2_score(y_test, engineered_predictions)

    print("\nMODEL COMPARISON")
    print("--------------------------")
    print("Baseline R-squared:", round(baseline_r2, 4))
    print("Engineered R-squared:", round(engineered_r2, 4))

    if engineered_r2 > baseline_r2:
        print("Feature engineering improved the R-squared score.")
    else:
        print("Feature engineering did not improve the score on this test split.")

    return float(baseline_r2), float(engineered_r2)


def run_project(config_path="config.json"):
    try:
        config = load_config(config_path)
        data = load_data(config)

        print("Library dataset loaded successfully.")

        engineered_data = extract_features(data)

        output_dir = Path(config["output_directory"])
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / config["processed_file"]
        engineered_data.to_csv(output_file, index=False)

        print("\nNEW FEATURES CREATED:")
        print(
            engineered_data[
                [
                    "Availability_Ratio",
                    "Issue_Ratio",
                    "Used_Copies",
                    "Added_Year",
                    "Added_Month",
                    "Added_Quarter",
                    "Book_Age_Days"
                ]
            ].head()
        )

        scores = compare_models(engineered_data, config)

        print("\nProcessed dataset saved:", output_file)
        print("\nFeature engineering completed successfully!")

        return scores

    except Exception as error:
        logging.exception("Feature engineering failed: %s", error)
        print("Error:", error)
        return None


if __name__ == "__main__":
    run_project()
