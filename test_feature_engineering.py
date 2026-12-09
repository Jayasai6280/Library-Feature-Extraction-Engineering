
import json
import pandas as pd
import pytest

from feature_engineering import (
    load_config,
    load_data,
    extract_features,
    compare_models,
    run_project
)


def create_dataset(path, rows=20):
    categories = ["Programming", "AI", "Data Science", "Database"]

    data = pd.DataFrame({
        "Book_ID": range(101, 101 + rows),
        "Category": [categories[i % 4] for i in range(rows)],
        "Monthly_Issues": [20 + (i * 3) % 40 for i in range(rows)],
        "Available_Copies": [2 + i % 4 for i in range(rows)],
        "Total_Copies": [8 + i % 4 for i in range(rows)],
        "Rating": [4.0 + (i % 9) / 10 for i in range(rows)],
        "Added_Date": [
            "2025-01-10" if i % 2 == 0 else "2025-06-15"
            for i in range(rows)
        ]
    })

    data.to_csv(path, index=False)


def create_config(tmp_path, data_file):
    config = {
        "data_file": str(data_file),
        "output_directory": str(tmp_path / "outputs"),
        "processed_file": "engineered_data.csv",
        "target_column": "Monthly_Issues",
        "test_size": 0.2,
        "random_state": 42,
        "model_features": [
            "Available_Copies", "Total_Copies", "Rating"
        ],
        "engineered_features": [
            "Available_Copies", "Total_Copies", "Rating",
            "Availability_Ratio", "Issue_Ratio",
            "Added_Year", "Added_Month",
            "Added_Quarter", "Book_Age_Days"
        ]
    }

    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return config_file


def test_load_config(tmp_path):
    data_file = tmp_path / "library.csv"
    create_dataset(data_file)
    config = load_config(create_config(tmp_path, data_file))
    assert config["target_column"] == "Monthly_Issues"


def test_feature_extraction(tmp_path):
    data_file = tmp_path / "library.csv"
    create_dataset(data_file)
    config = load_config(create_config(tmp_path, data_file))
    data = load_data(config)
    result = extract_features(data)

    assert "Availability_Ratio" in result.columns
    assert "Issue_Ratio" in result.columns
    assert "Used_Copies" in result.columns
    assert "Added_Year" in result.columns
    assert "Added_Month" in result.columns
    assert "Added_Quarter" in result.columns
    assert "Book_Age_Days" in result.columns


def test_model_comparison(tmp_path):
    data_file = tmp_path / "library.csv"
    create_dataset(data_file)
    config = load_config(create_config(tmp_path, data_file))
    data = extract_features(load_data(config))

    baseline, engineered = compare_models(data, config)

    assert isinstance(baseline, float)
    assert isinstance(engineered, float)


def test_project_runs_successfully(tmp_path):
    data_file = tmp_path / "library.csv"
    create_dataset(data_file)
    config_file = create_config(tmp_path, data_file)

    result = run_project(config_file)

    assert result is not None
    assert (tmp_path / "outputs" / "engineered_data.csv").exists()


def test_empty_dataset(tmp_path):
    data_file = tmp_path / "empty.csv"

    pd.DataFrame(columns=[
        "Book_ID", "Category", "Monthly_Issues",
        "Available_Copies", "Total_Copies",
        "Rating", "Added_Date"
    ]).to_csv(data_file, index=False)

    config = load_config(create_config(tmp_path, data_file))

    with pytest.raises(ValueError):
        load_data(config)


def test_large_dataset(tmp_path):
    data_file = tmp_path / "large.csv"
    create_dataset(data_file, rows=100000)

    config = load_config(create_config(tmp_path, data_file))
    data = load_data(config)
    result = extract_features(data)

    assert len(result) == 100000


def test_wrong_type_input():
    with pytest.raises(TypeError):
        load_config(123)


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.json")


def test_invalid_test_size(tmp_path):
    data_file = tmp_path / "library.csv"
    create_dataset(data_file)

    config_file = create_config(tmp_path, data_file)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["test_size"] = 2
    config_file.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_file)
