# Day 7 – Task 2: Feature Extraction Engineering
## Library Management System

### Project Description
This project applies feature extraction and feature engineering techniques to a Library Management System dataset using Python and Machine Learning.

### Objectives
- Create useful helper variables from existing library data.
- Calculate availability and issue ratios.
- Extract date components such as year, month, and quarter.
- Calculate book age in days.
- Compare baseline and engineered-feature model performance using R-squared.

### Technologies Used
- Python
- Pandas
- Scikit-learn
- NumPy
- Pytest

### Feature Engineering Techniques
1. Availability Ratio = Available Copies / Total Copies
2. Issue Ratio = Monthly Issues / Total Copies
3. Used Copies = Total Copies - Available Copies
4. Extracted Added Year, Month, and Quarter.
5. Calculated Book Age in Days.

### Machine Learning
Linear Regression is used to build two models:
- Baseline model using original features.
- Engineered model using original and newly created features.

Their R-squared scores are compared to evaluate performance.

### Configuration
Project settings are stored in `config.json`, including dataset path, output folder, model features, test size, and random state.

### Input Validation and Error Handling
The program checks required columns, missing values, numeric data, date values, and invalid copy counts. Errors are recorded in `feature_engineering_errors.log`.

### Automated Testing
Run tests using:

```bash
python -m pytest -v
```

The test suite covers configuration loading, feature extraction, model comparison, successful execution, empty datasets, large datasets, wrong-type inputs, missing configuration, and invalid test size.

### How to Run

Install required libraries:

```bash
python -m pip install pandas numpy scikit-learn pytest
```

Run the project:

```bash
python feature_engineering.py
```

### Expected Output
- Engineered library dataset saved in the `outputs` folder.
- Baseline R-squared score.
- Engineered R-squared score.
- Feature engineering performance comparison.

### Outcome
Successfully developed a Library Management System feature engineering application with ratio-based features, date components, model comparison, external configuration, input validation, error logging, and automated edge-case testing.