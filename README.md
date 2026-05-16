# Advertising Budget Optimization & Sales Prediction

A machine learning web application that analyzes how advertising budgets across TV, Radio, and Newspaper channels influence product sales.  
The application uses Polynomial Regression to model non-linear relationships and demonstrate diminishing returns in marketing spend.

Built with Streamlit, this interactive dashboard allows users to simulate advertising budgets and instantly observe predicted sales outcomes.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Application Workflow](#application-workflow)
- [Model Details](#model-details)
- [Configuration](#configuration)
- [Dependencies](#dependencies)
- [Example Output](#example-output)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [Contributors](#contributors)
- [License](#license)

---

## Overview

Marketing teams often struggle to determine how much budget should be allocated to different advertising channels. Spending too little may limit reach, while overspending can lead to diminishing returns.

This project provides an interactive dashboard that:

- Trains a polynomial regression model on historical advertising data
- Predicts expected product sales
- Demonstrates diminishing returns at higher advertising budgets
- Allows users to experiment with different budget allocations

The application is built with Streamlit for real-time interaction and visualization.

---

## Features

- Interactive budget sliders for TV, Radio, and Newspaper advertising
- Polynomial regression model to capture non-linear trends
- Real-time sales prediction
- Model performance metrics including R² and RMSE
- Visualizations showing diminishing returns in advertising spend
- Dataset preview for transparency and exploration

---

## Project Structure

<details>
<summary>Expand project directory</summary>

```
project-directory/

├── app.py                # Streamlit application
├── advertising.csv       # Advertising dataset
├── README.md             # Project documentation
└── requirements.txt      # Python dependencies (optional)
```

</details>

---

## Dataset

The dataset contains advertising spending across three channels and the resulting sales.

| Column | Description |
|------|-------------|
| TV | Advertising budget allocated to TV |
| Radio | Advertising budget allocated to Radio |
| Newspaper | Advertising budget allocated to Newspaper |
| Sales | Product sales generated |

Dataset size:

- Rows: 200
- Features: 3
- Target: Sales

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/shahrukhfu/advertising-sales-predictor.git
cd advertising-sales-predictor
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv venv
```

Activate the environment:

Mac/Linux

```bash
source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Once launched, open the local browser URL shown in the terminal (usually):

```
http://localhost:8501
```

---

## Application Workflow

<details>
<summary>Expand workflow explanation</summary>

1. Load advertising dataset  
2. Preprocess features  
3. Generate polynomial features (degree = 2)  
4. Split dataset into training and testing sets  
5. Train linear regression model on polynomial features  
6. Evaluate model performance  
7. Allow user to simulate budgets through sidebar sliders  
8. Predict sales based on custom input  
9. Display visualizations and metrics  

</details>

---

## Model Details

### Model Type

Polynomial Regression

### Feature Engineering

PolynomialFeatures (degree = 2) are used to capture curvature in the relationship between advertising spend and sales.

Example transformation:

```
TV
Radio
Newspaper

↓

TV
Radio
Newspaper
TV²
Radio²
Newspaper²
TV×Radio
TV×Newspaper
Radio×Newspaper
```

### Evaluation Metrics

| Metric | Description |
|------|-------------|
| R² Score | Measures model explanatory power |
| RMSE | Root Mean Squared Error |

---

## Configuration

Inside `app.py`, the following configuration parameters can be modified:

| Parameter | Description |
|----------|-------------|
| Polynomial degree | Controls model complexity |
| Test size | Train/test split ratio |
| Random state | Reproducibility of results |

Example:

```python
PolynomialFeatures(degree=2)
train_test_split(test_size=0.2, random_state=42)
```

---

## Dependencies

Core libraries used in the project:

- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

Optional `requirements.txt`:

```
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## Example Output

The application dashboard provides:

1. Interactive prediction panel  
2. Model performance metrics  
3. Dataset preview  
4. Advertising channel response curves  
5. Strategic insights  

Visualizations demonstrate how increased spending eventually produces smaller gains in sales.

---

## Troubleshooting

### Dataset not found

Error message:

```
Please download the Advertising Dataset and place 'Advertising.csv' in the project directory
```

Solution:

Ensure the dataset file is located in the same directory as `app.py`.

---

### Streamlit not launching

Try running:

```bash
python -m streamlit run app.py
```

---

### Dependency issues

Upgrade pip and reinstall packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Future Improvements

Possible enhancements:

- Hyperparameter tuning
- Additional marketing channels
- Model comparison (Random Forest, Gradient Boosting)
- Budget optimization recommendations
- Deployment on Streamlit Cloud
- Export reports for marketing teams

---

## Contributors

Project developed for advertising budget analysis and machine learning demonstration.

To contribute:

1. Fork the repository
2. Create a new branch
3. Submit a pull request

---

## License

This project is licensed under the MIT License.

You are free to use, modify, and distribute this software with attribution.
