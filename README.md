# 💸 Personal Expense Predictor

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)

An end-to-end Machine Learning pipeline that predicts a user's **expense amount** based on historical transaction data. The project processes raw spending data, engineers meaningful features, and trains multiple regression models to forecast how much a user is likely to spend.

---

## 🚀 Features

- **Data Preprocessing**: Cleans raw transaction data — handles missing values, fixes date formats, removes duplicates, and standardizes text columns.
- **Feature Engineering**: Extracts temporal features (day, month, weekday), creates binary indicators (is_weekend), and encodes categorical variables.
- **Multiple Models**: Implements both **Linear Regression** (baseline) and **Random Forest Regressor** (main model).
- **Model Evaluation**: Comprehensive metrics including MAE, MSE, and R² with side-by-side model comparison.
- **Insights**: Visualizes Feature Importance to show which factors (category, payment method, month) drive spending predictions.

---

## 📂 Project Structure

```text
personal_expense_predictor/
│
├── data/
│   ├── raw/                  # Raw dataset (expenses.csv)
│   └── processed/            # Cleaned data and engineered features
│
├── models/                   # Saved trained models (.pkl files)
│
├── src/                      # Source code for the pipeline
│   ├── preprocess.py         # Data cleaning and missing value handling
│   ├── features.py           # Feature engineering
│   ├── train.py              # Model training
│   └── evaluate.py           # Model evaluation and visualization
│
├── visuals/                  # Generated plots and evaluation charts
├── main.py                   # Main entry point to run the full pipeline
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🛠️ Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Installation

Clone the repository and set up a virtual environment:

```bash
cd personal_expense_predictor

# Create and activate virtual environment
python -m venv venv

venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 3. Usage

Run the entire pipeline with a single command:

```bash
python main.py
```

This executes all steps automatically in order:

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `preprocess.py` | Cleans raw data and saves to `data/processed/` |
| 2 | `features.py` | Engineers features and encodes categories |
| 3 | `train.py` | Trains both models and saves to `models/` |
| 4 | `evaluate.py` | Evaluates models and saves charts to `visuals/` |

---

## 📊 Results

| Model             | MAE    | MSE       | R²   |
|-------------------|--------|-----------|------|
| Linear Regression | 434.78 | 388424.37 | 0.26 |
| Random Forest     | 184.14 | 73741.15  | 0.86 |

**Winner: Random Forest with R² of 0.86**

### Top Features Driving Predictions

| Feature        | Importance |
|----------------|------------|
| category       | 57%        |
| payment_method | 17%        |
| merchant       | 6.6%       |
| month          | 5.7%       |

---

## 📈 Visualizations

After running the pipeline, check the `visuals/` folder for:

- **Actual vs Predicted** — Scatter plots showing how close predictions are to real values for both models
- **Feature Importance** — Bar chart showing which features matter most in Random Forest predictions

---

## 🧪 Technologies Used

- **Python** — Core programming language
- **Pandas** — Data manipulation and cleaning
- **Scikit-Learn** — ML models, encoding, train-test split, and metrics
- **Matplotlib / Seaborn** — Data visualization
- **Joblib** — Model serialization

---

## 💡 What I Learned

- How to build a complete ML pipeline from raw data to evaluation
- Feature engineering concepts like temporal extraction, binary indicators and label encoding
- Why Random Forest outperforms Linear Regression on non-linear data like personal spending
- The importance of avoiding data leakage by dropping outcome-based columns
- How to use feature importance to explain what drives model predictions

---

## 📝 License
This project is for educational purposes. Feel free to use and modify it.