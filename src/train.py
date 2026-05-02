import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib
import os


def load_features(filepath):
    df = pd.read_csv(filepath)
    print(f"Feature data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def split_features_target(df):
    X = df.drop(columns=["amount"])   # All columns except amount
    y = df["amount"]                  # Only the amount column

    print(f"Features (X): {list(X.columns)}")
    print(f"Target (y): amount")
    return X, y


def split_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f" Train size: {X_train.shape[0]} rows")
    print(f" Test size:  {X_test.shape[0]} rows")
    return X_train, X_test, y_train, y_test


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Linear Regression trained")
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print("Random Forest trained")
    return model


def save_model(model, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Model saved to: {output_path}")


def train():
    features_path = "data/processed/expenses_features.csv"

    df                              = load_features(features_path)
    X, y                            = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # Train both models
    lr_model = train_linear_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # Save both models
    save_model(lr_model, "models/linear_regression.pkl")
    save_model(rf_model, "models/random_forest.pkl")

    print("\nTraining complete!")

    return X_test, y_test, lr_model, rf_model


if __name__ == "__main__":
    train()