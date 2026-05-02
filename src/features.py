import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os


def load_cleaned_data(filepath):
    df = pd.read_csv(filepath, parse_dates=["date"])
    print(f"Cleaned data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def extract_date_features(df):
    df["day"]     = df["date"].dt.day        # 1 to 31
    df["month"]   = df["date"].dt.month      # 1 to 12
    df["weekday"] = df["date"].dt.weekday    # 0 = Monday, 6 = Sunday
    df["year"]    = df["date"].dt.year       # e.g. 2024

    print("Date features extracted: day, month, weekday, year")
    return df


def add_weekend_feature(df):
    """
    weekday >= 5 means Saturday (5) or Sunday (6) → is_weekend = 1
    weekday <  5 means Monday to Friday            → is_weekend = 0
    """
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    print("Weekend indicator added: is_weekend (0 = weekday, 1 = weekend)")
    return df


def fix_yes_no_columns(df):
    yes_no_columns = ["is_recurring"]

    for col in yes_no_columns:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    print("Yes/No columns converted to 1/0")
    return df


def encode_categories(df):
    categorical_columns = ["category", "payment_method", "merchant", "location"]

    le = LabelEncoder()

    for col in categorical_columns:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    print("Categorical columns encoded:", categorical_columns)
    return df


def drop_unnecessary_columns(df):
    columns_to_drop = ["date"]
    useless = ["transaction_id", "notes", "day_of_week"]
    for col in useless:
        if col in df.columns:
            columns_to_drop.append(col)

    if "budget_exceeded" in df.columns:
        columns_to_drop.append("budget_exceeded")

    df.drop(columns=columns_to_drop, inplace=True)
    print(f"Dropped columns: {columns_to_drop}")
    return df


def save_features(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Feature dataset saved to: {output_path}")


def build_features():
    cleaned_path  = "data/processed/expenses_cleaned.csv"
    features_path = "data/processed/expenses_features.csv"

    df = load_cleaned_data(cleaned_path)
    df = extract_date_features(df)
    df = add_weekend_feature(df)
    df = fix_yes_no_columns(df)
    df = encode_categories(df)
    df = drop_unnecessary_columns(df)
    save_features(df, features_path)

    print("\nFeature engineering complete!")
    print(f"   Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Columns ready for model: {list(df.columns)}")
    return df


if __name__ == "__main__":
    build_features()