import pandas as pd
import os


def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_text_columns(df):
    text_columns = ["category", "payment_method", "merchant", "location"]

    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].str.strip()        # Remove leading/trailing spaces
            df[col] = df[col].str.title()        # Capitalize first letter of each word

    print("Text columns cleaned")
    return df


def fix_date_column(df):
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

    print("Date column fixed")
    return df


def handle_missing_values(df):
    # Drop rows where date or amount is missing 
    df.dropna(subset=["date", "amount"], inplace=True)

    # Fill missing numbers with median
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # Fill missing text with 'Unknown'
    text_columns = ["category", "payment_method", "merchant", "location"]
    for col in text_columns:
        if col in df.columns:
            df[col].fillna("Unknown", inplace=True)

    print("Missing values handled")
    return df


def remove_duplicates(df):
    before = len(df)
    df.drop_duplicates(inplace=True)
    after = len(df)
    print(f"Duplicates removed: {before - after} rows dropped")
    return df


def save_data(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to: {output_path}")


def preprocess():
    raw_path = "data/raw/expenses.csv"
    processed_path = "data/processed/expenses_cleaned.csv"

    df = load_data(raw_path)
    df = clean_text_columns(df)
    df = fix_date_column(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    save_data(df, processed_path)

    print("\nPreprocessing complete!")
    return df


if __name__ == "__main__":
    preprocess()