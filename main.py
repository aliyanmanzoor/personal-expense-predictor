import sys
import os

# Add src/ to the path so Python can find our modules
sys.path.append("src")

from preprocess import preprocess
from features import build_features
from train import train
from evaluate import evaluate


def main():
    print("=" * 50)
    print("   PERSONAL EXPENSE PREDICTOR - PIPELINE")
    print("=" * 50)

    # Step 1: Clean the raw data
    print("\n1. Preprocessing data...")
    preprocess()

    # Step 2: Engineer features
    print("\n2. Building features...")
    build_features()

    # Step 3: Train models
    print("\n3. Training models...")
    train()

    # Step 4: Evaluate models
    print("\n4. Evaluating models...")
    evaluate()

    print("\n" + "=" * 50)
    print("   PIPELINE COMPLETE")
    print("   Cleaned data   -> data/processed/")
    print("   Trained models -> models/")
    print("   Charts         -> visuals/")
    print("=" * 50)


if __name__ == "__main__":
    main()