import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


def load_models():
    lr_model = joblib.load("models/linear_regression.pkl")
    rf_model = joblib.load("models/random_forest.pkl")

    print("Models loaded successfully")
    return lr_model, rf_model


def load_test_data():
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("data/processed/expenses_features.csv")

    X = df.drop(columns=["amount"])
    y = df["amount"]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Test data loaded: {X_test.shape[0]} rows")
    return X_test, y_test


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    print(f"\n{model_name} Results:")
    print(f"   MAE  (avg ₹ error)     : {mae:.2f}")
    print(f"   MSE  (penalized error) : {mse:.2f}")
    print(f"   R²   (model accuracy)  : {r2:.4f}")

    return y_pred, mae, mse, r2


def plot_actual_vs_predicted(y_test, y_pred, model_name, filename):
    os.makedirs("visuals", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, color="steelblue", label="Predictions")
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             color="red", linewidth=2, label="Perfect Prediction")

    plt.title(f"Actual vs Predicted — {model_name}")
    plt.xlabel("Actual Amount")
    plt.ylabel("Predicted Amount")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"visuals/{filename}")
    plt.close()

    print(f"Chart saved: visuals/{filename}")


def plot_feature_importance(model, feature_names):
    importance = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature":    feature_names,
        "Importance": importance
    }).sort_values("Importance", ascending=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=feat_df, x="Importance", y="Feature", palette="Blues_r")
    plt.title("Feature Importance — Random Forest")
    plt.tight_layout()
    plt.savefig("visuals/feature_importance_rf.png")
    plt.close()

    print("Chart saved: visuals/feature_importance_rf.png")
    print("\nTop features driving expense predictions:")
    print(feat_df.to_string(index=False))


def compare_models(lr_metrics, rf_metrics):
    print("\n" + "="*50)
    print("        MODEL COMPARISON SUMMARY")
    print("="*50)
    print(f"{'Metric':<15} {'Linear Reg':>15} {'Random Forest':>15}")
    print("-"*50)
    print(f"{'MAE':<15} {lr_metrics[0]:>15.2f} {rf_metrics[0]:>15.2f}")
    print(f"{'MSE':<15} {lr_metrics[1]:>15.2f} {rf_metrics[1]:>15.2f}")
    print(f"{'R²':<15} {lr_metrics[2]:>15.4f} {rf_metrics[2]:>15.4f}")
    print("="*50)

    # Tells which model won
    if rf_metrics[2] > lr_metrics[2]:
        print("\nRandom Forest is good(higher R²)")
    else:
        print("\nLinear Regression is good(higher R²)")


def evaluate():
    lr_model, rf_model = load_models()
    X_test, y_test     = load_test_data()

    # Evaluate both models
    lr_pred, lr_mae, lr_mse, lr_r2 = evaluate_model(lr_model, X_test, y_test, "Linear Regression")
    rf_pred, rf_mae, rf_mse, rf_r2 = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # Generate charts
    plot_actual_vs_predicted(y_test, lr_pred, "Linear Regression", "actual_vs_predicted_lr.png")
    plot_actual_vs_predicted(y_test, rf_pred, "Random Forest",      "actual_vs_predicted_rf.png")
    plot_feature_importance(rf_model, X_test.columns)

    # Compare side by side
    compare_models(
        (lr_mae, lr_mse, lr_r2),
        (rf_mae, rf_mse, rf_r2)
    )

    print("\nEvaluation complete!")


if __name__ == "__main__":
    evaluate()