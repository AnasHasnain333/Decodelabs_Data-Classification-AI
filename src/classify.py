"""
Data Classification Using AI
-----------------------------
Project 2: Build a basic classification model using a small dataset.

This script demonstrates the core supervised learning workflow:
    1. Load and understand a dataset (Iris dataset - 150 samples, 3 classes)
    2. Split the data into training and testing sets
    3. Apply a simple classification algorithm (K-Nearest Neighbors)
    4. Evaluate the model's performance

Author: Anas Hasnain
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import joblib

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "iris.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "knn_model.joblib")
IMAGE_DIR = os.path.join(BASE_DIR, "images")


# ---------------------------------------------------------------------
# Step 1: Load and understand the dataset
# ---------------------------------------------------------------------
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset from a CSV file and print a quick summary."""
    df = pd.read_csv(path)

    print("=" * 60)
    print("STEP 1: Load and Understand the Dataset")
    print("=" * 60)
    print(f"\nDataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    print("First 5 rows:")
    print(df.head())
    print("\nColumn info:")
    print(df.info())
    print("\nClass distribution:")
    print(df["species"].value_counts())
    print("\nSummary statistics:")
    print(df.describe())

    return df


# ---------------------------------------------------------------------
# Step 2: Split the data into training and testing sets
# ---------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split features/labels into train and test sets (80/20 split)."""
    print("\n" + "=" * 60)
    print("STEP 2: Split Data into Training and Testing Sets")
    print("=" * 60)

    X = df.drop(columns=["species"])
    y = df["species"]

    # Encode string labels into integers (setosa=0, versicolor=1, virginica=2)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )

    # Scale features so all columns contribute equally to distance-based models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTraining samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")
    print(f"Split ratio: {int((1 - test_size) * 100)}% train / {int(test_size * 100)}% test")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoder


# ---------------------------------------------------------------------
# Step 3: Apply a simple classification algorithm
# ---------------------------------------------------------------------
def train_model(X_train, y_train, n_neighbors: int = 5) -> KNeighborsClassifier:
    """Train a K-Nearest Neighbors classifier on the training data."""
    print("\n" + "=" * 60)
    print("STEP 3: Train the Classification Model (K-Nearest Neighbors)")
    print("=" * 60)

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)

    print(f"\nModel trained: KNeighborsClassifier(n_neighbors={n_neighbors})")
    return model


# ---------------------------------------------------------------------
# Step 4: Evaluate the model
# ---------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, encoder: LabelEncoder):
    """Evaluate the trained model on the test set and print metrics."""
    print("\n" + "=" * 60)
    print("STEP 4: Evaluate Model Performance")
    print("=" * 60)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    # Confusion matrix plot
    os.makedirs(IMAGE_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix - KNN Classifier")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGE_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"Confusion matrix saved to: {os.path.join(IMAGE_DIR, 'confusion_matrix.png')}")

    return accuracy


# ---------------------------------------------------------------------
# Optional: Exploratory visualization
# ---------------------------------------------------------------------
def visualize_dataset(df: pd.DataFrame):
    """Create a pairplot to visualize relationships between features."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    sns.pairplot(df, hue="species", diag_kind="hist")
    plt.savefig(os.path.join(IMAGE_DIR, "pairplot.png"), dpi=150)
    plt.close()
    print(f"Pairplot saved to: {os.path.join(IMAGE_DIR, 'pairplot.png')}")


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main():
    df = load_data()
    visualize_dataset(df)

    X_train, X_test, y_train, y_test, scaler, encoder = split_data(df)
    model = train_model(X_train, y_train, n_neighbors=5)
    evaluate_model(model, X_test, y_test, encoder)

    # Save the trained model and preprocessing objects for reuse
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "encoder": encoder}, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
