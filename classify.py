import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report


def load_data():
    """Load the Iris dataset and return features, labels, and a pandas DataFrame."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    return X, y, df


def split_data(X, y):
    """Split features and labels into training and testing sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


def train_classifier(X_train, y_train):
    """Train a Decision Tree classifier on the training data."""
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model and print accuracy and classification metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    print("\nEVALUATION")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", report)
    return accuracy, report


def print_feature_importance(model, feature_names):
    """Print the feature importances from the trained Decision Tree."""
    importances = model.feature_importances_
    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values(by="importance", ascending=False)
    print("\nFEATURE IMPORTANCE")
    print(importance_df.to_string(index=False))
    return importance_df


def main():
    # 1. LOAD DATASET
    X, y, df = load_data()
    print("DATASET")
    print("Shape:", df.shape)
    print("First 5 rows:")
    print(df.head())

    # 2. SPLIT DATA
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("\nDATA SPLIT")
    print("Training set size:", X_train.shape[0])
    print("Testing set size:", X_test.shape[0])

    # 3. TRAIN A CLASSIFIER
    model = train_classifier(X_train, y_train)
    print("\nMODEL TRAINING")
    print("Decision Tree classifier has been trained.")

    # 4. EVALUATE THE MODEL
    evaluate_model(model, X_test, y_test)

    # 5. VISUALIZE IMPORTANT FEATURES
    print_feature_importance(model, load_iris().feature_names)


if __name__ == "__main__":
    main()
