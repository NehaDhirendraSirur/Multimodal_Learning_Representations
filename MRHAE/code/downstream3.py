import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Normalize the ratings using Min-Max scaling
def normalize_ratings(ratings):
    scaler = MinMaxScaler()
    return scaler.fit_transform(ratings.reshape(-1, 1))

# Transform normalized ratings into categories (Low, Medium, High)
def transform_ratings_to_classes(normalized_ratings):
    """
    Transform normalized ratings into classes:
    - Low: 0.0-0.3
    - Medium: 0.3-0.6
    - High: 0.6-1.0
    """
    classes = []
    for rating in normalized_ratings:
        if rating <= 0.3:
            classes.append(0)  # Low
        elif rating <= 0.6:
            classes.append(1)  # Medium
        else:
            classes.append(2)  # High
    return np.array(classes)


def run_classification_task():
    print("Running classification...")

    # Load the joint representation
    joint_representation_path = r'MRHAE\results\joint_representation.npy'
    joint_representation = np.load(joint_representation_path)

    # Load the combined representation
    combined_representation_path = r'MRHAE\results\full_combined_representation.npy'
    combined_representation = np.load(combined_representation_path)

    # Load the ratings data
    paired_data_path = r'MRHAE\dataset\test_books.csv'
    try:
        paired_data_df = pd.read_csv(paired_data_path, encoding='utf-8')
        ratings = paired_data_df['Ratings'].values
    except Exception as e:
        print(f"Error reading {paired_data_path}: {e}")
        return

    # Normalize ratings
    normalized_ratings = normalize_ratings(ratings)
    y = transform_ratings_to_classes(normalized_ratings)
    
    # Train-test split for joint representation
    X_train, X_test, y_train, y_test = train_test_split(joint_representation, y, test_size=0.2, random_state=42)

    # Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Predict on the test set
    y_pred = model.predict(X_test)

    # Accuracy
    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy (Joint Representation): {overall_accuracy:.4f}")
    
    # Per-class accuracy and F1 Score
    unique_classes = np.unique(y)
    print("\nPer-class Metrics for Joint Representation:")
    for i in range(len(np.unique(y))):
        if i in unique_classes:
            class_indices = (y_test == i)
            class_accuracy = accuracy_score(y_test[class_indices], y_pred[class_indices])
            print(f"  Accuracy for Class {i}: {class_accuracy:.4f}")
        else:
            print(f"  Accuracy for Class {i}: No samples in test set")
    
    # Overall F1 Score and per-class F1
    overall_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    print(f"\nOverall F1 Score (Joint Representation): {overall_f1:.4f}")
    for i, score in enumerate(per_class_f1):
        print(f"  F1 Score for Class {i}: {score:.4f}")
    
    # Confusion matrix
    all_classes = [0, 1, 2]
    confusion = confusion_matrix(y_test, y_pred, labels=all_classes)
    print("\nConfusion matrix (Joint Representation):")
    print(confusion)
    print("-" * 50)

    # Train-test split for combined representation
    X_train, X_test, y_train, y_test = train_test_split(combined_representation, y, test_size=0.2, random_state=42)

    # Logistic Regression model
    model.fit(X_train, y_train)
    
    # Predict on the test set
    y_pred = model.predict(X_test)

    # Accuracy
    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy (Combined Representation): {overall_accuracy:.4f}")
    
    # Per-class accuracy and F1 Score
    unique_classes = np.unique(y)
    print("\nPer-class Metrics for Combined Representation:")
    for i in range(len(np.unique(y))):
        if i in unique_classes:
            class_indices = (y_test == i)
            class_accuracy = accuracy_score(y_test[class_indices], y_pred[class_indices])
            print(f"  Accuracy for Class {i}: {class_accuracy:.4f}")
        else:
            print(f"  Accuracy for Class {i}: No samples in test set")
    
    # Overall F1 Score and per-class F1
    overall_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    print(f"\nOverall F1 Score (Combined Representation): {overall_f1:.4f}")
    for i, score in enumerate(per_class_f1):
        print(f"  F1 Score for Class {i}: {score:.4f}")
    
    # Confusion matrix
    confusion = confusion_matrix(y_test, y_pred, labels=all_classes)
    print("\nConfusion matrix (Combined Representation):")
    print(confusion)
    print("-" * 50)

# Example usage
if __name__ == "__main__":
    run_classification_task()
