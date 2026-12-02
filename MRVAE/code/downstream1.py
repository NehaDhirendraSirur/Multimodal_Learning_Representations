import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import json

# Function to run the updated regression task
def run_regression_task():
    # Paths for dataset and results
    train_csv_path = r'MRVAE/dataset/train_books.csv'
    test_csv_path = r'MRVAE/dataset/test_books.csv'
    results_path = r'MRVAE/results/'
    os.makedirs(results_path, exist_ok=True)

    # Load ratings data
    train_data = pd.read_csv(train_csv_path)
    test_data = pd.read_csv(test_csv_path)

    # Extract and scale ratings
    train_ratings = train_data['Ratings'].values
    test_ratings = test_data['Ratings'].values

    scaler = StandardScaler()
    train_ratings_scaled = scaler.fit_transform(train_ratings.reshape(-1, 1))
    test_ratings_scaled = scaler.transform(test_ratings.reshape(-1, 1))

    # Load the saved representations
    joint_rep_path = os.path.join(results_path, 'joint_representation.npy')
    full_combined_rep_path = os.path.join(results_path, 'full_combined_representation.npy')

    joint_rep = np.load(joint_rep_path)
    full_combined_rep = np.load(full_combined_rep_path)

    # Align lengths of representations and ratings
    min_len = min(len(train_ratings_scaled), len(joint_rep), len(full_combined_rep))
    train_ratings_scaled = train_ratings_scaled[:min_len]
    joint_rep = joint_rep[:min_len]
    full_combined_rep = full_combined_rep[:min_len]

    # Ensure representations are 2D
    if joint_rep.ndim != 2:
        joint_rep = joint_rep.reshape(joint_rep.shape[0], -1)
    if full_combined_rep.ndim != 2:
        full_combined_rep = full_combined_rep.reshape(full_combined_rep.shape[0], -1)

    # Train and test separate models for each representation
    # Regression with Random Forest (using joint representation)
    X_train_joint, X_test_joint, y_train_joint, y_test_joint = train_test_split(joint_rep, train_ratings_scaled, test_size=0.2, random_state=42)
    rf_model_joint = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model_joint.fit(X_train_joint, y_train_joint)

    # Evaluate on test data for joint representation
    predictions_joint = rf_model_joint.predict(X_test_joint)
    mse_joint = mean_squared_error(y_test_joint, predictions_joint)
    mae_joint = mean_absolute_error(y_test_joint, predictions_joint)

    print("Joint Representation - MSE:", mse_joint)
    print("Joint Representation - MAE:", mae_joint)

    # Regression with Random Forest (using full combined representation)
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(full_combined_rep, train_ratings_scaled, test_size=0.2, random_state=42)
    rf_model_full = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model_full.fit(X_train_full, y_train_full)

    # Evaluate on test data for full combined representation
    predictions_full = rf_model_full.predict(X_test_full)
    mse_full = mean_squared_error(y_test_full, predictions_full)
    mae_full = mean_absolute_error(y_test_full, predictions_full)

    print("Full Combined Representation - MSE:", mse_full)
    print("Full Combined Representation - MAE:", mae_full)

    # Save results
    results = {
        "Joint Representation": {
            "MSE": mse_joint,
            "MAE": mae_joint
        },
        "Full Combined Representation": {
            "MSE": mse_full,
            "MAE": mae_full
        }
    }

    results_file_path = os.path.join(results_path, 'downstream1_results_separate.json')
    with open(results_file_path, 'w') as json_file:
        json.dump(results, json_file, indent=4)

    print("Results saved successfully!")

    # Plot actual vs. predicted ratings for both models
    def plot_results(actual, predicted, title, save_path):
        plt.figure(figsize=(8, 6))
        plt.scatter(actual, predicted, alpha=0.6, color='blue', label='Predictions')
        plt.plot([min(actual), max(actual)], [min(actual), max(actual)], color='red', linestyle='--', label='Ideal')
        plt.xlabel('Actual Ratings')
        plt.ylabel('Predicted Ratings')
        plt.title(title)
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.show()

    # Plot for Joint Representation
    plot_results(
        y_test_joint.flatten(),
        predictions_joint.flatten(),
        "Joint Representation: Actual vs Predicted Ratings",
        os.path.join(results_path, 'joint_representation_plot.png')
    )

    # Plot for Full Combined Representation
    plot_results(
        y_test_full.flatten(),
        predictions_full.flatten(),
        "Full Combined Representation: Actual vs Predicted Ratings",
        os.path.join(results_path, 'full_combined_representation_plot.png')
    )

# Run the updated regression task
run_regression_task()
