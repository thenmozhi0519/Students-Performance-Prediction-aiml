import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# 1. Load and Prepare Data

def load_data(file_path):
    df = pd.read_excel(file_path)
    df = df.dropna()

    required_columns = [
        'Attendance (%)',
        'Study Hours/Day',
        'Participation (%)',
        'Marks (%)'
    ]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Required columns are missing in dataset!")

    X = df[['Attendance (%)', 'Study Hours/Day', 'Participation (%)']]
    y = df['Marks (%)']

    return X, y

# 2. Train and Compare Models

def train_models(X_train, y_train, X_test, y_test):

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Support Vector Regression": SVR(kernel='rbf')
    }

    scores = {}

    print("\nModel Comparison Results")
    print("=" * 40)

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        scores[name] = r2

        print(f"\n{name}")
        print(f"R² Score: {r2:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

    best_model_name = max(scores, key=scores.get)
    best_model = models[best_model_name]

    print("\nBest Model Selected:", best_model_name)

    return best_model

# 3. Prediction Function


def predict_student(model):
    while True:
        try:
            print("\n--- Enter New Student Details ---")

            attendance = float(input("Attendance (%): "))
            study_hours = float(input("Study Hours per Day: "))
            participation = float(input("Participation (%): "))

            student_input = np.array([[attendance, study_hours, participation]])
            predicted_score = model.predict(student_input)[0]

            if predicted_score < 50:
                category = "Improvement Needed"
            elif predicted_score < 70:
                category = "Good"
            else:
                category = "Excellent"

            print(f"\nPredicted Final Percentage: {predicted_score:.2f}%")
            print(f"Performance Category: {category}")

            repeat = input("\nPredict another student? (yes/no): ").lower()
            if repeat != "yes":
                print("Prediction ended successfully.")
                break

        except ValueError:
            print("Invalid input. Please enter numeric values only.")


# 4. Main Execution

if __name__ == "__main__":

    file_path = "student_performance_500.xlsx"   # Keep dataset in same folder

    print("\nLoading dataset...")
    X, y = load_data(file_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    best_model = train_models(X_train, y_train, X_test, y_test)

    joblib.dump(best_model, "best_student_model.pkl")
    print("Best model saved successfully!")

    predict_student(best_model)