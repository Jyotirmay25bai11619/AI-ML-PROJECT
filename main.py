"""
Intelligent Medical Risk Assessment & Triage System (IMRATS)
Author: Jyotirmay Mahendra Adwant (25BAI11619)

Description: A standalone, interactive AI triage and hospital routing system.
Implements custom Logistic Regression for risk assessment and A* Search for routing.
"""

import csv
import os
import math
import random
import heapq
import numpy as np

# -------------------------------------------------------------------------
# 1. DATA MANAGEMENT
# -------------------------------------------------------------------------

class PatientDatabase:
    """Handles loading and saving patient records to a local CSV for real-world usability."""
    
    def __init__(self, filepath="patient_records.csv"):
        self.filepath = filepath
        self.headers = ['age', 'bp', 'cholesterol', 'glucose', 'bmi', 'heart_rate', 'high_risk']
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        # Bootstrap with some synthetic data if the file doesn't exist so the model can train
        if not os.path.exists(self.filepath):
            print("[System] Initializing new database with baseline medical data...")
            with open(self.filepath, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)
                # Generate 100 baseline records to allow initial training
                for _ in range(100):
                    age = random.randint(20, 80)
                    bp = random.randint(90, 180)
                    chol = random.randint(150, 300)
                    gluc = random.randint(70, 200)
                    bmi = random.randint(18, 40)
                    hr = random.randint(60, 100)
                    
                    # Simple heuristic rule for initial synthetic labels
                    risk = 1 if (age > 50 and bp > 140) or (chol > 240) else 0
                    writer.writerow([age, bp, chol, gluc, bmi, hr, risk])

    def load_data(self):
        """Returns features (X) and labels (y) as numpy arrays."""
        X, y = [], []
        with open(self.filepath, mode='r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                features = [
                    float(row['age']), float(row['bp']), float(row['cholesterol']),
                    float(row['glucose']), float(row['bmi']), float(row['heart_rate'])
                ]
                X.append(features)
                y.append(int(row['high_risk']))
        return np.array(X), np.array(y)

    def add_patient(self, features, is_high_risk):
        with open(self.filepath, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(features + [is_high_risk])


# -------------------------------------------------------------------------
# 2. MACHINE LEARNING ENGINE (From Scratch)
# -------------------------------------------------------------------------

class RiskPredictor:
    """Logistic Regression model optimized with gradient descent."""
    
    def __init__(self, learning_rate=0.01, epochs=500):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0
        self.mean = None
        self.std = None

    def _sigmoid(self, z):
        # Clip to prevent overflow warnings
        return 1.0 / (1.0 + np.exp(-np.clip(z, -250, 250)))

    def _normalize(self, X, is_training=False):
        if is_training:
            self.mean = np.mean(X, axis=0)
            self.std = np.std(X, axis=0) + 1e-8 # add epsilon to prevent div by zero
        return (X - self.mean) / self.std

    def train(self, X, y):
        print(f"[AI Engine] Training model on {len(X)} historical records...")
        X_norm = self._normalize(X, is_training=True)
        num_samples, num_features = X_norm.shape
        
        self.weights = np.zeros(num_features)
        self.bias = 0.0

        # Batch Gradient Descent
        for _ in range(self.epochs):
            linear_model = np.dot(X_norm, self.weights) + self.bias
            predictions = self._sigmoid(linear_model)
            
            # Compute gradients
            dw = (1 / num_samples) * np.dot(X_norm.T, (predictions - y))
            db = (1 / num_samples) * np.sum(predictions - y)
            
            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        print("[AI Engine] Training complete.")

    def predict(self, features):
        if self.weights is None:
            raise ValueError("Model is not trained yet.")
        
        # Ensure it's a 2D array
        x_array = np.array([features])
        x_norm = self._normalize(x_array, is_training=False)
        linear_model = np.dot(x_norm, self.weights) + self.bias
        probability = self._sigmoid(linear_model)[0]
        
        return 1 if probability >= 0.5 else 0, probability


# -------------------------------------------------------------------------
# 3. ROUTING & LOGIC ENGINE
# -------------------------------------------------------------------------

class HospitalNavigator:
    """Uses A* Search to find the optimal path through the hospital."""
    
    GRAPH = {
        'Reception': {'Triage': 2},
        'Triage': {'ER': 3, 'Ward': 5, 'ICU': 8},
        'ER': {'Surgery': 6, 'ICU': 5},
        'Ward': {'Discharge': 2},
        'Surgery': {'Recovery': 2},
        'Recovery': {'Ward': 3},
        'ICU': {'Recovery': 4, 'Surgery': 3}
    }

    # Heuristic: Straight-line distance estimate to Discharge
    HEURISTIC = {
        'Reception': 10, 'Triage': 8, 'ER': 7, 'ICU': 6,
        'Surgery': 5, 'Recovery': 4, 'Ward': 2, 'Discharge': 0
    }

    @classmethod
    def get_route(cls, start, goal='Discharge'):
        # Priority Queue stores: (f_score, current_cost, current_node, path_taken)
        pq = [(cls.HEURISTIC[start], 0, start, [start])]
        best_cost = {start: 0}

        while pq:
            _, g_score, current, path = heapq.heappop(pq)

            if current == goal:
                return path, g_score

            for neighbor, distance in cls.GRAPH.get(current, {}).items():
                tentative_g_score = g_score + distance
                
                if tentative_g_score < best_cost.get(neighbor, float('inf')):
                    best_cost[neighbor] = tentative_g_score
                    f_score = tentative_g_score + cls.HEURISTIC.get(neighbor, 0)
                    heapq.heappush(pq, (f_score, tentative_g_score, neighbor, path + [neighbor]))
                    
        return None, 0


# -------------------------------------------------------------------------
# 4. APPLICATION INTERFACE
# -------------------------------------------------------------------------

class TriageApp:
    def __init__(self):
        self.db = PatientDatabase()
        self.ai = RiskPredictor(learning_rate=0.05, epochs=1000)
        self._initialize_system()

    def _initialize_system(self):
        X, y = self.db.load_data()
        self.ai.train(X, y)

    def run(self):
        while True:
            print("\n" + "="*45)
            print("  IMRATS - Intelligent Triage Desk")
            print("="*45)
            print("1. Assess New Patient")
            print("2. View Database Stats")
            print("3. Retrain AI Model")
            print("4. Exit")
            
            choice = input("\nSelect an option (1-4): ").strip()
            
            if choice == '1':
                self._handle_new_patient()
            elif choice == '2':
                self._show_stats()
            elif choice == '3':
                self._initialize_system()
            elif choice == '4':
                print("\nShutting down system. Goodbye!")
                break
            else:
                print("Invalid choice. Please enter a number between 1 and 4.")

    def _handle_new_patient(self):
        print("\n--- Enter Patient Vitals ---")
        try:
            # Taking real-time inputs
            age = float(input("Age: "))
            bp = float(input("Blood Pressure (Systolic): "))
            chol = float(input("Cholesterol: "))
            gluc = float(input("Glucose: "))
            bmi = float(input("BMI: "))
            hr = float(input("Heart Rate: "))
            
            features = [age, bp, chol, gluc, bmi, hr]
            
            # 1. Predict Risk
            risk_label, prob = self.ai.predict(features)
            risk_text = "HIGH RISK" if risk_label == 1 else "LOW RISK"
            
            print("\n--- Assessment Results ---")
            print(f"Prediction: {risk_text} (Probability: {prob*100:.1f}%)")
            
            # 2. Determine Route based on risk
            target_department = 'ICU' if risk_label == 1 else 'Ward'
            print(f"Triage Decision: Route to {target_department}")
            
            # 3. Calculate Path
            path, cost = HospitalNavigator.get_route('Reception', target_department)
            print(f"Optimal Navigation Path: {' -> '.join(path)} (Est. Time: {cost} mins)")
            
            # 4. Save to DB for future learning
            save = input("\nSave patient to database? (y/n): ").strip().lower()
            if save == 'y':
                # In real life, doctors might override the AI label. We'll use the predicted label for simplicity.
                self.db.add_patient(features, risk_label)
                print("Patient saved.")

        except ValueError:
            print("\n[Error] Invalid input. Please enter numerical values only.")

    def _show_stats(self):
        X, y = self.db.load_data()
        high_risk_count = sum(y)
        print(f"\n--- Database Statistics ---")
        print(f"Total Patients on File: {len(X)}")
        print(f"High Risk Cases: {high_risk_count}")
        print(f"Low Risk Cases: {len(X) - high_risk_count}")

if __name__ == "__main__":
    app = TriageApp()
    app.run()