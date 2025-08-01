# Courtesy OpenAI | Compiled on Shankar AI | Aleiman Shankar Rao - System Base Labs

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

print("⚡ train_model.py is RUNNING")

# Step 1: Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

print("📡 Loading dataset...")
data = pd.read_csv(url, names=columns)
print("✅ Dataset loaded")

# Step 2: Split features and labels
print("⚙️ Preparing features and labels...")
X = data.drop('Outcome', axis=1)
y = data['Outcome']
print("✅ Features and target prepared")

# Step 3: Train/test split
print("🔀 Splitting into train/test...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Data split")

# Step 4: Train the model
print("🏋️ Training model...")
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)
print("✅ Model trained")

# Step 5: Save the model
print("💾 Saving model to model/risk_model.pkl...")
with open('model/risk_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✅ Model saved")
