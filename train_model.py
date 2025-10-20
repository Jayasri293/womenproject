import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

# Load the dataset
df = pd.read_csv("dataset/career_data.csv")

# Features and labels
X = df.drop("Career", axis=1)
y = df["Career"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Ensure model directory exists
os.makedirs("backend/model", exist_ok=True)

# Save the model
joblib.dump(model, "backend/model/career_model.pkl")
print("Model trained and saved to backend/model/career_model.pkl")
