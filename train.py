import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

print("Loading master dataset...")
# Hamari banyi hui master file load karein
df = pd.read_csv("master_dataset.csv")

# Missing values handle karne ke liye (agar koi hain)
df.dropna(inplace=True)

print("Encoding categorical data (Teams & Venues)...")
# Categorical string columns (teams, venue) ko One-Hot encoding se numbers me badlein
df_encoded = pd.get_dummies(df, columns=['batting_team', 'bowling_team', 'venue'])

# Separate independent variables (X) and target variable (y)
X = df_encoded.drop(columns=['final_score'])
y = df_encoded['final_score']

# Data ko Training (80%) aur Testing (20%) sets me split karein
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Machine Learning Model (XGBoost Regressor)...")
# Model setup aur training
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# Accuracy check karein
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Model Training Accuracy (R2 Score): {train_score:.2f}")
print(f"Model Testing Accuracy (R2 Score): {test_score:.2f}")

print("Saving model artifacts for frontend UI...")
# Model aur structure ko save karein taaki app.py use kar sake
joblib.dump(model, "cricket_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

# Unique teams aur venues save karein dropdowns ke liye
dropdown_data = {
    'teams': df['batting_team'].unique().tolist(),
    'venues': df['venue'].unique().tolist()
}
joblib.dump(dropdown_data, "dropdown_data.pkl")

print("Zabardast! Saare ML models aur metadata files save ho gayi hain.")