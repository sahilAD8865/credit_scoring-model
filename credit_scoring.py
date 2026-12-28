import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv("hmeq.csv")

# Select Features and Target
X = df.drop("BAD", axis=1)
y = df["BAD"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Model Trained Successfully!")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
import pickle

# Save Model
with open("credit_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save Scaler
with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print("Model Saved Successfully!")





print("newcode running")