# -------------------------------
# Credit Card Fraud Detection
# -------------------------------

# 1️⃣ Import libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# -------------------------------
# 2️⃣ Load dataset
data = pd.read_csv("data/creditcard.csv")

print("Dataset loaded successfully!")
print("First 5 rows:\n", data.head())

# -------------------------------
# 3️⃣ Define Input (X) and Output (y)
# Input features
X = data.drop("Class", axis=1)

# Output label
y = data["Class"]

print("\nFeatures (X) and label (y) defined.")

# -------------------------------
# 4️⃣ Scale 'Time' and 'Amount' columns
scaler = StandardScaler()
X[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])

print("\nTime and Amount columns scaled.")

# -------------------------------
# 5️⃣ Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

print("\nClass imbalance handled using SMOTE.")
print("New dataset shape:", X.shape)

# -------------------------------
# 6️⃣ Split data into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nData split into training and testing sets.")
print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

# -------------------------------
# 7️⃣ Train the Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# -------------------------------
# 8️⃣ Make predictions on test data
y_pred = model.predict(X_test)

# -------------------------------
# 9️⃣ Evaluate model performance
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 🔟 Save the trained model
joblib.dump(model, "fraud_model.pkl")
print("\nModel saved as 'fraud_model.pkl'.")
