# import pandas as pd

# # Load the dataset
# df = pd.read_csv('train.csv')

# # See first 5 rows
# print(df.head())

# # See basic info
# print(df.info())

# # See basic statistics
# print(df.describe())

# # Check missing values
# print("\nMissing Values:")
# print(df.isnull().sum())

# # Fill missing Age with average age
# df['Age'] = df['Age'].fillna(df['Age'].mean())

# # Drop Cabin column (too many missing values)
# df.drop(columns=['Cabin'], inplace=True)

# # Fill missing Embarked with most common value
# df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# # Confirm no more missing values
# print("\nMissing Values After Cleaning:")
# print(df.isnull().sum())

# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score

# # Convert Sex column to numbers (male=0, female=1)
# df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# # Convert Embarked to numbers
# df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# # Select features for prediction
# features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
# X = df[features]
# y = df['Survived']

# # Split data into training and testing
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Build the model
# model = RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(X_train, y_train)

# # Test the model
# y_pred = model.predict(X_test)
# accuracy = accuracy_score(y_test, y_pred)
# print(f"\nModel Accuracy: {accuracy * 100:.2f}%")


import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("train.csv")

# Data Cleaning (updated for pandas 3.0)
df["Age"] = df["Age"].fillna(df["Age"].mean())
df = df.drop(columns=["Cabin"])
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Convert text columns to numbers
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# Select features
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features]
y = df["Survived"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy*100:.2f}%")
print("\n✅ Titanic Survival Prediction Model Complete!")
