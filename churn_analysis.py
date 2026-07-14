import pandas as pd

# Read CSV file
df = pd.read_csv('Telco-Customer-Churn.csv')

# Display basic info
print(df.info())

# Check for missing values
print(df.isnull().sum())
# Check the structure of the DataFrame
print(df.info())

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Drop rows with missing TotalCharges
df.dropna(inplace=True)

# Drop customerID
df.drop(['customerID'], axis=1, inplace=True)

# Confirm cleaning
print(df.isnull().sum())
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title("Churn Rate by Contract Type")
plt.show()
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.show()
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, kde=True, multiple="stack")
plt.title("Tenure Distribution by Churn")
plt.show()
# Convert target to 0 and 1 for correlation
df_corr = df.copy()
df_corr['Churn'] = df_corr['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

plt.figure(figsize=(12,8))
sns.heatmap(df_corr.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
from sklearn.preprocessing import LabelEncoder

# Encode 'Churn' column (Yes -> 1, No -> 0)
le = LabelEncoder()
df['Churn'] = le.fit_transform(df['Churn'])

# One-hot encode all other categorical columns
df = pd.get_dummies(df, drop_first=True)
# Features (X) and Target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Initialize and train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)
# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report (Precision, Recall, F1-score)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
