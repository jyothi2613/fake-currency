import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv(r"C:/Users/malav/Downloads/archive (13)/fake_currency_data.csv")

# Encode object columns
encoder = LabelEncoder()
text_columns = ['Country', 'Denomination', 'SecurityFeatures']

for col in text_columns:
    df[col] = encoder.fit_transform(df[col])

# Selecting label column
y = df["Counterfeit"]
X = df.drop("Counterfeit", axis=1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    random_state=42,
    n_jobs=-1    # uses all CPU cores (faster)
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
