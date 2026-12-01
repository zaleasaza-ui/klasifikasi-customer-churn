
import json
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"

FEATURES = [
    "tenure",
    "Contract",
    "InternetService",
    "MonthlyCharges",
    "TechSupport"
]

TARGET = "Churn"

# 1. Membaca dataset
df = pd.read_csv(DATA_PATH)
print("Jumlah data:", df.shape)

# 2. Mengambil 5 variabel dan target
df = df[FEATURES + [TARGET]].copy()

# Membersihkan data
df["Churn"] = df["Churn"].astype(str).str.strip()

for col in ["Contract", "InternetService", "TechSupport"]:
    df[col] = df[col].astype(str).str.strip()

df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df = df.dropna()

# Mengubah target menjadi angka
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
df = df.dropna(subset=["Churn"])
df["Churn"] = df["Churn"].astype(int)

X = df[FEATURES]
y = df[TARGET]

print("Jumlah data setelah dibersihkan:", len(df))
print("\nDistribusi target:")
print(y.value_counts())

# 3. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Mengolah variabel kategorikal dan numerik
categorical_features = [
    "Contract",
    "InternetService",
    "TechSupport"
]

numeric_features = [
    "tenure",
    "MonthlyCharges"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        ("numeric", "passthrough", numeric_features)
    ]
)

# 5. Membuat model Random Forest
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )
        )
    ]
)

# 6. Melatih model
model.fit(X_train, y_train)

# 7. Evaluasi model
y_pred = model.predict(X_test)

print("\n=== HASIL EVALUASI MODEL ===")
print("Akurasi:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Tidak Churn", "Churn"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Menyimpan model
joblib.dump(model, BASE_DIR / "model.joblib")

api_dir = BASE_DIR / "api"
api_dir.mkdir(exist_ok=True)
joblib.dump(model, api_dir / "model.joblib")

# 9. Menyimpan daftar variabel
with open(BASE_DIR / "selected_features.json", "w") as file:
    json.dump(FEATURES, file, indent=4)

print("\nModel berhasil disimpan!")
print("Lokasi: model.joblib dan api/model.joblib")
