import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================
# Load Dataset
# ============================

df = pd.read_csv("internC_loan_default.csv")

target = "defaulted"

X = df.drop(columns=[target])
y = df[target]

# ============================
# Feature Types
# ============================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns

categorical_features = X.select_dtypes(include=["object"]).columns

# ============================
# Preprocessing
# ============================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ============================
# Train Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# Build Model Pipeline
# ============================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# ============================
# Train
# ============================

model.fit(X_train, y_train)

# ============================
# Predict
# ============================

predictions = model.predict(X_test)

# ============================
# Evaluation
# ============================

print("=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print("Accuracy :", accuracy_score(y_test, predictions))

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, predictions))

# ====================================================
# DATA LEAKAGE DEMONSTRATION
# ====================================================

print("\n" + "=" * 50)
print("DATA LEAKAGE COMPARISON")
print("=" * 50)

# ---------- WRONG WAY ----------
scaler = StandardScaler()

X_num = X[numeric_features]

X_scaled = scaler.fit_transform(X_num)

X_train_bad, X_test_bad, y_train_bad, y_test_bad = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

bad_model = LogisticRegression(max_iter=1000)

bad_model.fit(X_train_bad, y_train_bad)

bad_predictions = bad_model.predict(X_test_bad)

bad_accuracy = accuracy_score(y_test_bad, bad_predictions)

# ---------- CORRECT WAY ----------

X_train_good, X_test_good, y_train_good, y_test_good = train_test_split(
    X_num,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_good = scaler.fit_transform(X_train_good)

X_test_good = scaler.transform(X_test_good)

good_model = LogisticRegression(max_iter=1000)

good_model.fit(X_train_good, y_train_good)

good_predictions = good_model.predict(X_test_good)

good_accuracy = accuracy_score(y_test_good, good_predictions)

print(f"Accuracy with Leakage    : {bad_accuracy:.4f}")
print(f"Accuracy without Leakage : {good_accuracy:.4f}")

print("\nExplanation:")
print("- In the wrong approach, scaling is performed before splitting the data.")
print("- This allows information from the test set to influence preprocessing.")
print("- This is called data leakage and can produce overly optimistic results.")
print("- In the correct approach, the scaler is fitted only on the training data.")
print("- The test data is transformed using the same fitted scaler, preventing leakage.")