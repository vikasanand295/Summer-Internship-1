import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
df = pd.read_csv("internC_loan_default.csv")

target = "defaulted"  

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Univariate
df.hist(figsize=(12,8))
plt.show()

# Target distribution
sns.countplot(x=target, data=df)
plt.title("Target Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Numerical vs target
for col in df.select_dtypes("number"):
    sns.boxplot(x=target, y=col, data=df)
    plt.title(f"{col} vs Target")
    plt.show()

# Categorical vs target
for col in df.select_dtypes("object"):
    if col != target:
        sns.countplot(x=col, hue=target, data=df)
        plt.xticks(rotation=45)
        plt.show()

#preprocessing pipeline 

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scalar", StandardScaler())
])

categorical_pipeline= Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
X = df.drop(columns=["defaulted"])
y = df["defaulted"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("\n reusable preprocessing pipeline created sucessfully")

#train-test split

X_train, X_test, y_train, y_test= train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing smaples : {len(X_test)}")









