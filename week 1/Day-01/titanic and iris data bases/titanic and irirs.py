import pandas as pd
# Load custom Iris dataset
iris_df = pd.read_csv("custom_iris.csv")
print("Iris Dataset")
print(iris_df)
print("Iris Insights")
# 1. Average sepal length per species
print("Avg sepal length per species:\n", iris_df.groupby("species")["sepal_length"].mean())
# 2. Average petal width per species
print("Avg petal width per species:\n", iris_df.groupby("species")["petal_width"].mean())
# 3. Species with largest average petal length
print("Species with largest avg petal length:", iris_df.groupby("species")["petal_length"].mean())
# 4. Dataset info (structure)
print("\nDataset info:",iris_df.info())
# 5. Merge trick: add a dummy lookup table for port names
ports = pd.DataFrame
({
    "Embarked": ["S", "C"],
    "PortName": ["Southampton", "Cherbourg"]})

# Load custom Titanic dataset
titanic_df = pd.read_csv("custom_titanic.csv")
print("Titanic Dataset")
print(titanic_df)
print("Titanic Insights") 

# 1. Survival rate by gender
print("Survival rate by gender:\n", titanic_df.groupby("Sex")["Survived"].mean())
# 2. Survival rate by passenger class
print("Survival rate by class:\n", titanic_df.groupby("Pclass")["Survived"].mean())
# 3. Average age of survivors vs non-survivors
print("Avg age by survival:\n", titanic_df.groupby("Survived")["Age"].mean())
# 4. Dataset info (structure)
print("\nDataset info:",titanic_df.info())
# 5. Merge trick: add a dummy lookup table for port names
ports = pd.DataFrame({
    "Embarked": ["S", "C"],
    "PortName": ["Southampton", "Cherbourg"]
})

