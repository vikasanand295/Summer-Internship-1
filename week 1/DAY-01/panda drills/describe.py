import pandas as pd

data = {
    "Name": ["Alice Smith", "Bob Jones", "Charlie Brown", "Diana Prince", "Ethan Hunt"],
    "Age": [28, 34, 22, 30, 42],
    "City": ["New York", "London", "Toronto", "Paris", "Sydney"],
    "Profession": ["Engineer", "Designer", "Student", "Artist", "Agent"]
}
df = pd.DataFrame(data)
df.to_csv("people.csv", index=False)
print(df)
df = pd.read_csv("people.csv")
print(df.describe())