import pandas as pd
data = {
    "Name": ["Alice Smith", "Bob Jones", "Charlie Brown", "Diana Prince", "Ethan Hunt"],
    "Age": [28, 34, 22, 30, 42],
    "City": ["New York", "London", "Toronto", "Paris", "Sydney"],
    "Profession": ["Engineer", "Designer", "Student", "Artist", "Agent"]
}
df1 = pd.DataFrame(data)
salary_data = {
    "Profession": ["Engineer", "Designer", "Artist", "Agent", "Manager"],
    "Salary": [95000, 80000, 60000, 110000, 90000]
}
df2 = pd.DataFrame(salary_data)
merged_df = pd.merge(df1, df2, on="Profession", how="inner")
print(merged_df)

