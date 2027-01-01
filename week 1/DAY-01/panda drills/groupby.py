import pandas as pd
data = {
    "Name": ["Alice Smith", "Bob Jones", "Charlie Brown", "Diana Prince", "Ethan Hunt"],
    "Age": [28, 34, 22, 30, 42],
    "City": ["New York", "London", "Toronto", "Paris", "Sydney"],
    "Profession": ["Engineer", "Designer", "Student", "Artist", "Agent"],
    "Department": ["Tech", "Design", "Tech", "Arts", "Ops"]
}
df = pd.DataFrame(data)
avg_age_by_dept = df.groupby("Department")["Age"].mean()
print(avg_age_by_dept)