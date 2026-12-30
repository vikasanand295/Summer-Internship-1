import pandas as pd

data = {
    "Name": ["Alice Smith", "Bob Jones", "Charlie Brown", "Diana Prince", "Ethan Hunt"],
    "Age": [28, 34, 22, 30, 42],
    "City": ["New York", "London", "Toronto", "Paris", "Sydney"],
    "Profession": ["Engineer", "Designer", "Student", "Artist", "Agent"]
}
df = pd.DataFrame(data)
import pandas as pd
sr = pd.Series(['New York', 'Chicago', 'Toronto', 'Lisbon', 'Rio', 'Chicago', 'Lisbon'])
print(sr)