from ucimlrepo import fetch_ucirepo
import pandas as pd

student = fetch_ucirepo(id=320)

X = student.data.features
y = student.data.targets

df = pd.concat([X, y], axis=1)

df.to_csv("data/raw/student_data.csv", index=False)

print(df.head())