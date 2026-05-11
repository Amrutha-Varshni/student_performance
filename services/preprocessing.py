import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df):

    selected = [
        'studytime',
        'G1',
        'G2',
        'absences',
        'Medu',
        'Fedu',
        'internet',
        'activities',
        'G3'
    ]

    df = df[selected]

    # Create risk label
    df['risk_label'] = df['G3'].apply(
        lambda x: 1 if x < 10 else 0
    )

    df.drop('G3', axis=1, inplace=True)

    le = LabelEncoder()

    df['internet'] = le.fit_transform(df['internet'])
    df['activities'] = le.fit_transform(df['activities'])

    return df