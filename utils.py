import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Remove duplicates
    df = df.drop_duplicates()

    # Remove missing values
    df = df.dropna()

    return df