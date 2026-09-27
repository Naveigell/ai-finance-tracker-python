import glob
import os

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH", "dataset")

def load_raw_data():
    files = glob.glob(os.path.join(DATASET_PATH + "/raw", "*.jsonl"))

    return pd.concat([pd.read_json(file, lines=True) for file in files], ignore_index=True)

if __name__ == "__main__":
    data = load_raw_data()

    print("="*50)
    print("Before delete duplicates")
    print("="*50)
    print(data['label'].value_counts())

    print("\n\r"*3)

    data.drop_duplicates(subset='text', keep='first', inplace=True)

    print("="*50)
    print("After delete duplicates")
    print("="*50)
    print(data['label'].value_counts())

    print("\n\r")

    print("Saving cleaned dataset to dataset.jsonl ...")
    data.to_json(os.path.join(DATASET_PATH, "dataset.jsonl"), orient='records', lines=True)