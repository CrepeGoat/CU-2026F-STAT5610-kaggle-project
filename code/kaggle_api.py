import os
from collections import defaultdict
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd

CWD = Path(os.path.dirname(os.path.realpath(__file__)))
COMPETITION_NAME = "cu-boulder-stat-learning-fall-2026-final-project"


def fetch_dataset():
    train_path = CWD / "data" / "train.csv"
    test_path = CWD / "data" / "test.csv"
    dtypes = defaultdict(
        lambda: np.float64,
        ID=np.int64,
        x4=np.int8,
        x5=np.int8,
        x10=np.int8,
        Y=np.int8,
    )

    try:
        _ = pd.read_csv(train_path)
        _ = pd.read_csv(test_path)
    except FileNotFoundError:
        print("data not found.")
        print("loading kaggle API key from `.env`...")
        from dotenv import load_dotenv

        load_dotenv()
        kaggle_api_token = os.getenv("KAGGLE_API_TOKEN")
        assert kaggle_api_token is not None, (
            "no `.env` file found (make sure it's in <PROJECT_ROOT>/code/.env)"
        )

        print("API key loaded.")

        print("downloading `.csv` data files...")
        _ = kagglehub.competition_download(
            COMPETITION_NAME,
            output_dir=CWD / "data",
            force_download=True,
        )

    df_train = pd.read_csv(train_path, index_col="ID", dtype=dtypes)
    df_test = pd.read_csv(test_path, index_col="ID", dtype=dtypes)

    # convert categorical predictors to "category" dtype
    df_train["Y"] = df_train["Y"].astype("category")
    for df in (df_train, df_test):
        for col in "x4 x5 x10".split():
            df[col] = df[col].astype("category")

    print("✅ data loaded!")

    return (df_train, df_test)
