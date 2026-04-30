# src/data_loader.py

from pathlib import Path
from typing import Union

import pandas as pd
from src.config import DATA_DIR, BRONZE_DIR  # this should be a Path or str pointing to ../data


def load_bikeshare_data(data_dir: Union[str, Path] = BRONZE_DIR) -> pd.DataFrame:
    """
    Load all 'Bike share ridership *.csv' files from data_dir,
    add a file_month column from the filename, and return one
    concatenated DataFrame.
    """
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.csv"))

    dfs = []

    for f in files:
        try:
            df = pd.read_csv(f, encoding="utf-8")
        except UnicodeDecodeError:
            print(f"Warning: Failed to load {f.name} with utf-8, falling back to cp1252")
            df = pd.read_csv(f, encoding="cp1252")   # fallback

        month = f.stem.replace("Bike share ridership ", "")
        df["file_month"] = month
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    return df
