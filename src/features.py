# Feature engineering functions
import pandas as pd
from pathlib import Path
from src.config import GOLD_DIR

def add_duration_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'duration_min' column from 'trip_duration' (in seconds).
    """
    df["duration_min"] = df["trip_duration"] / 60
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add hour, day_of_week, date, and is_weekend features from 'start_time'.
    """
    
    # Hour of day
    df["hour"] = df["start_time"].dt.hour
    
    # Day of week name (Monday, Tuesday, ...)
    df["day_of_week"] = df["start_time"].dt.day_name()
    
    # Date
    df["date"] = df["start_time"].dt.date
    
    # Weekend indicator
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    
    return df

def remove_duration_outliers(df, max_minutes=120):
    return df[df["duration_min"] <= max_minutes]

def save_gold_data(df: pd.DataFrame, path=f"{GOLD_DIR}/bike_features.csv"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved GOLD data to: {path}")
# Create season variable from file_month

def get_season(file_month: str) -> str:
    # file_month: e.g. "2024-01"
    m = int(file_month.split("-")[1])

    if m in [12, 1, 2]:
        return "Winter"
    elif m in [3, 4, 5]:
        return "Spring"
    elif m in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"

def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature-engineering pipeline for the bikeshare dataset.
    """
    df = add_duration_minutes(df)
    df = add_time_features(df)
    df = remove_duration_outliers(df)
    df["season"] = df["file_month"].apply(get_season)
    return df


