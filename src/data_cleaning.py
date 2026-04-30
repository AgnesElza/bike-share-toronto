"""
Data cleaning module for Bike Share Toronto data.
"""
import pandas as pd
from pathlib import Path
from src.config import SILVER_DIR

def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:

    df.columns = (
    df.columns
      .str.strip()                  # remove leading/trailing spaces
      .str.replace(r"\s+", "_", regex=True)   # multiple spaces → single underscore
      .str.replace(r"[^\w_]", "", regex=True) # remove punctuation
      .str.lower()                  # lowercase
    )
    return df

def drop_missing_station_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where station IDs (start or end) are missing.
    Names alone are unreliable; IDs are the source of truth.
    """
    df = df.copy()

    before = len(df)
    df = df.dropna(subset=["start_station_id", "end_station_id"])
    after = len(df)

    print(f"Dropped {before - after} rows due to missing station IDs.")

    return df

def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["start_time", "end_time"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def add_duration_minutes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "trip_duration" in df.columns:
        # Toronto docs: Trip Duration is in seconds, so convert to minutes
        df["duration_min"] = df["trip_duration"] / 60.0
    elif {"start_time", "end_time"}.issubset(df.columns):
        # fallback: compute from timestamps if needed
        df["duration_min"] = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60.0

    return df

def build_station_map(df: pd.DataFrame) -> dict[int, str]:
    """
    Build a clean station_id -> station_name map using both start and end columns.
    """
    start = (
        df[["start_station_id", "start_station_name"]]
        .dropna()
        .rename(columns={
            "start_station_id": "station_id",
            "start_station_name": "station_name"
        })
    )

    end_ = (
        df[["end_station_id", "end_station_name"]]
        .dropna()
        .rename(columns={
            "end_station_id": "station_id",
            "end_station_name": "station_name"
        })
    )

    station_map = (
        pd.concat([start, end_])
        .dropna(subset=["station_name"])
        .drop_duplicates(subset="station_id")
        .set_index("station_id")["station_name"]
        .to_dict()
    )

    return station_map

def fill_station_names_from_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    station_map = build_station_map(df)

    if "start_station_id" in df.columns:
        df["start_station_name"] = df["start_station_id"].map(station_map)

    if "end_station_id" in df.columns:
        df["end_station_name"] = df["end_station_id"].map(station_map)

    return df

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "start_time" in df.columns:
        df["date"] = df["start_time"].dt.date
        df["hour"] = df["start_time"].dt.hour
        df["day_of_week"] = df["start_time"].dt.day_name()
        df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

    return df

def save_cleaned_data(df: pd.DataFrame, output_path: str = f"{SILVER_DIR}/cleaned_bike_share.csv"):
    """
    Save the cleaned dataframe to the silver layer.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")

def clean_bikeshare(df: pd.DataFrame) -> pd.DataFrame:
    df = standardise_columns(df)
    df = drop_missing_station_ids(df)
    df = parse_datetimes(df)
    df = add_duration_minutes(df)
    df = fill_station_names_from_ids(df)
    df = add_time_features(df)
    df['start_station_name'].fillna('Unmapped Station', inplace=True)
    df['end_station_name'].fillna('Unmapped Station', inplace=True)
    if "model" in df.columns:
        df["model"] = df["model"].fillna("Unknown Model")
    return df
