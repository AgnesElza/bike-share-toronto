import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_theme(style="whitegrid")

def plot_trips_per_day(df: pd.DataFrame):
    """
    Line plot of total trips per day.
    """
    trips_per_day = df.groupby("date").size()

    plt.figure(figsize=(12, 4))
    plt.plot(trips_per_day.index, trips_per_day.values, linewidth=1.8)

    plt.title("Daily Bike Share Trips")
    plt.xlabel("Date")
    plt.ylabel("Trips")
    plt.tight_layout()
    plt.show()

def plot_demand_by_hour(df: pd.DataFrame):
    """
    Bar plot of number of trips by hour of day.
    """
    hourly_counts = df["hour"].value_counts().sort_index()

    plt.figure(figsize=(10, 4))
    sns.barplot(x=hourly_counts.index, y=hourly_counts.values, color="steelblue")

    plt.title("Trips by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Trips")
    plt.tight_layout()
    plt.show()

def plot_demand_by_day_of_week(df: pd.DataFrame):
    """
    Bar plot of trips by weekday.
    """
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    counts = df["day_of_week"].value_counts().reindex(day_order)

    plt.figure(figsize=(10,4))
    sns.barplot(x=counts.index, y=counts.values, palette="Blues_d")

    plt.title("Trips by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Trips")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

def plot_duration_distribution(df, zoom=False):
    plt.figure(figsize=(10,4))
    sns.histplot(df["duration_min"], bins=10, color="steelblue")

    if zoom:
        plt.xlim(0, 60)

    plt.title("Trip Duration Distribution (Minutes)")
    plt.xlabel("Duration (min)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

def plot_pscore_overlap(
    df: pd.DataFrame,
    ps_col: str = "pscore",
    treat_col: str = "is_weekend"
) -> None:
    """
    Plot propensity score overlap between treated and control groups.
    """
    plt.figure(figsize=(8, 4))

    treated = df[df[treat_col] == 1][ps_col]
    control = df[df[treat_col] == 0][ps_col]

    sns.kdeplot(control, fill=True, label="Control", color="steelblue")
    sns.kdeplot(treated, fill=True, label="Treated", color="orange")

    plt.title("Propensity Score Overlap")
    plt.xlabel("Propensity Score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


