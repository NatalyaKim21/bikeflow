import pandas as pd
from src.config import TRIPS_FILE, DEMAND_FILE


def load_trips(path=TRIPS_FILE):
    """Load the raw bike-sharing trips file."""
    return pd.read_csv(path)


def load_demand(path=DEMAND_FILE):
    """Load the processed hourly demand table with weather."""
    return pd.read_csv(path, parse_dates=["date"])


def split_demand(df):
    """Chronological split: returns (train, val, test) without flagged rows."""
    use = df[df["exclude"] == 0]
    return (use[use["split"] == "train"],
            use[use["split"] == "val"],
            use[use["split"] == "test"])