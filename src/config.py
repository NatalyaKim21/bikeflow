from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = ROOT / "data" / "external"
PROCESSED_DIR = ROOT / "data" / "processed"

TRIPS_FILE = ROOT / "data" / "trips_all_cities_master.csv"
WEATHER_FILE = EXTERNAL_DIR / "weather_hourly.csv"
DEMAND_FILE = PROCESSED_DIR / "hourly_demand_weather.csv"

TARGET = "trips"
TIME = ["hour_sin", "hour_cos", "is_weekend", "is_holiday"]
LAGS = ["lag_24", "lag_168", "roll_24"]
WEATHER = ["temperature_2m", "precipitation", "wind_speed_10m",
           "relative_humidity_2m", "is_rain"]
FEATURE_SETS = {
    "time": TIME,
    "time+lags": TIME + LAGS,
    "time+lags+weather": TIME + LAGS + WEATHER,
}