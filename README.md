# BikeFlow: Hourly Demand Forecasting for Shared Bikes

Student ID: 00017636
Module: 6COSC017C-n Machine Learning and Data Analytics

Forecasting the number of bike-sharing trips per city and hour for eight European cities, so that an operator can decide how many bikes to deploy and when to
rebalance stations.

**Live app:** https://bikeflow.streamlit.app/

## Data

| Source | Description | Licence |
|---|---|---|
| [Zenodo, DOI 10.5281/zenodo.22042609](https://zenodo.org/records/22042609) | 393,182 bike-sharing trips in eight European cities, August 2024 – May 2025, reconstructed from the public Nextbike API | CC BY 4.0 |
| [Open-Meteo Historical Weather API](https://open-meteo.com) | Hourly temperature, precipitation, wind speed and relative humidity per city (ERA5 reanalysis) | CC BY 4.0 |

The raw trip file (`data/trips_all_cities_master.csv`, about 75 MB) is not stored in
this repository. Download it from the Zenodo link above and place it in `data/`
before running the notebooks. The processed tables and the downloaded weather data
are committed, so the Streamlit app runs without it.

## Results

Test set, models refitted on training and validation data (MAE in trips per hour,
mean demand 20.9):

| Model | Features | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (same hour last week) | — | 7.08 | 11.90 | 0.77 |
| Ridge regression | time + lags | 6.02 | 9.27 | 0.86 |
| **Random forest (final)** | time + lags + weather | **5.87** | 9.77 | 0.84 |
| XGBoost | time + lags + weather | 6.00 | 9.96 | 0.84 |

The random forest was selected on the lowest validation MAE. All three models
improve on the baseline by 15–17% in MAE; the differences between them are small.

## Repository structure

```
app/            Streamlit application (Home.py plus pages/)
data/
  external/     weather downloaded from Open-Meteo
  processed/    aggregated hourly demand tables
notebooks/      analysis, in the order they should be run
src/            shared configuration, data loading, models and metrics
.streamlit/     app theme
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

To reproduce the exact environment used for the reported results, install the
pinned versions instead:

```bash
pip install -r requirements-lock.txt
```

## Running the notebooks

Run them in order; each one writes the file the next one reads.

1. `notebooks/01_eda.ipynb` — exploratory data analysis of the raw trips
2. `notebooks/02_preparation.ipynb` — aggregation to city-hour, missing hours,
   feature engineering, chronological split; writes `data/processed/hourly_demand.csv`
3. `notebooks/03_weather.ipynb` — downloads weather and joins it; writes
   `data/processed/hourly_demand_weather.csv`
4. `notebooks/04_modelling.ipynb` — baseline, three models, hyperparameter tuning,
   final test evaluation and error analysis

Notebook 03 calls the Open-Meteo API. The downloaded file is committed, so the
notebook can also be skipped if the API is unavailable.

## Running the app

```bash
streamlit run app/Home.py
```

The app reads `data/processed/hourly_demand_weather.csv` and trains the final
models on start-up, which takes a few seconds. Pages:

- **Data explorer** — demand by hour, weekday and city, with summary statistics
- **Preprocessing** — the processing history, split sizes and correlations
- **Model training** — train a model with your own feature set and hyperparameters
- **Forecast and evaluation** — test results, error analysis and an interactive
  prediction form

## Running with Docker

```bash
docker build -t bikeflow .
docker run -p 8501:8501 bikeflow
```

Then open http://localhost:8501.

## Licence

Code released under the MIT Licence (see `LICENSE`). Both data sources are used
under CC BY 4.0 and are attributed above.
