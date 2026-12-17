# Data

The training file is not stored in this repository.

## Source

[2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays), file `flights.csv`. It is the US Department of Transportation on-time table for 2015. `airlines.csv` and `airports.csv` are not required for the current model.

Place the file at `data/flights.csv`. Do not commit it.

## Sample used for the published model

`src/train.py` reads the first 200,000 rows (`nrows=200_000`). In this file those rows are 1–13 January 2015. It is the front of the file, not a random sample. Rows with a missing `ARRIVAL_DELAY` are excluded from the fit. The label is `ARRIVAL_DELAY > 15`.

## Download

Accept the dataset terms on Kaggle, then either save the zip into `data/` and extract `flights.csv` there, or use the Kaggle CLI after `kaggle.json` is configured outside the repository:

```powershell
kaggle datasets download -d usdot/flight-delays -p data --unzip
```

Keep API keys out of git.
