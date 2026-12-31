# Energy Consumption Prediction

Next-hour energy use for one office building (Building Data Genome Project),
comparing Random Forest, XGBoost, LightGBM, LSTM and GRU.

## Results
- [Metrics](results/metrics.csv)

![Predictions](results/predictions.png)
![Usage patterns](results/patterns.png)

## How to run
    pip install -r requirements.txt
    mkdir -p results
    python Energy_Consumption.py
