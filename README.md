# Turbofan Engine Remaining Useful Life (RUL) Prediction

Predicting how many operating cycles a turbofan engine has left before failure, using NASA's C-MAPSS turbofan degradation simulation dataset (FD001 subset).

## Why

Predictive maintenance is a core application of applied ML in aerospace and mechanical engineering: instead of servicing equipment on a fixed schedule or waiting for failure, you predict *when* a component is likely to fail and schedule maintenance just ahead of that point. This project builds and evaluates a working RUL model rather than just describing the concept.

## Dataset

NASA Prognostics Center of Excellence Data Repository — Turbofan Engine Degradation Simulation Data Set (Saxena & Goebel, 2008). This project uses the **FD001** subset:

- 100 training engines, run to failure
- 100 test engines, each trajectory truncated before failure (the actual RUL at the truncation point is given separately)
- Single operating condition, single fault mode (HPC degradation)
- 21 sensor channels + 3 operational settings recorded per cycle

## Approach

1. **Data prep** (`src/data_prep.py`) — load raw cycle data, compute RUL labels for training data (`max_cycle − current_cycle`, capped at 125 cycles per standard C-MAPSS convention), and build the truncated test evaluation set.
2. **EDA** (`src/eda.py`) — checked all 21 sensors for signal. **6 of 21 are effectively flat** (near-zero variance) in FD001 and were dropped: `sensor_1, 5, 10, 16, 18, 19`. The remaining sensors show clear correlation with RUL (strongest: `sensor_11`, `sensor_4`, `sensor_15`, all |r| > 0.7).
3. **Baseline models** (`src/train_model.py`) — Linear Regression and Random Forest, trained on raw sensor readings per cycle.
4. **Feature-engineered model** — added rolling mean and rolling slope (degradation rate) per sensor, on the theory that *trend* over recent cycles should be more informative than a single noisy reading.
5. **Evaluation** — RMSE, plus the official NASA/PHM08 asymmetric scoring function, which penalizes *late* predictions (predicting more life than an engine actually has) far more heavily than early ones — the practically important failure mode in real maintenance planning.

## Results

| Model | RMSE (cycles) | NASA Score (lower is better) |
|---|---|---|
| Linear Regression (baseline) | 20.82 | 1254.4 |
| Random Forest (baseline) | **17.48** | **956.8** |
| Random Forest + rolling mean/slope features | 18.01 | 1027.6 |

![Predicted vs actual RUL](figures/predicted_vs_actual.png)

**Honest finding:** the feature-engineered model did *not* beat the plain Random Forest baseline on this subset. My read: with only a single operating condition and fault mode, FD001's raw sensor readings are already fairly clean, so rolling statistics mostly smooth out signal rather than adding new information — that effect shows up more clearly on the harder FD002/FD004 subsets (multiple operating conditions, noisier), which would be the natural next step.

Random Forest picked up on the same handful of sensors flagged in EDA as most predictive — `sensor_4`, `sensor_9`, and `sensor_11` account for ~90% of feature importance in the trained model (`results/top_features.csv`).

## What I'd extend next

- Run the same pipeline on FD002/FD004 (multiple operating conditions) to test whether feature engineering earns its keep on harder data
- Try a sequence model (LSTM/1D-CNN) that uses the full cycle history per engine rather than a single snapshot
- Hyperparameter tuning on the Random Forest (currently untuned defaults for depth/estimators)

## Repo structure

```
data/            raw C-MAPSS FD001 files (train, test, RUL)
src/
  data_prep.py   loading + RUL labeling
  eda.py         sensor variance check + correlation analysis
  train_model.py baseline + feature-engineered models, NASA scoring
  plot_results.py  predicted-vs-actual plot
figures/         generated plots
results/         metrics.json, predictions.csv, top_features.csv
```

## Run it

```bash
pip install -r requirements.txt
cd src
python data_prep.py      # sanity check data loading
python eda.py             # sensor analysis + plots
python train_model.py     # train + evaluate models
python plot_results.py    # generate results figure
```

## Source

Saxena, A. and Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
