"""
eda.py

Exploratory analysis of the FD001 training data. Goal: figure out which of
the 21 sensors + 3 operational settings actually carry a degradation signal,
since several C-MAPSS sensors are known to be flat / non-informative in the
single-condition FD001 subset.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data_prep import load_train, COLUMNS

SENSOR_COLS = [c for c in COLUMNS if c.startswith("sensor_")]


def flag_flat_sensors(df, std_threshold=1e-3):
    """A sensor with ~zero variance across the whole dataset can't be
    carrying any degradation signal — flag it so we can drop it later."""
    flat = []
    for col in SENSOR_COLS:
        if df[col].std() < std_threshold:
            flat.append(col)
    return flat


def plot_sensor_trajectories(df, sensor_cols, n_engines=6, out_path="figures/sensor_trajectories.png"):
    """Plot a handful of engines' sensor readings over their lifetime for a
    subset of sensors, to visually confirm which ones trend with wear."""
    sample_units = df["unit"].unique()[:n_engines]
    fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(8, 2.2 * len(sensor_cols)), sharex=False)
    if len(sensor_cols) == 1:
        axes = [axes]
    for ax, sensor in zip(axes, sensor_cols):
        for unit in sample_units:
            sub = df[df["unit"] == unit]
            ax.plot(sub["cycle"], sub[sensor], alpha=0.7, linewidth=1)
        ax.set_ylabel(sensor, fontsize=9)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Cycle")
    fig.suptitle(f"Sensor trajectories, first {n_engines} engines (FD001 train)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    train = load_train("data/train_FD001.txt")

    flat = flag_flat_sensors(train)
    print("Flat / non-informative sensors (near-zero variance):")
    print(flat if flat else "  none found")

    informative = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
    plot_sensor_trajectories(train, informative)

    corr = train[SENSOR_COLS + ["RUL"]].corr()["RUL"].drop("RUL").sort_values()
    print("\nCorrelation of each sensor with RUL (most negative = degrades as RUL drops... "
          "i.e. increases as engine ages):")
    print(corr)

    fig, ax = plt.subplots(figsize=(6, 7))
    corr.plot(kind="barh", ax=ax, color="#2C5FE0")
    ax.set_xlabel("Correlation with RUL")
    ax.set_title("Sensor correlation with Remaining Useful Life (FD001 train)")
    fig.tight_layout()
    fig.savefig("figures/sensor_rul_correlation.png", dpi=140)
    print("Saved figures/sensor_rul_correlation.png")
