"""
data_prep.py

Loads the NASA C-MAPSS FD001 turbofan degradation dataset and computes
Remaining Useful Life (RUL) labels.

Dataset source: NASA Prognostics Center of Excellence Data Repository,
"Turbofan Engine Degradation Simulation Data Set" (Saxena & Goebel, 2008).

FD001 subset: 100 engines, single operating condition, single fault mode
(HPC degradation). Each row is one engine-cycle with 3 operational settings
and 21 sensor readings.
"""

import pandas as pd
import numpy as np

COLUMNS = (
    ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# RUL clip used across most C-MAPSS literature (e.g. Heimes 2008, Babu 2016).
# Engines are assumed to run at "full health" for a while before degradation
# starts, so RUL is capped rather than allowed to grow unbounded early in life.
RUL_CAP = 125


def load_train(path):
    """Load a training file and attach a computed RUL column.

    In the training data every engine runs to failure, so RUL at each cycle
    is simply (max_cycle_for_that_engine - current_cycle), capped at RUL_CAP.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (max_cycle - df["cycle"]).clip(upper=RUL_CAP)
    return df


def load_test(path, rul_path):
    """Load a test file. Test trajectories are truncated before failure, so
    the true remaining life at the final recorded cycle is given separately
    in the RUL file. We only need the last cycle per engine for evaluation
    (that's the standard C-MAPSS test protocol).
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])
    true_rul["unit"] = true_rul.index + 1

    last_cycle = df.groupby("unit").tail(1).reset_index(drop=True)
    last_cycle = last_cycle.merge(true_rul, on="unit")
    last_cycle["RUL"] = last_cycle["RUL"].clip(upper=RUL_CAP)
    return df, last_cycle


if __name__ == "__main__":
    train = load_train("data/train_FD001.txt")
    full_test, last_cycle_test = load_test("data/test_FD001.txt", "data/RUL_FD001.txt")

    print("Train shape:", train.shape, "| engines:", train["unit"].nunique())
    print("Test shape:", full_test.shape, "| engines:", full_test["unit"].nunique())
    print("\nTrain RUL summary:\n", train["RUL"].describe())
