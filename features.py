import numpy as np

RAW = ["Type", "Air temperature [K]", "Process temperature [K]",
       "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

def build(df):
    X = df[RAW].copy()
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
    X["temp_diff"] = X[RAW[2]] - X[RAW[1]]
    X["power_w"] = X[RAW[4]] * X[RAW[3]] * 2 * np.pi / 60
    X["strain"] = X[RAW[5]] * X[RAW[4]]
    return X
