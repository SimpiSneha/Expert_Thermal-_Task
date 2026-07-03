import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("heat_sink_parameter_sweep.csv")

# Features and targets
X = df[["TDP_W", "V_air_mps", "k_tim_W_mK"]]
y_rtotal = df["R_total_C_W"]
y_tj = df["T_j_C"]

# Train-test split
X_train_rt, X_test_rt, y_train_rt, y_test_rt = train_test_split(
    X, y_rtotal, test_size=0.2, random_state=42
)

X_train_tj, X_test_tj, y_train_tj, y_test_tj = train_test_split(
    X, y_tj, test_size=0.2, random_state=42
)

# Random Forest model for R_total
rf_rt = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1
)
rf_rt.fit(X_train_rt, y_train_rt)
pred_rt = rf_rt.predict(X_test_rt)

# Random Forest model for T_j
rf_tj = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1
)
rf_tj.fit(X_train_tj, y_train_tj)
pred_tj = rf_tj.predict(X_test_tj)

# Evaluation function
def evaluate_model(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name}")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")
    print("-" * 30)

# Print results
evaluate_model(y_test_rt, pred_rt, "Random Forest - R_total")
evaluate_model(y_test_tj, pred_tj, "Random Forest - T_j")