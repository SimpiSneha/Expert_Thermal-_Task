import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load your CSV file
df = pd.read_csv("/Users/sudeep/Desktop/AI_internship/heat_sink_parameter_sweep.csv")

# Features and targets
X = df[["TDP_W", "V_air_mps", "k_tim_W_mK"]]
y_rtotal = df["R_total_C_W"]
y_tj = df["T_j_C"]

# Train-test split
X_train, X_test, y_train_rt, y_test_rt = train_test_split(
    X, y_rtotal, test_size=0.2, random_state=42
)

X_train2, X_test2, y_train_tj, y_test_tj = train_test_split(
    X, y_tj, test_size=0.2, random_state=42
)

# Ridge model for Total Thermal Resistance
ridge_rt = Ridge(alpha=1.0)
ridge_rt.fit(X_train, y_train_rt)
pred_rt = ridge_rt.predict(X_test)

# Ridge model for Junction Temperature
ridge_tj = Ridge(alpha=1.0)
ridge_tj.fit(X_train2, y_train_tj)
pred_tj = ridge_tj.predict(X_test2)

# Metrics function
def evaluate_model(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name}")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")
    print("-" * 30)

# Results
evaluate_model(y_test_rt, pred_rt, "Ridge Regression - R_total")
evaluate_model(y_test_tj, pred_tj, "Ridge Regression - T_j")