# -*- coding: utf-8 -*-
"""
Property of Expert Thermal/XThermal
"""
import numpy as np
import pandas as pd

L_die = 0.0525
W_die = 0.045
Thickness_die = 0.0022

T_ambient = 25
L = 90e-3
W = 116e-3
H = 27e-3
Fin_Thickness = 0.8e-3
N_fins = 60
Base_Thickness = 2.5e-3
R_jc = 0.2
t_tim = 0.1e-3

def heat_sink_design(TDP, V_air, k_tim):
    k_air = 0.0262
    nu_air = 1.57e-5
    Pr_air = 0.71

    s_f = (W - (N_fins * Fin_Thickness)) / (N_fins - 1)

    Re = (V_air * s_f) / nu_air

    if Re < 2300:
        Nu = 1.86 * ((Re * Pr_air * (2 * s_f) / L) ** (1/3))
    else:
        Nu = 0.023 * (Re ** 0.8) * (Pr_air ** 0.3)

    h = (Nu * k_air) / (2 * s_f)

    h_fin = H - Base_Thickness

    A_fin = N_fins * (2 * h_fin * L) + (s_f * L)
    A_Total_base = L * W
    A_base_convection = A_Total_base - (Fin_Thickness * N_fins * L)
    A_total = A_fin + A_base_convection

    R_conv = 1 / (h * A_total)

    A_die = L_die * W_die
    R_tim = t_tim / (k_tim * A_die)

    R_total = R_jc + R_conv + R_tim
    T_j = T_ambient + (TDP * R_total)

    return {
        "Re": Re,
        "Nu": Nu,
        "h": h,
        "R_conv": R_conv,
        "R_tim": R_tim,
        "R_total": R_total,
        "T_j": T_j
    }

# Parameter ranges
TDP_values = np.linspace(30, 250, 20)
V_air_values = np.linspace(0.5, 15, 20)
k_tim_values = np.linspace(1, 12, 20)

rows = []

for TDP in TDP_values:
    for V_air in V_air_values:
        for k_tim in k_tim_values:
            out = heat_sink_design(TDP, V_air, k_tim)
            rows.append({
                "TDP_W": TDP,
                "V_air_mps": V_air,
                "k_tim_W_mK": k_tim,
                "Re": out["Re"],
                "Nu": out["Nu"],
                "h_W_m2K": out["h"],
                "R_conv_C_W": out["R_conv"],
                "R_tim_C_W": out["R_tim"],
                "R_total_C_W": out["R_total"],
                "T_j_C": out["T_j"]
            })

df = pd.DataFrame(rows)
df.to_csv("heat_sink_parameter_sweep.csv", index=False)

print(df.head())
print("Saved rows:", len(df))