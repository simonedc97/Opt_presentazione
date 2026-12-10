
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as mtick
import cvxpy as cp
import warnings

# ============================================================
# PORTFOLIO OPTIMIZATION DASHBOARD
# Multiple Additional Minimum / Maximum Weight Constraints
# ============================================================

# %% SETTINGS

st.set_page_config(
    page_title="Portfolio Optimization",
    page_icon="📊",
    layout="wide"
)

DEFAULT_FRONTIER_POINTS = 100
SIMULATION = 50
ANNUALIZATION_FACTOR = 1
GAMMA_MIN = -3
GAMMA_MAX = 3
LAMBDA_DURATION = 0.0
SIM = 100

MIN_WEIGHT = 0.0
MAX_WEIGHT = 1.0
TARGET_SUM = 1.0

DEFAULT_SHIFT = 0.01

n_simulations = SIM
gamma_min = GAMMA_MIN
gamma_max = GAMMA_MAX

use_seed = False
seed = 42

# %% PLOT SETTINGS

plt.rcParams.update({
    "font.family": "Century Gothic",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

# %% DEFAULT INPUTS

DEFAULT_ASSETS = pd.DataFrame({
    "Asset": [
        "Govies",
        "Corporate IG",
        "Corporate HY",
        "Govies USD (Unh)",
        "Corporate IG USD (Unh)",
        "Corporate Hybrids",
        "Financials Capital Structure",
        "CLOs",
        "Equity High Dividend",
        "Long Term Equity Investments (Public + Private)"
    ],
    "Expected Return (%)": [3.69, 4.13, 5.72, 5.05, 5.98, 4.90, 6.00, 3.89, 4.50, 10.00],
    "SCR Market (%)": [0.000001, 13.5, 18.5, 25.0, 28.0, 16.0, 30.2, 11.0, 46.0, 22.0],
    "Duration": [6.62, 4.39, 3.07, 5.63, 6.40, 7.00, 4.81, 0.14, 0.01, 0.01]
})


# ============================================================
# SUPPORT FUNCTIONS
# ============================================================

def corr_to_cov(corr_matrix, stdevs):
    return corr_matrix * np.outer(stdevs, stdevs)


def portfolio_risk(weights, covariance):
    return float(np.sqrt(max(weights @ covariance @ weights, 0.0)))


def calculate_marginal_scr(weights, vol, corr, risk):
