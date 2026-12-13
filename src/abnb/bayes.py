"""Bayesian updating with conjugate normal models (written out as a Kalman filter).

Why a Kalman filter: a "local level" model, where the underlying growth rate follows a
random walk and each quarter gives a noisy reading of it, is a sequence of conjugate
normal-normal updates:

    predict:  prior_t     = N(m_{t-1},  P_{t-1} + q)        # the level may have drifted
    update:   posterior_t = N(m_t, P_t) with
              K   = prior_var / (prior_var + r)             # weight on the new data
              m_t = prior_mean + K (y_t - prior_mean)
              P_t = (1 - K) prior_var

q (process variance) says how fast the truth can move; r (observation variance) how noisy
each reading is. Their ratio decides how much the latest quarters count relative to older
ones. No MCMC is needed, and every number can be checked by hand.

For nights we use two latent states and two measurements:
    mu_t  underlying stays growth            (random walk)
    d_t   panel drift (review rate x mix x survivorship)  (random walk)
    booking-implied stays growth  = mu_t + noise
    revenue-implied stays growth  = mu_t + noise   (larger noise: fee changes)
    panel growth                  = mu_t + d_t + noise
Reported data pins down mu_t; the panel then informs d_t, and it informs mu_t only where
reported data is missing (e.g. a quarter not reported yet).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FilterResult:
    mean: pd.DataFrame  # filtered posterior mean of each state, by quarter
    var: dict  # quarter -> posterior covariance matrix
    last_mean: np.ndarray
    last_cov: np.ndarray


def kalman(obs: pd.DataFrame, Z: np.ndarray, R: np.ndarray, Q: np.ndarray,
           m0: np.ndarray, P0: np.ndarray, state_names: list[str]) -> FilterResult:
    """Random-walk state space: x_t = x_{t-1} + w (cov Q);  y_t = Z x_t + v (cov R).

    Missing observations (NaN) are skipped: only the rows of Z and R that are observed are used.
    """
    m, P = m0.astype(float).copy(), P0.astype(float).copy()
    means, covs = [], {}
    for t, y in obs.iterrows():
        P = P + Q  # predict
        ok = ~np.isnan(y.to_numpy(dtype=float))
        if ok.any():
            Zt, Rt, yt = Z[ok], R[np.ix_(ok, ok)], y.to_numpy(dtype=float)[ok]
            S = Zt @ P @ Zt.T + Rt
            K = P @ Zt.T @ np.linalg.inv(S)
            m = m + K @ (yt - Zt @ m)
            P = (np.eye(len(m)) - K @ Zt) @ P
        means.append(m.copy())
        covs[t] = P.copy()
    return FilterResult(pd.DataFrame(means, index=obs.index, columns=state_names), covs, m, P)


def local_level(y: pd.Series, prior_mean: float, prior_sd: float, process_sd: float,
                obs_sd: float) -> FilterResult:
    """One latent level observed with noise (used for ADR ex-FX growth and take-rate change)."""
    return kalman(y.to_frame(), Z=np.array([[1.0]]), R=np.array([[obs_sd ** 2]]),
                  Q=np.array([[process_sd ** 2]]), m0=np.array([prior_mean]),
                  P0=np.array([[prior_sd ** 2]]), state_names=[y.name or "level"])


def stays_filter(f: pd.DataFrame, a, use_panel: bool = True) -> FilterResult:
    """Two-state filter for underlying stays growth (mu) and panel drift (d)."""
    obs = f[["stays_bk", "stays", "panel"]].copy()
    if not use_panel:
        obs["panel"] = np.nan
    Z = np.array([[1.0, 0.0],   # booking-implied stays  = mu
                  [1.0, 0.0],   # revenue-implied stays  = mu
                  [1.0, 1.0]])  # panel                  = mu + d
    R = np.diag([a.stays_bk_obs_sd ** 2, a.stays_obs_sd ** 2, a.panel_obs_sd ** 2])
    Q = np.diag([a.stays_process_sd ** 2, a.panel_drift_process_sd ** 2])
    drift0 = a.panel_drift_prior_mean
    if drift0 is None:
        drift0 = 0.0 if f.attrs.get("survivorship") == "A" else 0.15
    m0 = np.array([a.stays_prior_mean, drift0])
    P0 = np.diag([a.stays_prior_sd ** 2, a.panel_drift_prior_sd ** 2])
    return kalman(obs, Z, R, Q, m0, P0, ["mu", "drift"])


def forecast_average(mean: float, var: float, process_var: float, horizons,
                     phi: float = 1.0, long_run: float = 0.0) -> tuple[float, float]:
    """Mean and variance of the AVERAGE latent level over future horizons.

    AR(1) toward a long-run level:  x_{t+1} = L + phi (x_t - L) + shock, shock ~ N(0, q).
    phi = 1 is a random walk. FY2027 growth is the average of Q1-Q4'27 Y/Y growth, i.e.
    horizons h = 2..5 quarters after the last observed quarter (Q3'26). A shock in quarter k
    reaches horizon h >= k scaled by phi^(h-k), so its weight in the average is
    w_k = mean over h of phi^(h-k) [h >= k]. Uncertainty about today's level (var) is
    scaled by mean(phi^h).
    """
    hs = np.asarray(horizons)
    decay = np.mean(phi ** hs)
    m = long_run + decay * (mean - long_run)
    w = [np.mean(np.where(hs >= k, phi ** (hs - k), 0.0)) for k in range(1, hs.max() + 1)]
    v = decay ** 2 * var + process_var * float(np.sum(np.square(w)))
    return float(m), float(v)
