"""Every modelling assumption in one place.

Each number below is a choice, not a fact. The comment next to it says why it was chosen;
the tornado chart (src/abnb/sensitivity.py) swings the important ones across the stated range.
All growth rates are LOG growth (log(1 + g)) unless the name says otherwise: logs add up
across nights x ADR x FX x take rate, which keeps the revenue identity exact.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

# --- Panel -----------------------------------------------------------------------------------
ALL_CITIES = ["london", "paris", "rome", "madrid", "lisbon", "los-angeles", "san-francisco",
              "new-york-city", "toronto", "mexico-city", "sydney", "tokyo"]
# NYC is excluded: Local Law 18 (Sep 2023) required host registration and removed most
# short-term listings, a regulatory structural break unrelated to Airbnb's global demand.
# It stays in the data as a worked example of panel bias (see the notebook).
NAIVE_CITIES = [c for c in ALL_CITIES if c != "new-york-city"]  # the "raw panel" (11 cities)
# Base panel also drops Tokyo: archived snapshots show its coverage expanding (reviews for
# PAST months appear in later snapshots, i.e. newly captured listings, not new stays), and
# its corrected growth of +100-127% Y/Y in Q4'25-Q2'26 would otherwise drive the whole
# panel. The 11-city panel is kept as a sensitivity.
PANEL_CITIES = [c for c in NAIVE_CITIES if c != "tokyo"]
REGION = {"london": "EMEA", "paris": "EMEA", "rome": "EMEA", "madrid": "EMEA", "lisbon": "EMEA",
          "los-angeles": "NA", "san-francisco": "NA", "new-york-city": "NA", "toronto": "NA",
          "mexico-city": "LatAm", "sydney": "APAC", "tokyo": "APAC"}

# Snapshots were scraped 13 Sep - 3 Oct 2026, and guests can review up to 14 days after
# check-out. Q3'26 is therefore incomplete and the last usable quarter is Q2'26.
LAST_FULL_QUARTER = "2026Q2"
SNAPSHOT_DATE = "2026-09-17"  # median scrape date of the current snapshots

# --- Survivorship (see survivorship.py) ------------------------------------------------------
# "B": no explicit correction; a constant delisting hazard is absorbed by the calibrated drift.
# "A": age-dependent survival curve measured from archived snapshots.
SURVIVORSHIP_METHOD = "A"
# Scrape date of each city's current (Sep 2026) snapshot: review ages are measured from it.
CURRENT_SNAPSHOT = {
    "london": "2026-09-17", "paris": "2026-09-16", "rome": "2026-09-17", "madrid": "2026-09-17",
    "lisbon": "2026-09-19", "los-angeles": "2026-09-14", "san-francisco": "2026-09-14",
    "new-york-city": "2026-09-14", "toronto": "2026-09-16", "mexico-city": "2026-09-23",
    "sydney": "2026-09-16", "tokyo": "2026-09-25",
}
# Hazard is piecewise constant in review age (months): [0,6), [6,12), [12,24), [24,48), 48+.
HAZARD_AGE_EDGES = (0, 6, 12, 24, 48)
SURVIVAL_FIT_CITIES = ["lisbon", "london", "los-angeles"]
# Sensitivity range: the flattest and steepest single-city curves.
SURVIVAL_RANGE_CITIES = {"low": ["lisbon"], "high": ["london"]}
# Archived (city, snapshot) pairs excluded from the survival fit, with the reason.
ARCHIVE_EXCLUDE = {
    ("london", "2026-03-21"): "partial scrape: old-year counts 4-47% below neighbouring snapshots",
    ("mexico-city", "*"): "coverage changes: old reviews re-appear in later snapshots",
    ("tokyo", "*"): "coverage changes: old-year counts swing +/-20% between snapshots",
}


@dataclass
class Assumptions:
    """Forecast assumptions. Defaults are the base case; the tornado swings them."""

    # --- Consensus (PLACEHOLDER: set your own from a data provider) --------------------------
    fy27_revenue_consensus_mm: float = 16_000.0

    # --- FY2026 base year: Q1-Q3 reported + Q4'26 ----------------------------------------
    # Q4'26 revenue guidance $3.22-3.28bn (Q3'26 letter). Normal around the midpoint; sd
    # covers the guidance range (+/-1 sd = +/-$30mm) plus a little execution risk.
    q4_26_revenue_mean_mm: float = 3_250.0
    q4_26_revenue_sd_mm: float = 35.0
    # GBV guided to "mid-teens" Y/Y growth: 15% +/- 1.5pp.
    q4_26_gbv_growth: float = 0.15
    q4_26_gbv_growth_sd: float = 0.015
    # Nights are not guided. Q3'26 was +16% with ~3pp from Reserve Now Pay Later; assume
    # Q4 nights growth ~ +11% (+/-2pp), consistent with mid-teens GBV and ~4% ADR growth.
    q4_26_nights_growth: float = 0.11
    q4_26_nights_growth_sd: float = 0.02

    # --- Latent growth filter (bayes.py), all in log pp per quarter ---------------------------
    # Process sd: how much the underlying Y/Y growth rate can move in one quarter.
    # Nights growth moved from ~8% to ~16% over 2024-26, i.e. ~1-2pp per quarter.
    stays_process_sd: float = 0.015
    # Measurement sd of the booking-implied stays growth (lead-time shifts, e.g. RNPL).
    stays_bk_obs_sd: float = 0.015
    # Measurement sd of the revenue-implied stays growth: ex-FX growth is printed rounded to
    # 1pp (+/-0.5pp), plus ADR timing and fee changes (take rate fell 3-4% Y/Y in H2'25).
    stays_obs_sd: float = 0.025
    # Panel: y = stays growth + drift + noise. Drift = review-rate drift + panel mix +
    # (under method B) survivorship. It follows a random walk.
    panel_drift_process_sd: float = 0.015
    panel_obs_sd: float = 0.03
    # Prior on the drift: centred on 0 after the Option A correction (the correction is meant
    # to remove the gap); under Option B the raw gap is 15-30pp, so centre it at 0.15.
    # Broad either way (sd 10pp): reported data pins down stays growth, and the drift is
    # learned from the gap within a few quarters.
    panel_drift_prior_mean: float | None = None  # None = by method: A -> 0.0, B -> 0.15
    panel_drift_prior_sd: float = 0.10
    stays_prior_mean: float = 0.10
    stays_prior_sd: float = 0.05

    # Forecast persistence of stays growth beyond the last quarter: AR(1) toward a long-run
    # rate, mu_{t+1} = L + phi (mu_t - L) + shock. phi = 1 is a pure random walk (today's
    # growth persists); phi = 0.85/quarter halves the gap to L in ~4 quarters. L = 9% is the
    # 2024-25 average nights growth, before the 2026 acceleration (part of which is RNPL timing).
    stays_phi: float = 0.85
    stays_long_run: float = 0.09

    # ADR ex-FX growth and take-rate change: local level models with these sds.
    adr_process_sd: float = 0.01
    adr_obs_sd: float = 0.015
    take_process_sd: float = 0.005
    take_obs_sd: float = 0.01

    # --- FY2027 drivers not learned from the data ------------------------------------------
    # FX: random walk, so the expected FX effect on USD growth is 0. The sd is a judgment
    # call: the FX effect on reported revenue growth ranged from -3pp to +3.5pp in 2023-26.
    fx_mean: float = 0.0
    fx_sd: float = 0.03
    # Correlation between nights growth and ADR ex-FX growth shocks. Set by assumption, not
    # estimated: 11 overlapping quarterly pairs cannot pin it down. Slightly negative: when
    # demand is soft, hosts cut prices, but mix shifts (more lower-ADR markets growing
    # faster) also push it negative. Range for sensitivity: 0 to -0.3.
    rho_nights_adr: float = -0.15
    # Booked nights vs stayed nights: RNPL pulled bookings forward in 2026; lapping it in
    # 2027 lowers booked-nights growth relative to stays. 0 = no adjustment (base case).
    nights_booked_adj: float = 0.0

    # --- Monte Carlo ---------------------------------------------------------------------
    n_draws: int = 200_000
    seed: int = 20270101
    # Quarters ahead from the last observed quarter (Q3'26) to FY2027 (Q1-Q4'27 = h 2..5).
    horizons: tuple = (2, 3, 4, 5)
    extra: dict = field(default_factory=dict)


# Ranges used by the tornado chart: (low, high) for each assumption.
TORNADO_RANGES = {
    "rho_nights_adr": (0.0, -0.3),
    "stays_phi": (0.7, 1.0),
    "stays_long_run": (0.06, 0.12),
    "fx_sd": (0.02, 0.045),
    "fx_mean": (-0.02, 0.02),
    "stays_process_sd": (0.0075, 0.025),
    "adr_process_sd": (0.005, 0.02),
    "q4_26_revenue_mean_mm": (3_220.0, 3_280.0),
    "panel_drift_process_sd": (0.0075, 0.03),
}


@dataclass
class QuarterlyAssumptions:
    """Assumptions for the quarterly (Q4'26-Q4'27) forecast. Each is a choice, not a fact."""

    # --- Q4'26 consensus: REQUIRED, user-verified input -------------------------------------
    # No dated free post-guidance consensus was found (see data/guidance.csv). Leave as None
    # until verified; P(> consensus) is then not reported.
    q4_26_consensus_mm: float | None = None
    q4_26_consensus_candidates: tuple = (3_160.0, 3_226.0)  # pre-guidance; early-Dec page

    # --- Nights booked: Y/Y growth reverts to a target as an AR(1) -----------------------
    # g_{t+1} = target + phi (g_t - target). target 9% = 2024-25 average nights growth;
    # phi 0.85/quarter halves the gap in ~4 quarters.
    nights_target: float = 0.09
    nights_phi: float = 0.85
    # Q3'26 nights +16% included ~3pp from Reserve Now Pay Later (press coverage of the Q3
    # letter). Treated as a one-off pull-forward: removed before the AR(1) starts and NOT
    # carried forward. Alternative (it persists) is in the sensitivity.
    rnpl_boost_q3_26: float = 0.03
    rnpl_persists: bool = False

    # --- FX effect on Y/Y growth --------------------------------------------------------
    # Q4'26: the company guided ~+2pp FX tailwind at Nov 5 rates (after hedges). It is adjusted
    # by the within-quarter sensitivity (b0 of the distributed-lag pass-through) times the
    # basket move since Nov 5. 2027: distributed-lag model at today's spot rate.
    q4_26_fx_guided: float = 0.02
    fx_2027_extra_sd: float = 0.01  # unobserved hedge gains/losses, per quarter

    # --- Check-in lag (revenue recognised at check-in) --------------------------------
    # Revenue Y/Y growth = c + w * GBV growth(t-1) + (1 - w) * GBV growth(t). w is fitted
    # (base); None = use the fit. Scenarios 0 / 0.5 and the two-lag fit are shown.
    checkin_w: float | None = None
