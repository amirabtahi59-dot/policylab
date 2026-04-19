# data_generator.py
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import SimulationConfig

# Logger setup
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s — %(message)s"))
    logger.addHandler(handler)

# Constants
REGIONS: List[str] = [
    "تهران", "اصفهان", "شیراز", "مشهد", "تبریز",
    "اهواز", "کرمان", "رشت", "یزد", "ساری",
]

BRANCH_TIERS: List[str] = ["ممتاز", "درجه ۱", "درجه ۲", "درجه ۳"]

TIER_WEIGHTS: Dict[str, float] = {
    "ممتاز": 0.10,
    "درجه ۱": 0.25,
    "درجه ۲": 0.40,
    "درجه ۳": 0.25,
}

REGION_ECON_MULT: Dict[str, float] = {
    "تهران": 1.35, "اصفهان": 1.15, "شیراز": 1.05, "مشهد": 1.10,
    "تبریز": 1.00, "اهواز": 0.95, "کرمان": 0.85, "رشت": 0.90,
    "یزد": 0.88, "ساری": 0.82,
}

TIER_BALANCE_RANGES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "ممتاز": {
        "Balance_Jari": (300e9, 800e9),
        "Balance_Short": (200e9, 500e9),
        "Balance_Long": (150e9, 400e9),
    },
    "درجه ۱": {
        "Balance_Jari": (150e9, 400e9),
        "Balance_Short": (100e9, 300e9),
        "Balance_Long": (80e9, 250e9),
    },
    "درجه ۲": {
        "Balance_Jari": (50e9, 200e9),
        "Balance_Short": (30e9, 150e9),
        "Balance_Long": (20e9, 120e9),
    },
    "درجه ۳": {
        "Balance_Jari": (10e9, 80e9),
        "Balance_Short": (5e9, 50e9),
        "Balance_Long": (3e9, 40e9),
    },
}
# Helper functions
def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _skewed_normal(
    rng: np.random.Generator,
    loc: float,
    scale: float,
    size: int,
    skew: float = 0.0,
) -> np.ndarray:
    normal = rng.normal(loc, scale, size)
    half = np.abs(rng.normal(0, scale, size))
    return normal + skew * half


def _seasonal_weights(duration_months: int, rng: np.random.Generator) -> List[float]:
    base = np.array([1.15, 1.05, 0.95, 0.90, 0.85, 0.92, 
                     1.00, 1.05, 1.10, 1.08, 1.12, 1.25])
    tiled = np.tile(base, math.ceil(duration_months / 12))[:duration_months]
    noise = rng.uniform(-0.05, 0.05, duration_months)
    vals = tiled + noise
    return [float(max(0.5, v)) for v in vals]


# Dataclasses
@dataclass
class BranchDataSpec:
    n_branches: int = 120
    seed: Optional[int] = 42
    csv_path: Optional[str] = None
    include_noise: bool = True


@dataclass
class MacroScenarioSpec:
    n_periods: int = 12
    seed: Optional[int] = 42
    base_ftp_rate: float = 0.20
    base_inflation: float = 0.30
    gdp_volatility: float = 1.5
    gdp_range: Tuple[float, float] = (-5.0, 10.0)
    # ── fields used by test fixtures ──
    name: str = "default_scenario"
    months: int = 12
    total_target: float = 100_000_000_000
    max_total_budget: float = 30_000_000_000
    mizan_rate: float = 21.0
    ftp_rate: float = 25.0
    market_capacity_limit: float = 500_000_000_000
    cannibal_sensitivity: float = 1.0


# data_generator.py — تعریف جدید MicroConfigSpec

@dataclass
class MicroConfigSpec:
    total_target: float
    initial_balance: float
    reward_unit_value: float
    mizan_rate: float
    ftp_rate: float
    reward_threshold: float
    churn_limit: float
    non_cash_coef: float
    regional_justice: float
    market_capacity_limit: float
    cannibal_sensitivity: float
    scenario_mode: str
    months: int
    monthly_weights: List[float]
    exogenous_inflow_rate: float = 0.0001   # <-- فیلد جدید
    seed: Optional[int] = None


def generate_branch_dataframe(spec: Optional[BranchDataSpec] = None) -> pd.DataFrame:
    if spec is None:
        spec = BranchDataSpec()

    rng = np.random.default_rng(spec.seed)
    n = spec.n_branches

    # Assign tiers
    # Build an exact-length tier vector. The previous round-based approach could
    # produce fewer than n items for small n (for example n=10 -> 1+2+4+2=9),
    # which later caused IndexError at tiers[i].
    raw_counts = {tier: int(math.floor(n * w)) for tier, w in TIER_WEIGHTS.items()}
    assigned = sum(raw_counts.values())
    remainder = n - assigned
    fractional_order = sorted(
        TIER_WEIGHTS.keys(),
        key=lambda t: (n * TIER_WEIGHTS[t]) - math.floor(n * TIER_WEIGHTS[t]),
        reverse=True,
    )
    for tier in fractional_order[:remainder]:
        raw_counts[tier] += 1

    tiers: List[str] = []
    for tier in BRANCH_TIERS:
        tiers.extend([tier] * raw_counts[tier])
    rng.shuffle(tiers)

    # Assign regions
    region_probs = np.array([REGION_ECON_MULT[r] for r in REGIONS])
    region_probs /= region_probs.sum()
    regions = rng.choice(REGIONS, size=n, p=region_probs)

    # Generate balances
    balance_jari = np.zeros(n)
    balance_short = np.zeros(n)
    balance_long = np.zeros(n)

    for i in range(n):
        tier = tiers[i]
        region = regions[i]
        eco = REGION_ECON_MULT[region]
        r = TIER_BALANCE_RANGES[tier]

        balance_jari[i] = rng.uniform(*r["Balance_Jari"]) * eco
        balance_short[i] = rng.uniform(*r["Balance_Short"]) * eco
        balance_long[i] = rng.uniform(*r["Balance_Long"]) * eco

    total = balance_jari + balance_short + balance_long
    casa_share = balance_jari / np.maximum(total, 1)

    # COF calculation
    cof = 28 - 18 * casa_share
    if spec.include_noise:
        cof += rng.normal(0, 1.2, n)
    cof = np.clip(cof, 8, 30)

    # Churn rates
    churn_ranges = {
        "ممتاز": (2, 8), "درجه ۱": (4, 12),
        "درجه ۲": (6, 16), "درجه ۳": (8, 22),
    }
    churn = np.array([rng.uniform(*churn_ranges[tiers[i]]) for i in range(n)])

    # Other metrics
    plan_actual = total * rng.uniform(0.6, 1.4, n)
    regional_pot = np.array([
        rng.uniform(200e9, 800e9) * REGION_ECON_MULT[regions[i]] for i in range(n)
    ])

    employee_ranges = {
        "ممتاز": (35, 80), "درجه ۱": (20, 45),
        "درجه ۲": (10, 25), "درجه ۳": (5, 15),
    }
    employees = np.array([rng.integers(*employee_ranges[tiers[i]]) for i in range(n)])

    digital = np.clip(_skewed_normal(rng, 45, 18, n, 0.3), 5, 95)
    csat = np.clip(_skewed_normal(rng, 62, 14, n, -0.15), 10, 100)

    npa_base = {"ممتاز": 1.5, "درجه ۱": 3, "درجه ۲": 5, "درجه ۳": 7.5}
    npa = np.array([_clamp(rng.normal(npa_base[tiers[i]], 1.5), 0.1, 25) for i in range(n)])

    ticket = np.clip(rng.lognormal(np.log(5e8), 0.8, n), 5e7, 5e10)
    concentration = np.clip(rng.beta(2, 5, n), 0.02, 0.98)

    df = pd.DataFrame({
                "Branch_ID": range(1, n + 1),
        "Branch_Name": [f"شعبه {i}" for i in range(1, n + 1)],
        "Region": regions,
        "Tier": tiers,
        "Balance_Jari": balance_jari,
        "Balance_Short": balance_short,
        "Balance_Long": balance_long,
        "Total_Balance": total,
        "CASA_Share": casa_share,
        "COF_Rate": cof,
        "Churn_Rate": churn,
        "Plan_Actual_Similar": plan_actual,
        "Regional_Avg_Pot": regional_pot,
        "Employees": employees,
        "CSAT": csat,
        "Digital_Index": digital,
        "NPA_Ratio": npa,
        "Ticket_Size": ticket,
        "Concentration_Risk": concentration,
    })

    logger.info(f"Generated {len(df)} branches with seed {spec.seed}")

    if spec.csv_path:
        try:
            df.to_csv(spec.csv_path, index=False)
            logger.info(f"Branch data saved to {spec.csv_path}")
        except Exception as e:
            logger.error(f"Failed to save: {e}")

    return df
def generate_macro_scenarios(
    spec: Optional[MacroScenarioSpec] = None,
    branch_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:

    if spec is None:
        spec = MacroScenarioSpec()

    # ادامهٔ کد فعلی بدون تغییر


    rng = np.random.default_rng(spec.seed)
    n_periods = spec.n_periods
    n_scenarios = 3

    df = pd.DataFrame(index=range(n_periods))
    df.index.name = "Period"

    for i in range(n_scenarios):
        name = f"Scenario_{i+1}"
        
        gdp = _skewed_normal(rng, sum(spec.gdp_range)/2, spec.gdp_volatility, n_periods, 0.5)
        gdp = np.clip(gdp, spec.gdp_range[0], spec.gdp_range[1])

        inf_base = rng.uniform(0.25, 0.35)
        inflation = np.clip(inf_base + rng.normal(0, 0.02, n_periods), 0.05, 0.50)

        ftp = spec.base_ftp_rate + (inflation - spec.base_inflation/100) * 0.8 + rng.normal(0, 0.01, n_periods)
        ftp = np.clip(ftp, 0.05, 0.35)

        unemp = rng.uniform(5, 15, n_periods)

        df[f"GDP_Growth_{name}"] = gdp
        df[f"Inflation_{name}"] = inflation
        df[f"FTP_Rate_{name}"] = ftp
        df[f"Unemployment_{name}"] = unemp

    logger.info(f"Generated {n_scenarios} scenarios for {n_periods} periods")
    return df
def generate_simulation_config(
    micro_spec=None,
    branch_df=None,
    macro_df=None,
    regions=None,
    tiers=None,
):
    if micro_spec is None:
        micro_spec = MicroConfigSpec(
            total_target=1e12,
            initial_balance=5e11,
            reward_unit_value=1e6,
            mizan_rate=0.18,
            ftp_rate=0.20,
            reward_threshold=0.7,
            churn_limit=0.05,
            non_cash_coef=0.3,
            regional_justice=0.5,
            market_capacity_limit=1e13,
            cannibal_sensitivity=0.1,
            scenario_mode="balanced",
            months=12,
            monthly_weights=[1.0] * 12,
            seed=42,
        )

    casa_ratio = 0.5
    base_churn_rate = 0.03
    if branch_df is not None and not branch_df.empty:
        casa_ratio = branch_df['CASA_Share'].mean()
        base_churn_rate = branch_df['Churn_Rate'].mean()

    config = SimulationConfig(
        duration_months=micro_spec.months,
        initial_balance=micro_spec.initial_balance,
        casa_ratio=casa_ratio,
        initial_motivation=0.5,
        retail_share_pct=0.8,
        ftp_rate=micro_spec.ftp_rate,
        mizan_rate=micro_spec.mizan_rate,
        competitor_rate=0.23,
        market_capacity_limit=micro_spec.market_capacity_limit,
        base_churn_rate=base_churn_rate,
        total_target=micro_spec.total_target,
        regional_difficulty=0.5,
        attraction_block_size=1e9,
        reward_unit_value=micro_spec.reward_unit_value,
        max_total_budget=micro_spec.total_target * 1.5,
        reward_alpha=1.0,
        reward_midpoint=0.7,
        enable_liquidity_override=False,
        cannibal_sensitivity=micro_spec.cannibal_sensitivity,
        concentration_penalty_thresh=0.2,
        escrow_rate=micro_spec.churn_limit,
        retention_period_weeks=4,
        motivation_decay_rate=0.02,
        burnout_recovery_rate=0.01,
        use_profit_gate=True,
        use_growth_gate=True,
        use_target_gate=False,
        monthly_weights=micro_spec.monthly_weights,
    )
    logger.info("SimulationConfig generated")
    return config




class DataGenerator:
    """Data generator with seed-based reproducibility."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed

    def generate_branches(self, n_branches: int = 10) -> pd.DataFrame:
        """Generate branch DataFrame compatible with test expectations."""
        spec = BranchDataSpec(n_branches=n_branches, seed=self.seed)
        return generate_branch_dataframe(spec)

    def generate_macro_scenario(
        self, n_branches: int = 10, duration_months: int = 6
    ) -> dict:
        """
        Generate a full macro scenario dict.

        Returns
        -------
        dict with keys:
            - 'branches': pd.DataFrame of branch data
            - 'duration_months': int
            - 'shared_params': dict of macro-level parameters
            - 'macro_df': pd.DataFrame of macro scenarios
        """
        branches_df = self.generate_branches(n_branches)

        rng = np.random.default_rng(self.seed)
        macro_spec = MacroScenarioSpec(
            n_periods=duration_months,
            seed=self.seed,
        )
        macro_df = generate_macro_scenarios(macro_spec)

        shared_params = {
            "ftp_rate": macro_spec.base_ftp_rate,
            "inflation": macro_spec.base_inflation,
            "duration_months": duration_months,
            "reward_unit_value": 1e6,
            "reward_threshold": 0.5,
            "mizan_rate": 0.15,
            "churn_limit": 0.20,
            "non_cash_coef": 0.10,
            "regional_justice": 0.5,
            "market_capacity_limit": 2.0,
            "cannibal_sensitivity": 0.3,
            "scenario_mode": "base",
            "monthly_weights": _seasonal_weights(duration_months, rng),
        }

        return {
            "branches": branches_df,
            "duration_months": duration_months,
            "shared_params": shared_params,
            "macro_df": macro_df,
        }

    @staticmethod
    def generate():
        """Legacy compatibility method."""
        np.random.seed(42)
        n = 100
        data = pd.DataFrame({
            'Branch_ID': range(1, n + 1),
            'Branch_Name': [f'شعبه_{i}' for i in range(1, n + 1)],
            'Region': np.random.choice(REGIONS, n),
            'Balance_Jari': np.random.uniform(50e9, 500e9, n),
            'Balance_Short': np.random.uniform(30e9, 300e9, n),
            'Balance_Long': np.random.uniform(20e9, 200e9, n),
            'Growth_Jari': np.random.uniform(-5, 15, n),
            'Growth_Short': np.random.uniform(-3, 10, n),
            'Growth_Long': np.random.uniform(-2, 8, n),
            'COF_Rate': np.random.uniform(10, 25, n),
            'Churn_Rate': np.random.uniform(0, 20, n),
            'Plan_Actual_Similar': np.random.uniform(100e9, 1000e9, n),
            'Regional_Avg_Pot': np.random.uniform(200e9, 800e9, n),
        })
        filename = 'BankMellat_Correct_Data.csv'
        data.to_csv(filename, index=False)
        logger.info(f"Generated legacy CSV: {filename}")
        return data, {}, filename

