# ==============================================================================
# FILE: macro_engine.py
# Bank Mellat Policy Lab — Agent-Based Network Macro Simulation Engine
# STAGE 4: Full rewrite — systemic KPIs (BHI, Sustainability, ROI curve)
# ==============================================================================
"""
MacroEngine v2 — Agent-Based Network Simulation

معماری سه‌فازی:
  Phase 1: اجرای موازی MicroEngine برای هر شعبه (عامل)
  Phase 2: اعمال اثرات شبکه‌ای هفته‌به‌هفته:
           • کانیبالیزیشن بین‌شعبه‌ای (Cross-Branch Cannibalization)
           • سرایت تنش نقدینگی (LSI Contagion)
  Phase 3: تجمیع + محاسبه KPIهای سیستمی (BHI, Sustainability, ROI)

خروجی: دیکشنری سازگار با AnalyticsEngine.analyze_macro() و
        Visualizer.plot_macro_dashboard()
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from copy import deepcopy

from config import SimulationConfig, CONSTS
from micro_engine import MicroEngine


# ─────────────────────────────────────────────────────────────────────────────
# 1. BRANCH PROFILE — پروفایل ناهمگنی هر عامل (شعبه)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class BranchProfile:
    branch_id: str
    branch_name: str
    region: str
    tier: int
    initial_balance: float
    casa_ratio: float
    total_target: float
    regional_difficulty: float
    initial_motivation: float
    attraction_block_size: float
    reward_unit_value: float
    base_churn_rate: float
    weeks: int = 48  # default 12 months * 4


# ─────────────────────────────────────────────────────────────────────────────
# 2. NETWORK CONSTANTS — ثابت‌های حاکم بر تعاملات بین‌شعبه‌ای
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class NetworkConstants:
    """
    ثابت‌های سیستمی قابل تنظیم از داشبورد Streamlit.
    """
    # --- Cross-Branch Cannibalization ---
    CROSS_BRANCH_CANNIBAL_RATE: float = 0.02
    PROXIMITY_DECAY: float = 0.5
    MAX_CANNIBAL_DRAIN: float = 0.30    # حداکثر ۳۰٪ ورودی قابل تصاحب

    # --- Systemic Liquidity ---
    SYSTEMIC_LSI_WEIGHT: float = 0.30
    LSI_CONTAGION_FACTOR: float = 0.15

    # --- BHI Weights (مجموع = 1.0) ---
    BHI_W_EVA: float = 0.30
    BHI_W_GROWTH: float = 0.20
    BHI_W_MOTIVATION: float = 0.20
    BHI_W_LSI: float = 0.15            # معکوس
    BHI_W_BURNOUT: float = 0.15        # معکوس

    # --- Sustainability Thresholds ---
    SUSTAIN_EVA_FLOOR: float = 0.0
    SUSTAIN_LSI_CEIL: float = 0.35
    SUSTAIN_MOTIVATION_FLOOR: float = 40.0
    SUSTAIN_BURNOUT_CEIL: float = 70.0


NET_CONSTS = NetworkConstants()


# ─────────────────────────────────────────────────────────────────────────────
# 3. HELPER — ساخت SimulationConfig از BranchProfile + پارامترهای مشترک
# ─────────────────────────────────────────────────────────────────────────────
def _build_branch_config(
    profile: BranchProfile,
    shared: Dict,
    duration_months: int,
) -> SimulationConfig:
    """
    ترکیب پروفایل شعبه‌ای + پارامترهای مشترک سناریو →
    SimulationConfig سازگار با MicroEngine.__init__()
    """
    return SimulationConfig(
        duration_months=duration_months,
        initial_balance=profile.initial_balance,
        casa_ratio=profile.casa_ratio,
        initial_motivation=profile.initial_motivation,
        retail_share_pct=shared.get("retail_share_pct", 0.6),
        ftp_rate=shared.get("ftp_rate", 20.0),
        mizan_rate=shared.get("mizan_rate", 18.0),
        competitor_rate=shared.get("competitor_rate", 22.0),
        market_capacity_limit=shared.get("market_capacity_limit", 5e12),
        base_churn_rate=profile.base_churn_rate,
        total_target=profile.total_target,
        regional_difficulty=profile.regional_difficulty,
        attraction_block_size=profile.attraction_block_size,
        reward_unit_value=profile.reward_unit_value,
        max_total_budget=shared.get("max_total_budget", 50e9),
        reward_alpha=shared.get("reward_alpha", 5.0),
        reward_midpoint=shared.get("reward_midpoint", 1.0),
        enable_liquidity_override=shared.get("enable_liquidity_override", False),
        cannibal_sensitivity=shared.get("cannibal_sensitivity", 1.0),
        concentration_penalty_thresh=shared.get("concentration_penalty_thresh", 0.3),
        escrow_rate=shared.get("escrow_rate", 0.4),
        retention_period_weeks=shared.get("retention_period_weeks", 12),
        motivation_decay_rate=shared.get("motivation_decay_rate", 0.01),
        burnout_recovery_rate=shared.get("burnout_recovery_rate", 0.02),
        use_profit_gate=shared.get("use_profit_gate", True),
        use_growth_gate=shared.get("use_growth_gate", True),
        use_target_gate=shared.get("use_target_gate", True),
        monthly_weights=shared.get("monthly_weights", [1.0] * duration_months),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. DEFAULT BRANCH FLEET — ناوگان پیش‌فرض ۱۰ شعبه‌ای
# ─────────────────────────────────────────────────────────────────────────────
def default_branch_fleet(n: int = 10) -> List[BranchProfile]:
    """
    تولید n شعبه ناهمگن با seed ثابت (تکرارپذیری).
    در تولید واقعی، این تابع با خوانش از DB جایگزین می‌شود.
    """
    rng = np.random.default_rng(42)
    regions = ["تهران", "اصفهان", "مشهد", "تبریز", "شیراز"]
    tiers   = [1, 2, 2, 3, 3]

    fleet: List[BranchProfile] = []
    for i in range(n):
        ridx = i % len(regions)
        tier = tiers[ridx]
        scale = {1: 3.0, 2: 1.5, 3: 1.0}[tier]
        difficulty = round(0.7 + rng.random() * 0.8, 3)

        fleet.append(BranchProfile(
            branch_id=f"BR-{i + 1:03d}",
            branch_name=f"شعبه {regions[ridx]} {i + 1}",
            region=regions[ridx],
            tier=tier,
            initial_balance=scale * (800e9 + rng.random() * 400e9),
            casa_ratio=round(0.20 + rng.random() * 0.25, 3),
            total_target=scale * (300e9 + rng.random() * 200e9),
            regional_difficulty=difficulty,
            initial_motivation=round(55.0 + rng.random() * 30.0, 1),
            attraction_block_size=scale * (3e9 + rng.random() * 4e9),
            reward_unit_value=scale * (0.5e9 + rng.random() * 1e9),
            base_churn_rate=round(0.005 + rng.random() * 0.015, 4),
        ))
    return fleet


# ─────────────────────────────────────────────────────────────────────────────
# 5. PROXIMITY MATRIX — ماتریس مجاورت منطقه‌ای
# ─────────────────────────────────────────────────────────────────────────────
def _build_proximity_matrix(fleet: List[BranchProfile]) -> np.ndarray:
    """
    هم‌منطقه = 1.0 | غیرهم‌منطقه = PROXIMITY_DECAY | قطر = 0
    """
    n = len(fleet)
    prox = np.full((n, n), NET_CONSTS.PROXIMITY_DECAY, dtype=np.float64)
    for i in range(n):
        prox[i, i] = 0.0
        for j in range(i + 1, n):
            if fleet[i].region == fleet[j].region:
                prox[i, j] = 1.0
                prox[j, i] = 1.0
    return prox


# ─────────────────────────────────────────────────────────────────────────────
# 6. FLAT RESULT BUILDER — تسطیح خروجی MicroEngine
# ─────────────────────────────────────────────────────────────────────────────
def _flatten_micro_output(raw, profile: BranchProfile) -> Dict:
    """
    تبدیل خروجی MicroEngine.run() (List[Dict]) → دیکشنری تخت
    با آرایه‌های numpy برای مصرف در Phase 2 و Phase 3.
    """
    import numpy as np

    # raw is List[Dict] — each element is one week
    if isinstance(raw, list):
        flat: Dict = {}
        if not raw:
            return flat

        keys = [
            "total_vol", "portfolio_cof", "lsi", "pressure", "churn_rate",
            "inflow_organic", "inflow_cannibal", "payout_cash",
            "payout_escrow_released", "eva", "burnout", "target_line",
            "outflow", "weekly_cost", "time", "casa", "mizan",
            "motivation", "net_inflow", "escrow_stock",
        ]
        for key in keys:
            flat[key] = np.array([row.get(key, 0.0) for row in raw])

        # escrow_stock as final scalar (for backward compat)
        flat["escrow_stock_final"] = float(raw[-1].get("escrow_stock", 0.0))

    else:
        # legacy dict format fallback
        res = raw["res"]
        flat = {}
        for key in (
            "total_vol", "portfolio_cof", "lsi", "pressure", "churn_rate",
            "inflow_organic", "inflow_cannibal", "payout_cash",
            "payout_escrow_released", "eva", "burnout", "target_line",
            "outflow", "weekly_cost", "time",
        ):
            flat[key] = res[key].copy()
        flat["casa"] = raw["casa"].copy()
        flat["mizan"] = raw["mizan"].copy()
        flat["motivation"] = raw["motivation"].copy()
        flat["escrow_stock"] = raw["escrow_stock"]

    # متادیتای شعبه
    flat["branch_id"] = profile.branch_id
    flat["branch_name"] = profile.branch_name
    flat["region"] = profile.region
    flat["tier"] = profile.tier

    return flat



# ─────────────────────────────────────────────────────────────────────────────
# 7. SYSTEMIC KPI CALCULATORS
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_minmax(arr: np.ndarray) -> np.ndarray:
    """نرمال‌سازی min-max به بازه [0, 100]."""
    lo, hi = arr.min(), arr.max()
    span = hi - lo
    if span < 1e-15:
        return np.full_like(arr, 50.0)
    return (arr - lo) / span * 100.0


def compute_bhi_series(
    eva: np.ndarray,
    growth_pct: np.ndarray,
    motivation: np.ndarray,
    lsi: np.ndarray,
    burnout: np.ndarray,
    nc: NetworkConstants = NET_CONSTS,
) -> np.ndarray:
    r"""
    Branch Health Index — ترکیب وزنی نرمال‌شده ۵ بعد.

    $$BHI_t = w_E \hat{E}_t + w_G \hat{G}_t + w_M M_t
              + w_L (100 - \hat{L}_t) + w_B (100 - B_t)$$

    خروجی: آرایه [0, 100] هر هفته.
    """
    eva_norm = _normalize_minmax(np.cumsum(eva))
    growth_norm = _normalize_minmax(growth_pct)

    # LSI نرمال‌شده (محدوده فعلی 0~0.8 → 0~100)
    lsi_norm = np.clip(lsi / (CONSTS.LSI_THRESHOLD * 2.0 + 1e-15) * 100.0, 0, 100)

    bhi = (
        nc.BHI_W_EVA        * eva_norm
        + nc.BHI_W_GROWTH   * growth_norm
        + nc.BHI_W_MOTIVATION * np.clip(motivation, 0, 100)
        + nc.BHI_W_LSI      * (100.0 - lsi_norm)
        + nc.BHI_W_BURNOUT  * (100.0 - np.clip(burnout, 0, 100))
    )
    return np.clip(bhi, 0, 100)


def compute_sustainability_score(
    eva_weekly: np.ndarray,
    lsi: np.ndarray,
    motivation: np.ndarray,
    burnout: np.ndarray,
    nc: NetworkConstants = NET_CONSTS,
) -> np.ndarray:
    r"""
    Sustainability Score — درصد تجمعی هفته‌های «پایدار».

    هفته $t$ پایدار است اگر:
    $$S_t = \mathbb{1}[EVA_t > \epsilon] \;\cdot\;
            \mathbb{1}[LSI_t < \tau_L] \;\cdot\;
            \mathbb{1}[M_t > \mu_M] \;\cdot\;
            \mathbb{1}[B_t < \beta_B]$$
    """
    cond = (
        (eva_weekly > nc.SUSTAIN_EVA_FLOOR)
        & (lsi < nc.SUSTAIN_LSI_CEIL)
        & (motivation > nc.SUSTAIN_MOTIVATION_FLOOR)
        & (burnout < nc.SUSTAIN_BURNOUT_CEIL)
    ).astype(np.float64)

    idx = np.arange(1, len(cond) + 1, dtype=np.float64)
    return np.cumsum(cond) / idx * 100.0


def compute_roi_curve(
    eva: np.ndarray,
    weekly_cost: np.ndarray,
) -> np.ndarray:
    r"""
    منحنی ROI تجمعی:
    $$ROI_t = \frac{\sum_{i=0}^{t} EVA_i}{\sum_{i=0}^{t} Cost_i + \epsilon}$$
    """
    return np.cumsum(eva) / (np.cumsum(weekly_cost) + 1e-9)


def _growth_pct_series(total_vol: np.ndarray) -> np.ndarray:
    """رشد درصدی تجمعی نسبت به هفته صفر."""
    base = total_vol[0] + 1e-15
    return (total_vol - total_vol[0]) / base * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# 8. REWARD EFFICIENCY FRONTIER — محاسبه مرز کارایی پاداش
# ─────────────────────────────────────────────────────────────────────────────
def _compute_reward_efficiency_frontier(
    branch_snapshots: List[Dict],
) -> Dict[str, np.ndarray]:
    """
    مرز کارایی پاداش: نمودار scatter (total_payout vs total_eva)
    + محاسبه خط Pareto-optimal.
    """
    payouts = np.array([b["total_payout"] for b in branch_snapshots])
    evas = np.array([b["total_eva"] for b in branch_snapshots])

    # مرتب‌سازی بر اساس payout صعودی
    order = np.argsort(payouts)
    sorted_pay = payouts[order]
    sorted_eva = evas[order]

    # ساخت مرز Pareto (بالا-چپ): حفظ نقاطی که EVA جدید > بهترین قبلی
    frontier_pay = [sorted_pay[0]]
    frontier_eva = [sorted_eva[0]]
    best_eva = sorted_eva[0]
    for k in range(1, len(sorted_pay)):
        if sorted_eva[k] > best_eva:
            frontier_pay.append(sorted_pay[k])
            frontier_eva.append(sorted_eva[k])
            best_eva = sorted_eva[k]

    return {
        "all_payouts": payouts,
        "all_evas": evas,
        "frontier_payouts": np.array(frontier_pay),
        "frontier_evas": np.array(frontier_eva),
        "branch_ids": [b["branch_id"] for b in branch_snapshots],
    }


# ─────────────────────────────────────────────────────────────────────────────
# 9. MACRO ENGINE — کلاس اصلی شبیه‌سازی شبکه‌ای عامل‌بنیاد
# ─────────────────────────────────────────────────────────────────────────────
class MacroEngine:
    """
    موتور کلان شبکه‌ای — Agent-Based Network Simulation.

    هر شعبه یک عامل (نمونه MicroEngine) است.
    MacroEngine سه مسئولیت اصلی دارد:
      1. هماهنگی اجرای عامل‌ها
      2. مدیریت تعاملات شبکه‌ای (کانیبالیزیشن + سرایت LSI)
      3. تجمیع و محاسبه KPIهای سیستمی
    """

class MacroEngine:
    def __init__(
        self,
        scenario_or_fleet=None,
        shared_params: Optional[Dict] = None,
        duration_months: int = 12,
        net_consts: Optional[NetworkConstants] = None,
    ):
        # ── حالت ۱: ورودی dict سناریو (مطابق تست‌ها) ──
        if isinstance(scenario_or_fleet, dict):
            scenario = scenario_or_fleet
            branches_df = scenario.get("branches", scenario.get("df", pd.DataFrame()))
            self.branches_df = branches_df
            self.duration_months = scenario.get("duration_months", duration_months)
            sp = scenario.get("shared_params", {})
            self.shared = sp if sp else shared_params or {}
            self.fleet = self._df_to_fleet(branches_df)

        # ── حالت ۲: ورودی List[BranchProfile] (کد فعلی) ──
        elif isinstance(scenario_or_fleet, list):
            self.fleet = scenario_or_fleet
            self.shared = shared_params or {}
            self.duration_months = duration_months
            self.branches_df = None

        # ── حالت ۳: بدون ورودی ──
        else:
            self.fleet = default_branch_fleet()
            self.shared = shared_params or {}
            self.duration_months = duration_months
            self.branches_df = None

        self.n_branches = len(self.fleet)
        self.weeks = self.duration_months * 4
        self.nc = net_consts if net_consts is not None else NET_CONSTS
        self.proximity = _build_proximity_matrix(self.fleet)

    @staticmethod
    def _df_to_fleet(df: "pd.DataFrame") -> List[BranchProfile]:
        """Convert branches DataFrame to List[BranchProfile]."""
        import pandas as pd
        fleet = []
        for _, row in df.iterrows():
            total_bal = row.get("Total_Balance",
                        row.get("Balance_Jari", 0)
                        + row.get("Balance_Short", 0)
                        + row.get("Balance_Long", 0))
            fleet.append(BranchProfile(
                branch_id=str(int(row.get("Branch_ID", 0))),
                branch_name=row.get("Branch_Name", ""),
                region=row.get("Region", ""),
                tier=row.get("Tier", "درجه ۲"),
                initial_balance=float(total_bal),
                casa_share=float(row.get("CASA_Share", 0.4)),
                cof_rate=float(row.get("COF_Rate", 18.0)),
                churn_rate=float(row.get("Churn_Rate", 10.0)),
                plan_actual=float(row.get("Plan_Actual_Similar", total_bal)),
                regional_potential=float(row.get("Regional_Avg_Pot", 500e9)),
                employees=int(row.get("Employees", 20)),
                digital_index=float(row.get("Digital_Index", 45.0)),
                csat=float(row.get("CSAT", 60.0)),
                npa_ratio=float(row.get("NPA_Ratio", 3.0)),
                ticket_size=float(row.get("Ticket_Size", 5e8)),
                concentration_risk=float(row.get("Concentration_Risk", 0.15)),
            ))
        return fleet


    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1: اجرای مستقل شعب
    # ═══════════════════════════════════════════════════════════════════
    
    def _run_isolated_branches(self) -> List[Dict]:
        from utils import to_flat_arrays

        results: List[Dict] = []
        for profile in self.fleet:
            cfg = _build_branch_config(profile, self.shared, self.duration_months)
            engine = MicroEngine(cfg)
            raw = engine.run()

            # اگر خروجی MicroEngine لیست باشد، تبدیل به ساختار مورد انتظار
            if isinstance(raw, list):
                flat_arrays = to_flat_arrays(raw)
                raw = {
                    "res": flat_arrays,
                    "casa": flat_arrays.get("casa", np.zeros(self.weeks)),
                    "mizan": flat_arrays.get("mizan", np.zeros(self.weeks)),
                    "motivation": flat_arrays.get("motivation", np.ones(self.weeks) * 0.5),
                    "escrow_stock": 0.0,
                }

            flat = _flatten_micro_output(raw, profile)
            results.append(flat)
        return results


    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2: اثرات شبکه‌ای (هفته‌به‌هفته)
    # ═══════════════════════════════════════════════════════════════════
    def _apply_network_effects(self, branch_results: List[Dict]) -> List[Dict]:
        """
        پیمایش هفته‌ای: برای هر هفته t اثرات زیر اعمال می‌شود.

        2a) Cross-Branch Cannibalization:
            هر شعبه بخشی از ورودی شعب مجاور خود را تصاحب می‌کند.
            شدت تصاحب ∝ proximity × CROSS_BRANCH_CANNIBAL_RATE.

        2b) LSI Contagion:
            LSI واقعی هر شعبه ترکیبی از LSI محلی و LSI سیستمی وزن‌دار
            (بر حسب حجم) می‌شود.
        """
        n = self.n_branches
        weeks = self.weeks
        nc = self.nc
        prox = self.proximity  # (n, n)

        for t in range(weeks):
            # ── Gather state vectors for week t ──
            inflows = np.array(
                [br["inflow_organic"][t] for br in branch_results],
                dtype=np.float64,
            )
            lsi_vec = np.array(
                [br["lsi"][t] for br in branch_results],
                dtype=np.float64,
            )
            vol_vec = np.array(
                [br["total_vol"][t] for br in branch_results],
                dtype=np.float64,
            )

            # ── 2a: Cannibalization ──
            # cannibal_matrix[i, j] = مقداری که شعبه i از شعبه j می‌دزدد
            cannibal_matrix = nc.CROSS_BRANCH_CANNIBAL_RATE * prox * inflows[np.newaxis, :]

            # مجموع ستون j = کل مقداری که از شعبه j دزدیده می‌شود
            total_stolen_from = cannibal_matrix.sum(axis=0)
            # مجموع سطر i = کل مقداری که شعبه i از دیگران می‌گیرد
            total_gained_by = cannibal_matrix.sum(axis=1)

            for i in range(n):
                # سقف تلفات: حداکثر MAX_CANNIBAL_DRAIN از ورودی اصلی
                loss = min(total_stolen_from[i], abs(inflows[i]) * nc.MAX_CANNIBAL_DRAIN)
                gain = total_gained_by[i]

                # تعدیل سری‌های هفته t
                branch_results[i]["inflow_organic"][t] -= loss
                branch_results[i]["inflow_cannibal"][t] += gain

                net_delta = gain - loss
                branch_results[i]["total_vol"][t] += net_delta
                branch_results[i]["mizan"][t] += net_delta

            # ── 2b: LSI Contagion ──
            vol_weights = np.maximum(vol_vec, 1e-6)
            systemic_lsi = float(np.average(lsi_vec, weights=vol_weights))

            for i in range(n):
                local_lsi = branch_results[i]["lsi"][t]
                contagion = nc.LSI_CONTAGION_FACTOR * (systemic_lsi - local_lsi)
                adjusted = local_lsi + nc.SYSTEMIC_LSI_WEIGHT * contagion
                branch_results[i]["lsi"][t] = max(0.0, adjusted)

        return branch_results

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3: تجمیع + KPIهای سیستمی
    # ═══════════════════════════════════════════════════════════════════
    def _aggregate(self, branch_results: List[Dict]) -> Dict:
        """
        ساخت دیکشنری خروجی نهایی:

        ├── سری‌های زمانی سیستمی  (sys_*)
        ├── KPIهای سیستمی جدید    (sys_bhi, sys_sustainability, sys_roi)
        ├── جزئیات سطح شعبه      (branches: List[Dict])
        ├── مرز کارایی پاداش      (reward_frontier)
        └── خلاصه اسکالر          (summary: Dict)
        """
        n = self.n_branches
        weeks = self.weeks

        # ────────────────────────────────────────────────────────────
        # A. سری‌های زمانی تجمیعی (sum-aggregable)
        # ────────────────────────────────────────────────────────────
        SUM_KEYS = [
            "total_vol", "eva", "weekly_cost", "inflow_organic",
            "inflow_cannibal", "outflow", "casa", "mizan",
            "payout_cash", "payout_escrow_released",
        ]
        AVG_KEYS = ["motivation", "burnout", "lsi"]

        sys: Dict[str, np.ndarray] = {}
        for key in SUM_KEYS:
            sys[key] = np.zeros(weeks, dtype=np.float64)
        for key in AVG_KEYS:
            sys[key] = np.zeros(weeks, dtype=np.float64)

        for br in branch_results:
            for key in SUM_KEYS:
                sys[key] += br[key]
            for key in AVG_KEYS:
                sys[key] += br[key]

        # میانگین‌گیری شاخص‌های غیرجمع‌پذیر
        for key in AVG_KEYS:
            sys[key] /= n

        # ────────────────────────────────────────────────────────────
        # B. سری‌های مشتق سیستمی
        # ────────────────────────────────────────────────────────────
        sys_growth_pct = _growth_pct_series(sys["total_vol"])
        sys_eva_cumsum = np.cumsum(sys["eva"])
        sys_cost_cumsum = np.cumsum(sys["weekly_cost"])

        # ────────────────────────────────────────────────────────────
        # C. KPIهای سیستمی جدید
        # ────────────────────────────────────────────────────────────
        sys_bhi = compute_bhi_series(
            eva=sys["eva"],
            growth_pct=sys_growth_pct,
            motivation=sys["motivation"],
            lsi=sys["lsi"],
            burnout=sys["burnout"],
            nc=self.nc,
        )
        sys_sustainability = compute_sustainability_score(
            eva_weekly=sys["eva"],
            lsi=sys["lsi"],
            motivation=sys["motivation"],
            burnout=sys["burnout"],
            nc=self.nc,
        )
        sys_roi = compute_roi_curve(sys["eva"], sys["weekly_cost"])

        # ────────────────────────────────────────────────────────────
        # D. جزئیات سطح شعبه (branch snapshots)
        # ────────────────────────────────────────────────────────────
        branch_snapshots: List[Dict] = []
        branch_bhi_series: Dict[str, np.ndarray] = {}

        for br in branch_results:
            bid = br["branch_id"]
            br_growth = _growth_pct_series(br["total_vol"])

            br_bhi = compute_bhi_series(
                eva=br["eva"],
                growth_pct=br_growth,
                motivation=br["motivation"],
                lsi=br["lsi"],
                burnout=br["burnout"],
                nc=self.nc,
            )
            branch_bhi_series[bid] = br_bhi

            br_roi = compute_roi_curve(br["eva"], br["weekly_cost"])
            br_sustain = compute_sustainability_score(
                eva_weekly=br["eva"],
                lsi=br["lsi"],
                motivation=br["motivation"],
                burnout=br["burnout"],
                nc=self.nc,
            )

            total_payout = float(
                np.sum(br["payout_cash"]) + np.sum(br["payout_escrow_released"])
            )

            branch_snapshots.append({
                "branch_id": bid,
                "branch_name": br["branch_name"],
                "region": br["region"],
                "tier": br["tier"],
                "total_vol_final": float(br["total_vol"][-1]),
                "total_eva": float(np.sum(br["eva"])),
                "growth_pct": float(br_growth[-1]),
                "avg_motivation": float(np.mean(br["motivation"])),
                "avg_burnout": float(np.mean(br["burnout"])),
                "avg_lsi": float(np.mean(br["lsi"])),
                "bhi_final": float(br_bhi[-1]),
                "bhi_series": br_bhi,
                "roi_final": float(br_roi[-1]),
                "roi_series": br_roi,
                "sustainability_final": float(br_sustain[-1]),
                "sustainability_series": br_sustain,
                "total_payout": total_payout,

                # سری‌های کامل برای drill-down داشبورد
                "eva_series": br["eva"],
                "total_vol_series": br["total_vol"],
                "motivation_series": br["motivation"],
                "burnout_series": br["burnout"],
                "lsi_series": br["lsi"],
                "weekly_cost_series": br["weekly_cost"],
            })

        # ────────────────────────────────────────────────────────────
        # E. Reward Efficiency Frontier
        # ────────────────────────────────────────────────────────────
        reward_frontier = _compute_reward_efficiency_frontier(branch_snapshots)

        # ────────────────────────────────────────────────────────────
        # F. System Summary Scalars
        # ────────────────────────────────────────────────────────────
        summary = {
            "total_eva": float(np.sum(sys["eva"])),
            "avg_weekly_eva": float(np.mean(sys["eva"])),
            "net_growth": float(sys["total_vol"][-1] - sys["total_vol"][0]),
            "growth_pct": float(sys_growth_pct[-1]),
            "total_payout": float(
                np.sum(sys["payout_cash"]) + np.sum(sys["payout_escrow_released"])
            ),
            "avg_lsi": float(np.mean(sys["lsi"])),
            "lsi_violations": int(np.sum(sys["lsi"] > CONSTS.LSI_THRESHOLD)),
            "avg_motivation": float(np.mean(sys["motivation"])),
            "avg_burnout": float(np.mean(sys["burnout"])),
            "bhi_final": float(sys_bhi[-1]),
            "sustainability_final": float(sys_sustainability[-1]),
            "roi_final": float(sys_roi[-1]),
            "n_branches": n,
            "weeks": weeks,
        }

        # ────────────────────────────────────────────────────────────
        # G. Final Output Contract
        # ────────────────────────────────────────────────────────────
        return {
            "time": np.arange(weeks),

            # --- System aggregates ---
            "sys_total_vol": sys["total_vol"],
            "sys_eva": sys["eva"],
            "sys_eva_cumsum": sys_eva_cumsum,
            "sys_weekly_cost": sys["weekly_cost"],
            "sys_cost_cumsum": sys_cost_cumsum,
            "sys_inflow_organic": sys["inflow_organic"],
            "sys_inflow_cannibal": sys["inflow_cannibal"],
            "sys_outflow": sys["outflow"],
            "sys_casa": sys["casa"],
            "sys_mizan": sys["mizan"],

            # --- Human & risk dynamics ---
            "sys_motivation": sys["motivation"],
            "sys_burnout": sys["burnout"],
            "sys_lsi": sys["lsi"],
            "sys_growth_pct": sys_growth_pct,

            # --- Systemic KPIs ---
            "sys_bhi": sys_bhi,
            "sys_sustainability": sys_sustainability,
            "sys_roi": sys_roi,

            # --- Rewards ---
            "sys_payout_cash": sys["payout_cash"],
            "sys_payout_escrow": sys["payout_escrow_released"],

            # --- Branch-level outputs ---
            "branches": branch_snapshots,
            "branch_bhi_series": branch_bhi_series,

            # --- Efficiency frontier ---
            "reward_frontier": reward_frontier,
            "all_payouts": reward_frontier["all_payouts"],
            "all_evas": reward_frontier["all_evas"],
            "frontier_payouts": reward_frontier["frontier_payouts"],
            "frontier_evas": reward_frontier["frontier_evas"],
            "branch_ids": reward_frontier["branch_ids"],


            # --- Summary ---
            "summary": summary,
        }

    # ═══════════════════════════════════════════════════════════════════
    # PUBLIC API
    # ═══════════════════════════════════════════════════════════════════
    def run(self) -> Dict:
        """
        اجرای کامل شبیه‌سازی کلان.

        مراحل:
            1. اجرای MicroEngine برای تمام شعب
            2. اعمال تعاملات شبکه‌ای
            3. تجمیع نتایج و محاسبه KPIهای سیستمی
        """
        # Phase 1
        branch_results = self._run_isolated_branches()

        # Phase 2
        branch_results = self._apply_network_effects(branch_results)

        # Phase 3
        macro_output = self._aggregate(branch_results)

        return macro_output
# خط ~777 — تغییر نام از run به run_summary_df
def run_summary_df(self) -> "pd.DataFrame":
    """
    خلاصه DataFrame شعب — برای نمایش در UI.
    ابتدا run() اصلی را اجرا می‌کند، سپس خلاصه می‌سازد.
    """
    import pandas as pd

    # اگر قبلاً run اجرا نشده، اجرا کن
    if not hasattr(self, '_last_systemic_output') or self._last_systemic_output is None:
        self.run()

    # Phase 1-3 مجدد برای ساخت branch_results
    branch_results = self._run_isolated_branches()
    branch_results = self._apply_network_effects(branch_results)
    macro_output = self._aggregate(branch_results)

    rows = []
    for branch_snapshots in branch_results:
        snap = branch_snapshots[-1]

        rows.append({
            "Branch_ID": snap["branch_id"],
            "Branch_Name": snap["branch_name"],
            "Region": snap["region"],
            "Total_Achieved": max(snap["total_achieved"], 0.0),
            "Total_Reward": max(snap["total_reward"], 0.0),
            "Final_Actual_Achieved": max(snap["final_actual_achieved"], 0.0),
            "Final_Actual_Reward": min(snap["final_actual_reward"], snap["total_reward"]),
            "Reward_Cash": snap["reward_cash"],
            "Reward_Escrow": snap["reward_escrow"],
            "Revenue": snap["revenue"],
            "Cost": snap["cost"],
            "EVA_Branch": snap["eva"],
            "Net_EVA": snap["net_eva"],
        })

    result_df = pd.DataFrame(rows)
    self._last_systemic_output = macro_output
    return result_df
  

