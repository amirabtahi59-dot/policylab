# ==============================================================================
# FILE: micro_engine.py
# Bank Mellat Policy Lab - Micro Simulation Engine (STAGE 1 Rewrite)
# ==============================================================================
#
# Backward-compatibility contract
# --------------------------------
# run() returns  List[dict]  - one dict per week.
#
# Every dict contains AT LEAST these keys (consumed downstream):
#
#   analytics.py  → eva, total_vol, portfolio_cof, lsi,
#                    payout_cash, payout_escrow_released
#   visualization → mizan, portfolio_cof, motivation, weekly_cost,
#                    lsi, inflow_cannibal, inflow_organic, outflow,
#                    eva, burnout, time, total_vol
#   app.py        → lsi  (used in optimisation penalty)
#
# Additional keys preserved from legacy:
#   pressure, churn_rate, target_line, effort,
#   escrow_stock, casa, net_inflow, operating_profit,
#   reward_raw, reward_gated, market_saturation,
#   expected_reward, payout_total
#
# Helper:  to_flat_arrays(rows) converts the list-of-dicts into a single
#          dict-of-numpy-arrays so existing consumers (analytics / viz)
#          keep working with  res['eva']  style access.
# ==============================================================================

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List

import numpy as np

from config import SimulationConfig, BankingConstants, CONSTS


# ─────────────────────────────────────────────────────────────────────────────
# PURE UTILITY FUNCTIONS  (embedded - mirrors the Stage-1 utils.py additions)
# If you already have these in utils.py, swap the imports accordingly.
# ─────────────────────────────────────────────────────────────────────────────

def _update_motivation(
    motivation: float,
    reward_ratio: float,
    expected_reward: float,
    decay_rate: float,
    *,
    floor: float = 5.0,
    cap: float = 100.0,
) -> float:
    """Prospect-theory inspired motivation update.

    - reward_ratio = actual_reward / target_reward  (0..∞)
    - expected_reward = agent's adaptive anchor           (0..∞)
    - decay_rate = weekly decay when under-rewarded       (from cfg)

    Gain domain  (reward_ratio ≥ expected):  motivation rises (diminishing)
    Loss domain  (reward_ratio < expected):  motivation falls (steeper - ×2)
    """
    surprise = reward_ratio - expected_reward
    if surprise >= 0:
        delta = surprise * 10.0 * (1.0 - motivation / cap)   # diminishing
    else:
        delta = surprise * 20.0                                # loss aversion ×2

    # natural weekly decay
    motivation += delta - decay_rate * (motivation / cap)
    return float(np.clip(motivation, floor, cap))


def _update_burnout(
    burnout: float,
    pressure: float,
    rate_up: float,
    rate_down: float,
    *,
    cap: float = 100.0,
) -> float:
    """Asymmetric burnout with a softer activation threshold.

    Moderate sustained pressure should already create visible strain,
    while high pressure accelerates exhaustion materially.
    """
    if pressure > 0.68:
        burnout += 1.15 * rate_up * (cap - burnout) * (0.40 + pressure)
    elif pressure > 0.42:
        burnout += 0.70 * rate_up * (cap - burnout) * (pressure - 0.25)
    elif pressure > 0.20:
        burnout += 0.18 * rate_up * (cap - burnout) * (pressure - 0.15)
    else:
        burnout -= 1.15 * rate_down * burnout * (1.05 - pressure)
    return float(np.clip(burnout, 0.0, cap))


def _calculate_effort(
    motivation: float,
    burnout: float,
    regional_difficulty: float,
    *,
    cap: float = 100.0,
) -> float:
    """Effort ∈ [0, 1].  High motivation + low burnout → high effort."""
    raw = (motivation / cap) * (1.0 - 0.7 * burnout / cap)
    return float(np.clip(raw / max(regional_difficulty, 0.5), 0.0, 1.0))


def _calculate_blended_cof(
    casa_ratio: float,
    ftp_rate: float,
    mizan_rate: float,
    competitor_rate: float,
) -> float:
    """Three-tier weighted cost-of-funds.

    CASA (free/cheap)  vs  Mizan (term)  vs  Competitor-priced overflow.
    """
    casa_w = np.clip(casa_ratio, 0.0, 1.0)
    term_w = np.clip(1.0 - casa_w, 0.0, 0.7)
    comp_w = max(0.0, 1.0 - casa_w - term_w)
    cof = casa_w * ftp_rate * 0.3 + term_w * mizan_rate + comp_w * competitor_rate
    return float(cof)


def _logistic_market_saturation(
    current_volume: float,
    capacity: float,
    steepness: float = 10.0,
) -> float:
    """Returns a multiplier ∈ (0, 1] that dampens growth as volume → capacity."""
    if capacity <= 0:
        return 0.0
    x = current_volume / capacity
    return float(1.0 / (1.0 + math.exp(steepness * (x - 0.85))))


def _reward_multiplier(
    reward_func: str,
    achieve_ratio: float,
    threshold: float,
) -> float:
    """Legacy-compatible reward shape: linear, step, exponential, s-curve."""
    threshold = max(0.0, float(threshold))
    if achieve_ratio < threshold:
        return 0.0

    func = (reward_func or "linear").strip().lower()

    if func == "step":
        return 1.0
    if func == "exponential":
        return min(1.5, max(0.0, float(np.exp(min(1.0, achieve_ratio - 1.0)))))
    if func in {"s-curve", "scurve"}:
        return float(1.0 / (1.0 + math.exp(-8.0 * (achieve_ratio - threshold))))
    if func == "linear":
        return float(achieve_ratio)

    raise ValueError(f"Unknown reward_func: {reward_func!r}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER - convert list-of-dicts → dict-of-numpy-arrays  (for analytics/viz)
# ─────────────────────────────────────────────────────────────────────────────

def to_flat_arrays(rows: List[Dict]) -> Dict[str, np.ndarray]:
    """Convert the list-of-weekly-dicts into a dict of numpy arrays.

    Usage in app.py / analytics.py:
        rows = MicroEngine(cfg).run()          # list[dict]
        res  = to_flat_arrays(rows)            # dict[str, ndarray]
        AnalyticsEngine.analyze_micro(res, cfg)
    """
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


# ─────────────────────────────────────────────────────────────────────────────
# MICRO-ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class MicroEngine:
    """Weekly micro-simulation of a single branch under a reward policy."""

    # ── constructor ──────────────────────────────────────────────────────
    def __init__(
        self,
        cfg: SimulationConfig,
        consts: BankingConstants | None = None,
    ):
        self.cfg = cfg
        self.consts = consts or CONSTS

    # ── internal: sigmoid reward curve ───────────────────────────────────
    def _sigmoid_reward(self, achieve_ratio: float) -> float:
        """S-shaped reward intensity using cfg.reward_alpha / reward_midpoint."""
        alpha = getattr(self.cfg, "reward_alpha", 6.0)
        midpoint = getattr(self.cfg, "reward_midpoint", 0.5)
        return 1.0 / (1.0 + math.exp(-alpha * (achieve_ratio - midpoint)))

    def _target_curve(self, week: int) -> float:
        """Distribute total_target across weeks using monthly_weights."""
        weights = self.cfg.monthly_weights or [1.0]
        month_idx = min(week // 4, len(weights) - 1)
        weight_sum = sum(weights) or 1.0
        weekly_share = weights[month_idx] / weight_sum / 4.0
        return self.cfg.total_target * weekly_share


    # ══════════════════════════════════════════════════════════════════════
    #  RUN - main simulation loop
    # ══════════════════════════════════════════════════════════════════════
    def run(self) -> List[Dict]:
        cfg = self.cfg
        C = self.consts
        W = cfg.weeks

        # ── initial state ────────────────────────────────────────────────
        balance = float(cfg.initial_balance)
        casa = balance * cfg.casa_ratio
        mizan_vol = balance * (1.0 - cfg.casa_ratio)

        motivation = float(cfg.initial_motivation)
        burnout = 0.0
        expected_reward = 0.5          # adaptive anchor (ratio scale)

        cumulative_attraction = 0.0
        cumulative_reward_paid = 0.0

        # escrow queue: each element = (release_week, amount)
        escrow_queue: deque = deque()
        escrow_stock = 0.0

        # ── output collector ─────────────────────────────────────────────
        rows: List[Dict] = []

        # ── weekly loop ──────────────────────────────────────────────────
        for t in range(W):
            target_this_week = self._target_curve(t)

            # ─────────────── 1. BEHAVIOURAL LAYER ────────────────────────

            # 1a. effort driven by motivation / burnout / difficulty
            effort = _calculate_effort(
                motivation, burnout, cfg.regional_difficulty,
            )

            # 1b. market saturation dampener  (logistic cap)
            sat_mult = _logistic_market_saturation(
                balance, cfg.market_capacity_limit,
            )

            # 1c. competitive pressure  (0 = we dominate, 1 = we lose)
            spread_vs_market = cfg.mizan_rate - cfg.competitor_rate
            pressure = float(np.clip(
                -spread_vs_market / max(cfg.competitor_rate, 1.0)
                + cfg.regional_difficulty * 0.3,
                0.0, 1.0,
            ))

            # ─────────────── 2. INFLOW / OUTFLOW ────────────────────────

            reward_signal_intensity = float(np.clip((cfg.reward_unit_value / max(cfg.attraction_block_size, 1.0)) * 14.0, 0.0, 1.0))

            # 2a. organic inflow  (effort × growth × saturation × campaign attractiveness)
            organic_base = (
                C.NATURAL_WEEKLY_GROWTH
                * balance
                * effort
                * sat_mult
                * (1.0 + 0.42 * reward_signal_intensity - 0.16 * pressure)
            )
            inflow_organic = max(0.0, organic_base)

            # 2b. cannibalization (internal transfer - not true new money)
            cannibal_rate = (
                C.CANNIBAL_BASE_RATE
                * cfg.cannibal_sensitivity
                * (1.0 + 1.20 * pressure + 0.75 * reward_signal_intensity)
            )
            inflow_cannibal = cannibal_rate * balance

            # 2c. churn / outflow
            churn_rate = cfg.base_churn_rate * (
                1.0 + pressure * 0.95
                + max(0.0, burnout - 35.0) / 120.0
                - 0.30 * reward_signal_intensity
            )
            churn_rate = max(churn_rate, 0.0)
            outflow = churn_rate * balance

            # 2d. exogenous inflow from config
            balance_before = balance
            exogenous_base = cfg.market_capacity_limit * cfg.exogenous_inflow_rate
            inflow_exogenous = exogenous_base * effort * sat_mult * (1.0 + 0.85 * reward_signal_intensity - 0.20 * pressure)

            # True new money excludes internal cannibalization
            true_new_inflow = inflow_organic + inflow_exogenous
            total_inflow = true_new_inflow + inflow_cannibal
            net_inflow = total_inflow - outflow

            # Update product volumes explicitly so mix can evolve
            prev_casa_share = casa / max(balance_before, 1.0)

            casa_inflow = 0.65 * true_new_inflow
            mizan_inflow = 0.35 * true_new_inflow + inflow_cannibal

            casa_outflow = outflow * prev_casa_share
            mizan_outflow = outflow - casa_outflow

            casa = max(0.0, casa + casa_inflow - casa_outflow)
            mizan_vol = max(0.0, mizan_vol + mizan_inflow - mizan_outflow)

            balance = max(0.0, casa + mizan_vol)

            # Rewardable attraction should be based on real new money, not cannibalized money
            cumulative_attraction += max(0.0, true_new_inflow - outflow)

            # ─────────────── 3. REWARD CALCULATION ───────────────────────

            # 3a. achievement ratio
            achieve_ratio = (
                cumulative_attraction / max(target_this_week * (t + 1), 1.0)
            )

            # 3b. raw reward  (block-based)
            blocks_achieved = cumulative_attraction / max(
                cfg.attraction_block_size, 1.0
            )
            reward_raw = blocks_achieved * cfg.reward_unit_value

            # 3c. shape multiplier  (linear / step / exponential / s-curve)
            #     determine function name from gate flags for compatibility
            if getattr(cfg, "use_target_gate", False):
                func_name = "s-curve"
                shape = self._sigmoid_reward(achieve_ratio)
            else:
                func_name = "linear"
                shape = _reward_multiplier(func_name, achieve_ratio, 0.0)

            reward_shaped = reward_raw * shape
            # 3c-2. concentration penalty
            try:
                if cfg.retail_share_pct < cfg.concentration_penalty_thresh:
                    reward_shaped *= 0.8
            except AttributeError:
                pass

            # 3d. profitability gate  ─────────────────────────────────────
            #     (only pay reward if operating profit covers it)
            current_casa_ratio = casa / max(balance, 1.0)

            portfolio_cof = _calculate_blended_cof(
                current_casa_ratio, cfg.ftp_rate, cfg.mizan_rate, cfg.competitor_rate,
            )
            spread = cfg.ftp_rate - portfolio_cof
            gross_income = spread * balance / 52.0        # weekly
            opex = C.OPEX_RATIO * balance / 52.0
            operating_profit = gross_income - opex

            profit_ok = True
            if getattr(cfg, "use_profit_gate", False):
                if operating_profit < reward_shaped:
                    profit_ok = False

            # 3e. growth gate  ────────────────────────────────────────────
            growth_ok = True
            if getattr(cfg, "use_growth_gate", False):
                if net_inflow <= 0:
                    growth_ok = False

            # 3f. LSI calculation
            lsi = 1.0 - current_casa_ratio
            lsi_ok = lsi <= C.LSI_THRESHOLD

            # 3g. apply gates → gated reward
            gates_pass = profit_ok and growth_ok and lsi_ok
            reward_gated = reward_shaped if gates_pass else 0.0

            # 3g-2. liquidity override: LSI crisis + profit blocked → 50% payout
            if getattr(cfg, "enable_liquidity_override", False):
                if (not profit_ok) and lsi > 0.4:
                    reward_gated = reward_shaped * 0.5

            # 3h. budget cap
            headroom = max(0.0, cfg.max_total_budget - cumulative_reward_paid)
            reward_final = min(reward_gated, headroom)

            # 3i. operational pressure synthesis
            # combines competitive strain, target gap, reward disappointment,
            # and liquidity stress so behavioural charts remain connected to
            # policy levers and realized outcomes.
            target_gap = max(0.0, 1.0 - achieve_ratio)
            reward_ratio = reward_final / max(target_this_week * cfg.reward_unit_value, 1.0)
            reward_gap = max(0.0, expected_reward - reward_ratio)
            liquidity_stress = max(0.0, (lsi - C.LSI_THRESHOLD) / max(1e-9, 1.0 - C.LSI_THRESHOLD))
            operational_pressure = float(np.clip(
                pressure
                + 0.82 * target_gap
                + 0.62 * reward_gap
                + 0.58 * liquidity_stress
                + 0.38 * reward_signal_intensity
                + 0.22 * max(0.0, effort - 0.60),
                0.0, 1.0,
            ))
            expected_reward_amount = expected_reward * target_this_week * cfg.reward_unit_value


            # ─────────────── 4. ESCROW SPLIT ────────────────────────────

            escrow_rate_ratio = max(0.0, min(1.0, cfg.escrow_rate / 100.0))
            payout_cash = reward_final * (1.0 - escrow_rate_ratio)
            escrow_deposit = reward_final * escrow_rate_ratio

            if escrow_deposit > 0:
                release_at = t + cfg.retention_period_weeks
                escrow_queue.append((release_at, escrow_deposit))
                escrow_stock += escrow_deposit

            # release matured escrow
            payout_escrow_released = 0.0
            while escrow_queue and escrow_queue[0][0] <= t:
                _, amt = escrow_queue.popleft()
                payout_escrow_released += amt
                escrow_stock -= amt
            escrow_stock = max(0.0, escrow_stock)

            weekly_cost = payout_cash + payout_escrow_released
            cumulative_reward_paid += reward_final

            # ─────────────── 5. EVA  (Economic Value Added) ─────────────
            risk_charge = C.RISK_CHARGE * balance / 52.0
            capital_charge = (
                C.CAPITAL_RATIO * balance * C.COST_OF_EQUITY / 52.0
            )
            eva = operating_profit - risk_charge - capital_charge - weekly_cost

            # ─────────────── 6. BEHAVIOURAL STATE UPDATE ─────────────────

            # reward ratio for motivation signal
            motivation = _update_motivation(
                motivation,
                reward_ratio,
                expected_reward,
                cfg.motivation_decay_rate,
            )

            burnout = _update_burnout(
                burnout,
                operational_pressure,
                C.BURNOUT_RATE_UP,
                cfg.burnout_recovery_rate,
            )

            # adaptive expected-reward anchor  (exponential smoothing)
            expected_reward = 0.8 * expected_reward + 0.2 * reward_ratio

            # ─────────────── 7. RECORD WEEK ──────────────────────────────
            rows.append({
                # identity
                "week":                     t,
                "time":                     t,

                # volume & structure
                "total_vol":                balance,
                "casa":                     casa,
                "mizan":                    mizan_vol,
                "net_inflow":               net_inflow,

                # flows
                "inflow_organic":           inflow_organic,
                "inflow_cannibal":          inflow_cannibal,
                "inflow_exogenous":         inflow_exogenous,
                "outflow":                  outflow,
                "churn_rate":               churn_rate,

                # finance
                "portfolio_cof":            portfolio_cof,
                "lsi":                      lsi,
                "operating_profit":         operating_profit,
                "eva":                      eva,

                # reward & escrow
                "reward_raw":               reward_raw,
                "reward_gated":             reward_gated,
                "payout_cash":              payout_cash,
                "payout_escrow_released":   payout_escrow_released,
                "payout_total":             weekly_cost,
                "weekly_cost":              weekly_cost,
                "escrow_stock":             escrow_stock,

                # targets
                "target_line":              target_this_week,
                "achieve_ratio":            achieve_ratio,
                "market_saturation":        sat_mult,

                # behavioural
                "motivation":               motivation,
                "burnout":                  burnout,
                "effort":                   effort,
                "pressure":                 operational_pressure,
                "reward_ratio":             reward_ratio,
                "reward_signal_intensity":  reward_signal_intensity,
                "expected_reward":          expected_reward,
                "expected_reward_amount":   expected_reward_amount,
            })

        return rows