# ==============================================================================
# FILE: analytics.py
# Bank Mellat Policy Lab — Analytics Engine (STAGE 3 Rewrite)
# ==============================================================================
#
# Provides three analysis levels:
#   1. analyze_micro(res, cfg)       — single branch (backward-compat)
#   2. analyze_macro(macro_df, cfg)  — network summary from MacroEngine
#   3. analyze_systemic(res, cfg)    — advanced systemic KPIs
#
# All methods are @staticmethod on AnalyticsEngine for drop-in use.
#
# Backward-compatibility contract (app.py line ~282):
#   metrics, html = AnalyticsEngine.analyze_micro(res, cfg)
# ==============================================================================

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import SimulationConfig, BankingConstants, CONSTS
from utils import to_rial


# ─────────────────────────────────────────────────────────────────────────────
# CSS for HTML reports (shared)
# ─────────────────────────────────────────────────────────────────────────────

_REPORT_CSS = """
<style>
.report-card {
    font-family: Tahoma, Arial, sans-serif;
    direction: rtl;
    background: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 10px;
    padding: 18px;
    margin: 10px 0;
}
.report-card h3 { color: #2c3e50; margin-bottom: 12px; }
.report-card table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
}
.report-card td {
    padding: 8px 12px;
    border-bottom: 1px solid #eee;
}
.report-card td:first-child {
    font-weight: bold;
    color: #34495e;
    width: 45%;
}
.report-card td:last-child {
    text-align: left;
    color: #2c3e50;
}
.kpi-good  { color: #27ae60; font-weight: bold; }
.kpi-warn  { color: #f39c12; font-weight: bold; }
.kpi-bad   { color: #e74c3c; font-weight: bold; }
.section-divider {
    border: none;
    border-top: 2px dashed #bdc3c7;
    margin: 14px 0;
}
</style>
"""


def _kpi_class(value: float, good_thresh: float, bad_thresh: float,
               higher_is_better: bool = True) -> str:
    """Return CSS class based on threshold evaluation."""
    if higher_is_better:
        if value >= good_thresh:
            return "kpi-good"
        elif value >= bad_thresh:
            return "kpi-warn"
        return "kpi-bad"
    else:  # lower is better
        if value <= good_thresh:
            return "kpi-good"
        elif value <= bad_thresh:
            return "kpi-warn"
        return "kpi-bad"


def _trend_arrow(arr: np.ndarray) -> str:
    """Return a trend emoji based on first vs last quarter averages."""
    n = len(arr)
    if n < 8:
        return "—"
    q1 = np.mean(arr[: n // 4])
    q4 = np.mean(arr[3 * n // 4:])
    if q4 > q1 * 1.05:
        return "📈"
    elif q4 < q1 * 0.95:
        return "📉"
    return "➡️"


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    """Division with zero-safety."""
    return a / b if abs(b) > 1e-12 else default


# ═════════════════════════════════════════════════════════════════════════════
# ANALYTICS ENGINE
# ═════════════════════════════════════════════════════════════════════════════

class AnalyticsEngine:
    """Comprehensive analytics for micro, macro, and systemic analysis."""

    # ══════════════════════════════════════════════════════════════════════
    # 1. MICRO ANALYSIS  (backward-compatible with app.py)
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def analyze_micro(
        res: Dict[str, np.ndarray],
        cfg: SimulationConfig,
    ) -> Tuple[Dict[str, Any], str]:
        """Analyze a single MicroEngine run.

        Parameters
        ----------
        res : dict of numpy arrays from MicroEngine.run() → to_flat_arrays()
        cfg : SimulationConfig used for the run

        Returns
        -------
        (metrics_dict, html_report_string)

        Backward-compatible: app.py calls this as:
            metrics, html = AnalyticsEngine.analyze_micro(res, cfg)
        """
        weeks = cfg.weeks

        # ── Core Financial KPIs ──────────────────────────────────────────
        total_eva = float(np.sum(res["eva"]))
        avg_weekly_eva = _safe_div(total_eva, weeks)

        vol_start = float(res["total_vol"][0])
        vol_end = float(res["total_vol"][-1])
        net_growth = vol_end - vol_start
        growth_pct = _safe_div(net_growth, vol_start) * 100

        avg_cof = float(np.mean(res["portfolio_cof"]))

        total_payout = float(
            np.sum(res.get("payout_cash", np.zeros(1)))
            + np.sum(res.get("payout_escrow_released", np.zeros(1)))
        )

        # ── Behavioral KPIs (NEW) ────────────────────────────────────────
        motivation = res.get("motivation", np.full(weeks, 50.0))
        burnout = res.get("burnout", np.zeros(weeks))
        effort = res.get("effort", np.zeros(weeks))
        lsi = res.get("lsi", np.zeros(weeks))

        avg_motivation = float(np.mean(motivation))
        avg_burnout = float(np.mean(burnout))
        peak_burnout = float(np.max(burnout)) if len(burnout) > 0 else 0.0
        avg_effort = float(np.mean(effort))

        # Behavioral Health Index: motivation headroom above burnout
        # BHI ∈ [0, 100];  higher = healthier
        bhi_series = np.clip(motivation - burnout, 0.0, 100.0)
        avg_bhi = float(np.mean(bhi_series))

        # LSI violations
        lsi_threshold = getattr(CONSTS, "LSI_THRESHOLD", 0.4)
        lsi_violations = int(np.sum(lsi > lsi_threshold))

        # ── Financial Efficiency KPIs (NEW) ──────────────────────────────
        total_reward_cost = float(np.sum(res.get("weekly_cost", np.zeros(1))))
        reward_roi = _safe_div(total_eva, total_reward_cost)

        # CoF spread vs mizan rate
        mizan_rate = getattr(cfg, "mizan_rate", 0.18)
        cof_spread = avg_cof - mizan_rate  # negative = good (cheaper funding)

        # Escrow efficiency: how much escrow was actually released vs stocked
        escrow_stock_final = float(res.get("escrow_stock", np.zeros(1))[-1])
        total_escrow_released = float(
            np.sum(res.get("payout_escrow_released", np.zeros(1)))
        )

        # Achievement ratio (final week)
        achieve_final = float(res.get("achieve_ratio", np.array([0.0]))[-1])

        # ── Assemble metrics dict ────────────────────────────────────────
        metrics = {
            # Legacy (backward-compat)
            "total_eva":        total_eva,
            "avg_weekly_eva":   avg_weekly_eva,
            "net_growth":       net_growth,
            "growth_pct":       growth_pct,
            "avg_cof":          avg_cof,
            "lsi_violations":   lsi_violations,
            "total_payout":     total_payout,
            # New — Behavioral
            "avg_motivation":   avg_motivation,
            "avg_burnout":      avg_burnout,
            "peak_burnout":     peak_burnout,
            "avg_effort":       avg_effort,
            "avg_bhi":          avg_bhi,
            # New — Financial Efficiency
            "total_reward_cost": total_reward_cost,
            "reward_roi":       reward_roi,
            "cof_spread":       cof_spread,
            "achieve_ratio":    achieve_final,
            "escrow_stock":     escrow_stock_final,
            "escrow_released":  total_escrow_released,
        }

        # ── HTML Report ──────────────────────────────────────────────────
        bhi_cls = _kpi_class(avg_bhi, 50, 25)
        roi_cls = _kpi_class(reward_roi, 2.0, 1.0)
        cof_cls = _kpi_class(cof_spread, 0.0, 0.02, higher_is_better=False)
        mot_cls = _kpi_class(avg_motivation, 70, 40)
        burn_cls = _kpi_class(peak_burnout, 30, 60, higher_is_better=False)

        html_report = f"""
        {_REPORT_CSS}
        <div class='report-card'>
            <h3>📊 خلاصه تحلیل شبیه‌سازی خُرد</h3>

            <table>
                <tr><td colspan='2'><strong>💰 عملکرد مالی</strong></td></tr>
                <tr><td>EVA کل</td>
                    <td>{to_rial(total_eva)} {_trend_arrow(res['eva'])}</td></tr>
                <tr><td>EVA میانگین هفتگی</td>
                    <td>{to_rial(avg_weekly_eva)}</td></tr>
                <tr><td>رشد خالص حجم</td>
                    <td>{to_rial(net_growth)} ({growth_pct:.1f}%)</td></tr>
                <tr><td>میانگین CoF</td>
                    <td>{avg_cof:.4f}</td></tr>
                <tr><td>اسپرد CoF vs میزان</td>
                    <td><span class='{cof_cls}'>{cof_spread:+.4f}</span></td></tr>
                <tr><td>نرخ تحقق هدف</td>
                    <td>{achieve_final:.1%}</td></tr>
            </table>

            <hr class='section-divider'>

            <table>
                <tr><td colspan='2'><strong>🧠 سلامت رفتاری</strong></td></tr>
                <tr><td>شاخص سلامت رفتاری (BHI)</td>
                    <td><span class='{bhi_cls}'>{avg_bhi:.1f}</span></td></tr>
                <tr><td>میانگین انگیزه</td>
                    <td><span class='{mot_cls}'>{avg_motivation:.1f}%</span>
                        {_trend_arrow(motivation)}</td></tr>
                <tr><td>پیک فرسودگی</td>
                    <td><span class='{burn_cls}'>{peak_burnout:.1f}%</span></td></tr>
                <tr><td>میانگین تلاش</td>
                    <td>{avg_effort:.1f}%</td></tr>
                <tr><td>هفته‌های نقض LSI</td>
                    <td>{lsi_violations} از {weeks}</td></tr>
            </table>

            <hr class='section-divider'>

            <table>
                <tr><td colspan='2'><strong>💎 بهره‌وری پاداش</strong></td></tr>
                <tr><td>مجموع پرداخت پاداش</td>
                    <td>{to_rial(total_payout)}</td></tr>
                <tr><td>هزینه کل پاداش</td>
                    <td>{to_rial(total_reward_cost)}</td></tr>
                <tr><td>ROI پاداش (EVA/هزینه)</td>
                    <td><span class='{roi_cls}'>{reward_roi:.2f}x</span></td></tr>
                <tr><td>موجودی امانی</td>
                    <td>{to_rial(escrow_stock_final)}</td></tr>
                <tr><td>مجموع آزاد شده امانی</td>
                    <td>{to_rial(total_escrow_released)}</td></tr>
            </table>
        </div>
        """

        return metrics, html_report

    # ══════════════════════════════════════════════════════════════════════
    # 2. MACRO ANALYSIS  (NEW — for MacroEngine output)
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def analyze_macro(
        macro_df: pd.DataFrame,
        cfg: SimulationConfig,
        network_ts: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Analyze the MacroEngine per-branch DataFrame.

        Parameters
        ----------
        macro_df    : DataFrame returned by MacroEngine.run()
        cfg         : SimulationConfig (base config)
        network_ts  : optional aggregated network time-series arrays

        Returns
        -------
        (metrics_dict, html_report_string)
        """
        n = len(macro_df)
        if n == 0:
            return {}, "<div class='report-card'><p>داده‌ای موجود نیست.</p></div>"

        # ── Network aggregates ───────────────────────────────────────────
        total_eva = float(macro_df["Net_EVA"].sum())
        total_reward = float(macro_df["Final_Actual_Reward"].sum())
        total_achieved = float(macro_df["Final_Actual_Achieved"].sum())
        total_target = float(macro_df["Total_Target_Plan"].sum())

        achieve_ratio = _safe_div(total_achieved, total_target)
        reward_roi = _safe_div(total_eva, total_reward)

        # ── Branch dispersion ────────────────────────────────────────────
        eva_std = float(macro_df["Net_EVA"].std())
        eva_cv = _safe_div(eva_std, abs(total_eva / max(n, 1)))

        # Gini coefficient of achieved across branches
        achieved_arr = macro_df["Final_Actual_Achieved"].values
        gini = AnalyticsEngine._gini(achieved_arr)

        # ── Behavioral averages ──────────────────────────────────────────
        avg_mot = float(macro_df.get("Avg_Motivation", pd.Series([50])).mean())
        avg_burn = float(macro_df.get("Avg_Burnout", pd.Series([0])).mean())
        avg_lsi = float(macro_df.get("Avg_LSI", pd.Series([0])).mean())
        avg_cof = float(macro_df.get("Avg_CoF", pd.Series([0])).mean())

        network_bhi = max(0.0, avg_mot - avg_burn)

        # ── Top / bottom performers ──────────────────────────────────────
        top5 = macro_df.nlargest(min(5, n), "Net_EVA")[
            ["Branch_Name", "Net_EVA", "Final_Actual_Achieved"]
        ]
        bottom5 = macro_df.nsmallest(min(5, n), "Net_EVA")[
            ["Branch_Name", "Net_EVA", "Final_Actual_Achieved"]
        ]

        # ── Time-series metrics (if available) ───────────────────────────
        ts_metrics = {}
        if network_ts and "eva" in network_ts:
            ts_eva = network_ts["eva"]
            ts_metrics["cumulative_eva_trend"] = _trend_arrow(np.cumsum(ts_eva))
            ts_metrics["eva_volatility"] = float(np.std(ts_eva))

            if "motivation" in network_ts:
                ts_mot = network_ts["motivation"]
                ts_metrics["motivation_trend"] = _trend_arrow(ts_mot)

        # ── Assemble metrics ─────────────────────────────────────────────
        metrics = {
            "n_branches":       n,
            "total_eva":        total_eva,
            "total_reward":     total_reward,
            "total_achieved":   total_achieved,
            "total_target":     total_target,
            "achieve_ratio":    achieve_ratio,
            "reward_roi":       reward_roi,
            "eva_cv":           eva_cv,
            "gini":             gini,
            "network_bhi":      network_bhi,
            "avg_motivation":   avg_mot,
            "avg_burnout":      avg_burn,
            "avg_lsi":          avg_lsi,
            "avg_cof":          avg_cof,
            **ts_metrics,
        }

        # ── HTML Report ──────────────────────────────────────────────────
        gini_cls = _kpi_class(gini, 0.3, 0.5, higher_is_better=False)
        roi_cls = _kpi_class(reward_roi, 2.0, 1.0)
        bhi_cls = _kpi_class(network_bhi, 50, 25)

        top_rows = "".join(
            f"<tr><td>{r['Branch_Name']}</td>"
            f"<td>{to_rial(r['Net_EVA'])}</td>"
            f"<td>{to_rial(r['Final_Actual_Achieved'])}</td></tr>"
            for _, r in top5.iterrows()
        )
        bottom_rows = "".join(
            f"<tr><td>{r['Branch_Name']}</td>"
            f"<td>{to_rial(r['Net_EVA'])}</td>"
            f"<td>{to_rial(r['Final_Actual_Achieved'])}</td></tr>"
            for _, r in bottom5.iterrows()
        )

        html_report = f"""
        {_REPORT_CSS}
        <div class='report-card'>
            <h3>🏦 تحلیل شبکه — {n} شعبه</h3>

            <table>
                <tr><td colspan='2'><strong>💰 عملکرد کلان</strong></td></tr>
                <tr><td>EVA کل شبکه</td>
                    <td>{to_rial(total_eva)}</td></tr>
                <tr><td>مجموع تحقق</td>
                    <td>{to_rial(total_achieved)}</td></tr>
                <tr><td>نرخ تحقق هدف</td>
                    <td>{achieve_ratio:.1%}</td></tr>
                <tr><td>ROI پاداش شبکه</td>
                    <td><span class='{roi_cls}'>{reward_roi:.2f}x</span></td></tr>
                <tr><td>ضریب جینی تحقق</td>
                    <td><span class='{gini_cls}'>{gini:.3f}</span></td></tr>
            </table>

            <hr class='section-divider'>

            <table>
                <tr><td colspan='2'><strong>🧠 سلامت رفتاری شبکه</strong></td></tr>
                <tr><td>شاخص BHI شبکه</td>
                    <td><span class='{bhi_cls}'>{network_bhi:.1f}</span></td></tr>
                <tr><td>میانگین انگیزه</td>
                    <td>{avg_mot:.1f}%</td></tr>
                <tr><td>میانگین فرسودگی</td>
                    <td>{avg_burn:.1f}%</td></tr>
                <tr><td>میانگین LSI</td>
                    <td>{avg_lsi:.3f}</td></tr>
            </table>

            <hr class='section-divider'>

            <table>
                <tr><td colspan='3'><strong>🏆 پنج شعبه برتر</strong></td></tr>
                <tr style='font-weight:bold'>
                    <td>شعبه</td><td>EVA</td><td>تحقق</td></tr>
                {top_rows}
            </table>

            <hr class='section-divider'>

            <table>
                <tr><td colspan='3'><strong>⚠️ پنج شعبه نیازمند توجه</strong></td></tr>
                <tr style='font-weight:bold'>
                    <td>شعبه</td><td>EVA</td><td>تحقق</td></tr>
                {bottom_rows}
            </table>
        </div>
        """

        return metrics, html_report

    # ══════════════════════════════════════════════════════════════════════
    # 3. SYSTEMIC / ADVANCED KPIs  (NEW)
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def analyze_systemic(
        res: Dict[str, np.ndarray],
        cfg: SimulationConfig,
    ) -> Dict[str, Any]:
        weeks = len(res.get("eva", []))
        if weeks == 0:
            return {}

        # ── BHI ──
        motivation = res.get("motivation", np.full(weeks, 50.0))
        burnout = res.get("burnout", np.zeros(weeks))
        bhi = np.clip(motivation - burnout, 0.0, 100.0)
        bhi_delta = np.diff(bhi, prepend=bhi[0])

        # ── EVA & cost ──
        eva = res.get("eva", np.zeros(weeks))
        weekly_cost = res.get("weekly_cost", np.zeros(weeks))
        eva_cumsum = np.cumsum(eva)
        cost_cumsum = np.cumsum(weekly_cost)

        roi_curve = np.where(
            np.abs(cost_cumsum) > 1e-9,
            eva_cumsum / cost_cumsum,
            0.0,
        )

        breakeven_mask = eva_cumsum > cost_cumsum
        breakeven_week = int(np.argmax(breakeven_mask)) if np.any(breakeven_mask) else -1

        # ── CoF dynamics ──
        portfolio_cof = res.get("portfolio_cof", np.zeros(weeks))
        mizan_rate = getattr(cfg, "mizan_rate", 0.18)
        cof_spread = portfolio_cof - mizan_rate

        if weeks > 1:
            x = np.arange(weeks)
            cof_slope = float(np.polyfit(x, cof_spread, 1)[0])
        else:
            cof_slope = 0.0

        # ── Effort efficiency ──
        effort = res.get("effort", np.ones(weeks))
        effort_efficiency = np.where(
            effort > 1e-9,
            eva / effort,
            0.0,
        )

        # ── Reward elasticity ──
        achieve = res.get("achieve_ratio", np.zeros(weeks))
        payout = res.get("payout_total", np.zeros(weeks))
        window = min(8, weeks // 4) if weeks >= 8 else max(1, weeks)

        def _rolling_elasticity(a, b, w):
            elast = np.zeros(len(a))
            for i in range(w, len(a)):
                da = a[i] - a[i - w]
                db = b[i] - b[i - w]
                elast[i] = _safe_div(da, db)
            return elast

        reward_elasticity = _rolling_elasticity(achieve, payout, window)

        # ── Sustainability ──
        lsi = res.get("lsi", np.zeros(weeks))
        sustainability = np.clip(
            0.4 * (bhi / 100.0)
            + 0.4 * np.clip(
                roi_curve / max(np.max(np.abs(roi_curve)), 1e-9),
                -1, 1,
            )
            + 0.2 * (1.0 - np.clip(lsi / max(np.max(lsi), 1e-9), 0, 1)),
            0.0,
            1.0,
        )

        # ── Gini on total volume ──
        total_vol = res.get("total_vol", np.zeros(weeks))
        if len(total_vol) > 1 and np.sum(total_vol) > 1e-9:
            sorted_vol = np.sort(total_vol)
            n = len(sorted_vol)
            index = np.arange(1, n + 1)
            gini_total_vol = float(
                (2 * np.sum(index * sorted_vol)) / (n * np.sum(sorted_vol))
                - (n + 1) / n
            )
        else:
            gini_total_vol = 0.0

        # ── Crisis weeks ──
        crisis_weeks = int(np.sum(eva < 0))

        # ── Resilience score ──
        if weeks > 1 and crisis_weeks < weeks:
            resilience_score = float(1.0 - crisis_weeks / weeks)
        else:
            resilience_score = 0.0

        # Volatility of EVA
        volatility_eva = float(np.std(eva)) if len(eva) > 1 else 0.0


        return {
            "weeks": weeks,
            "bhi": bhi,
            "bhi_delta": bhi_delta,
            "eva_cumsum": eva_cumsum,
            "cost_cumsum": cost_cumsum,
            "roi_curve": roi_curve,
            "breakeven_week": breakeven_week,
            "cof_spread": cof_spread,
            "cof_slope": cof_slope,
            "effort_efficiency": effort_efficiency,
            "reward_elasticity": reward_elasticity,
            "sustainability": sustainability,
            "gini_total_vol": gini_total_vol,
            "crisis_weeks": crisis_weeks,
            "resilience_score": resilience_score,
            "volatility_eva": volatility_eva,
        }



    # ══════════════════════════════════════════════════════════════════════
    # UTILITY: Gini coefficient
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _gini(arr: np.ndarray) -> float:
        """Compute the Gini coefficient of an array of values."""
        arr = np.abs(np.asarray(arr, dtype=float))
        if len(arr) < 2 or arr.sum() == 0:
            return 0.0
        sorted_arr = np.sort(arr)
        n = len(sorted_arr)
        index = np.arange(1, n + 1)
        return float(
            (2.0 * np.sum(index * sorted_arr) - (n + 1) * np.sum(sorted_arr))
            / (n * np.sum(sorted_arr))
        )
