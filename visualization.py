# ==============================================================================
# FILE: visualization.py
# Bank Mellat Policy Lab — Visualization Engine (STAGE 4 — Executive Edition)
# ==============================================================================
#
# PUBLIC API:
#   Visualizer.plot_micro_results(res, cfg, prev_res=None)  → fig   (11 legacy subplots)
#   Visualizer.plot_behavioral_dynamics(res, cfg)            → fig   (STAGE 3)
#   Visualizer.plot_financial_performance(res, cfg)          → fig   (STAGE 3)
#   Visualizer.plot_systemic_health(res, cfg, metrics)       → fig   (STAGE 3)
#   Visualizer.plot_macro_dashboard(macro_df, cfg)           → fig   (STAGE 3)
#
#   ★ NEW EXECUTIVE CHARTS (STAGE 4):
#   Visualizer.plot_executive_war_room(res, cfg, metrics)    → fig, insights_html
#   Visualizer.plot_reward_efficiency_frontier(res, cfg)     → fig, insights_html
#   Visualizer.plot_branch_health_radar(res, cfg, metrics)   → fig, insights_html
#
# ALL chart methods return (fig, insights_html) for Streamlit embedding.
# insights_html is RTL Farsi HTML suitable for st.markdown(unsafe_allow_html=True).
# ==============================================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")                        # headless for Streamlit
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from math import pi

from config import CONSTS
from utils import farsi_text, to_rial

# ── matplotlib Farsi-safe defaults ────────────────────────────────────────────
plt.rcParams.update({
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 120,
    "figure.facecolor": "#fafafa",
})


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER: FARSI INTERPRETATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
class _FarsiInterpreter:
    """
    Generates rich, context-aware Farsi text boxes for every chart panel.
    Each method returns a plain Farsi string (no reshaping here — the caller
    wraps it in farsi_text() before rendering onto the axes).

    Design rule: every interpretation must contain:
      ① a STATUS word  (مطلوب / هشدار / بحرانی / …)
      ② a KEY NUMBER   (average, total, peak, …)
      ③ a TREND word   (صعودی / نزولی / پایدار)
      ④ an ACTION hint  (one-line prescription)
    """

    # ── generic helpers ───────────────────────────────────────────────────
    @staticmethod
    def _trend(data):
        if len(data) < 2:
            return "پایدار"
        slope = np.polyfit(range(len(data)), data, 1)[0]
        if slope > 0.01 * np.mean(np.abs(data) + 1e-9):
            return "صعودی"
        elif slope < -0.01 * np.mean(np.abs(data) + 1e-9):
            return "نزولی"
        return "پایدار"

    @staticmethod
    def _status_3(val, good_thresh, warn_thresh, higher_is_better=True):
        """Return مطلوب / هشدار / بحرانی with thresholds."""
        if higher_is_better:
            if val >= good_thresh:
                return "مطلوب", "#27ae60"
            elif val >= warn_thresh:
                return "هشدار", "#f39c12"
            return "بحرانی", "#e74c3c"
        else:
            if val <= good_thresh:
                return "مطلوب", "#27ae60"
            elif val <= warn_thresh:
                return "هشدار", "#f39c12"
            return "بحرانی", "#e74c3c"

    # ── per-chart interpretations ─────────────────────────────────────────

    @staticmethod
    def mizan(data):
        trend = _FarsiInterpreter._trend(data)
        total = data[-1] if len(data) else 0
        growth = (data[-1] - data[0]) / (abs(data[0]) + 1e-9) * 100 if len(data) > 1 else 0
        status, _ = _FarsiInterpreter._status_3(growth, 10, 0)
        return (
            f"وضعیت: {status} | رشد دوره: {growth:.1f}٪ | روند: {trend}\n"
            f"مانده پایانی: {to_rial(total)}\n"
            f"{'✅ جذب مؤثر بوده است.' if growth > 5 else '⚠️ بازنگری در سیاست جذب پیشنهاد می‌شود.'}"
        )

    @staticmethod
    def portfolio_cof(data):
        avg = float(np.mean(data))
        trend = _FarsiInterpreter._trend(data)
        status, _ = _FarsiInterpreter._status_3(avg, 20, 25, higher_is_better=False)
        return (
            f"وضعیت: {status} | میانگین CoF: {avg:.2f}٪ | روند: {trend}\n"
            f"{'✅ هزینه تمام‌شده در محدوده کنترل.' if avg < 22 else '⚠️ فشار هزینه بالاست — بازنگری ترکیب منابع.'}"
        )

    @staticmethod
    def motivation(data):
        avg = float(np.mean(data))
        end = data[-1] if len(data) else 0
        trend = _FarsiInterpreter._trend(data)
        status, _ = _FarsiInterpreter._status_3(avg, 70, 40)
        return (
            f"وضعیت: {status} | میانگین انگیزه: {avg:.1f}٪ | پایان دوره: {end:.1f}٪ | روند: {trend}\n"
            f"{'✅ نیروی انسانی پرانرژی.' if avg > 65 else '⚠️ افت انگیزه — تقویت پاداش یا کاهش فشار هدف‌گذاری.'}"
        )

    @staticmethod
    def cumulative_reward(data):
        total = data[-1] if len(data) else 0
        trend = _FarsiInterpreter._trend(data)
        return (
            f"مجموع پاداش تجمعی: {to_rial(total)} | روند: {trend}\n"
            f"{'⚠️ شتاب هزینه بالاست — بررسی سقف بودجه.' if trend == 'صعودی' and total > 0 else '✅ روند هزینه تحت کنترل.'}"
        )

    @staticmethod
    def lsi(data):
        peak = float(np.max(data)) if len(data) else 0
        violations = int(np.sum(np.array(data) > CONSTS.LSI_THRESHOLD))
        status, _ = _FarsiInterpreter._status_3(peak, CONSTS.LSI_THRESHOLD, CONSTS.LSI_THRESHOLD * 1.2, higher_is_better=False)
        return (
            f"وضعیت نقدینگی: {status} | پیک LSI: {peak:.3f} | هفته‌های نقض: {violations}\n"
            f"{'🔴 ریسک نقدینگی! نسبت CASA باید افزایش یابد.' if violations > 4 else '✅ شاخص نقدینگی پایدار.'}"
        )

    @staticmethod
    def cannibal(data):
        total = float(np.sum(data))
        avg = float(np.mean(data)) if len(data) else 0
        trend = _FarsiInterpreter._trend(data)
        status, _ = _FarsiInterpreter._status_3(avg, 0.005 * 1e9, 0.02 * 1e9, higher_is_better=False)
        return (
            f"وضعیت: {status} | مجموع کانیبالیزیشن: {to_rial(total)} | روند: {trend}\n"
            f"{'⚠️ جذب از محل جابه‌جایی داخلی بالاست.' if total > 1e9 else '✅ جذب خالص غالب بر جابه‌جایی.'}"
        )

    @staticmethod
    def flow(inflow, outflow):
        net = float(np.sum(inflow) - np.sum(outflow))
        ratio = float(np.sum(inflow)) / (float(np.sum(outflow)) + 1e-9)
        status = "مثبت" if net > 0 else "منفی"
        return (
            f"تراز جریان: {status} | نسبت ورودی/خروجی: {ratio:.2f}\n"
            f"مجموع ورودی ارگانیک: {to_rial(np.sum(inflow))} | مجموع خروجی: {to_rial(np.sum(outflow))}\n"
            f"{'✅ شعبه در حال رشد خالص.' if net > 0 else '🔴 ریزش بیش از جذب — فوریت بازنگری.'}"
        )

    @staticmethod
    def eva(data):
        total = float(np.sum(data))
        cum = np.cumsum(data)
        weeks_positive = int(np.sum(np.array(data) > 0))
        trend = _FarsiInterpreter._trend(cum)
        status = "مثبت" if total > 0 else "منفی"
        return (
            f"سودآوری نهایی: {status} | مجموع EVA: {to_rial(total)} | روند تجمعی: {trend}\n"
            f"هفته‌های سودساز: {weeks_positive} از {len(data)}\n"
            f"{'✅ خلق ارزش مستمر.' if weeks_positive > len(data) * 0.7 else '⚠️ بخش قابل‌توجهی از دوره ارزش‌سوز بوده.'}"
        )

    @staticmethod
    def burnout(data):
        peak = float(np.max(data)) if len(data) else 0
        avg = float(np.mean(data)) if len(data) else 0
        trend = _FarsiInterpreter._trend(data)
        status, _ = _FarsiInterpreter._status_3(peak, 30, 60, higher_is_better=False)
        return (
            f"وضعیت: {status} | پیک فرسودگی: {peak:.1f}٪ | میانگین: {avg:.1f}٪ | روند: {trend}\n"
            f"{'🔴 فرسودگی بحرانی — ریسک ترک خدمت بالا.' if peak > 60 else '✅ فشار کاری در محدوده قابل‌تحمل.'}"
        )

    @staticmethod
    def roi(roi_data, eva_data, cost_data):
        final_roi = roi_data[-1] if len(roi_data) else 0
        total_cost = float(np.sum(cost_data))
        total_eva = float(np.sum(eva_data))
        status, _ = _FarsiInterpreter._status_3(final_roi, 1.0, 0.5)
        return (
            f"وضعیت: {status} | ROI نهایی: {final_roi:.2f}x | مجموع هزینه: {to_rial(total_cost)}\n"
            f"به ازای هر ریال پاداش، {to_rial(abs(total_eva / (total_cost + 1e-9)) * 1)} ارزش "
            f"{'خلق' if total_eva > 0 else 'تخریب'} شده.\n"
            f"{'✅ سرمایه‌گذاری در پاداش بازدهی مثبت دارد.' if final_roi > 1 else '⚠️ بازنگری در ساختار پاداش ضروری است.'}"
        )

    @staticmethod
    def total_vol(data):
        start = data[0] if len(data) else 0
        end = data[-1] if len(data) else 0
        growth = (end - start) / (abs(start) + 1e-9) * 100
        trend = _FarsiInterpreter._trend(data)
        return (
            f"مانده ابتدا: {to_rial(start)} → انتها: {to_rial(end)} | رشد: {growth:.1f}٪ | روند: {trend}\n"
            f"{'✅ تراز کل شعبه رشد یافته.' if growth > 0 else '🔴 کاهش تراز — عملکرد زیر انتظار.'}"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER: embed text box below an axes
# ══════════════════════════════════════════════════════════════════════════════
def _text_box(ax, text, y_offset=-0.28):
    """Render Farsi interpretation box below *ax*."""
    ax.text(
        0.5, y_offset, farsi_text(text),
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9, color="#2c3e50",
        bbox=dict(
            facecolor="#f8f9fa", edgecolor="#dee2e6",
            boxstyle="round,pad=0.6", alpha=0.95
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER: build insights HTML block (RTL Farsi) for Streamlit sidebar/expander
# ══════════════════════════════════════════════════════════════════════════════
def _insight_html(title, paragraphs, color="#1a5276"):
    """
    Parameters
    ----------
    title : str           — section title (Farsi)
    paragraphs : list     — list of (label, text, badge_color) tuples
    color : str           — title colour

    Returns
    -------
    str — HTML block with direction:rtl
    """
    rows = ""
    for label, txt, badge in paragraphs:
        rows += (
            f"<div style='margin:6px 0;padding:8px 12px;background:#f8f9fa;"
            f"border-right:4px solid {badge};border-radius:6px;'>"
            f"<b style='color:{badge};'>{label}</b><br/>"
            f"<span style='color:#2c3e50;font-size:13px;'>{txt}</span></div>"
        )
    return (
        f"<div style='direction:rtl;text-align:right;font-family:Tahoma,sans-serif;"
        f"background:white;padding:16px;border-radius:12px;"
        f"box-shadow:0 2px 8px rgba(0,0,0,0.06);margin:8px 0;'>"
        f"<h3 style='color:{color};border-bottom:2px solid {color};"
        f"padding-bottom:8px;'>{title}</h3>{rows}</div>"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZER CLASS
# ══════════════════════════════════════════════════════════════════════════════
class Visualizer:

    # reference to interpreter (allows external access if needed)
    interp = _FarsiInterpreter

    # ──────────────────────────────────────────────────────────────────────
    #  1. LEGACY 11-SUBPLOT MICRO CHART  (backward-compatible)
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def plot_micro_results(res, cfg, prev_res=None):
        """
        11 operational subplots — identical layout to original, now with
        full _FarsiInterpreter text boxes restored.

        Returns (fig, insights_html).
        """
        I = _FarsiInterpreter
        fig = plt.figure(figsize=(17, 36))
        gs = gridspec.GridSpec(6, 2, hspace=0.85, wspace=0.32)

        def _p(ax, d, title, color, prev=None, interp_text=""):
            d = np.asarray(d, dtype=float)
            if prev is not None:
                prev = np.asarray(prev, dtype=float)
                ml = min(len(d), len(prev))
                ax.plot(range(ml), prev[:ml], color="gray", ls="--",
                        alpha=0.4, lw=1.2, label=farsi_text("سناریوی قبل"))
            ax.plot(d, color=color, linewidth=2, label=farsi_text("سناریوی جاری"))
            ax.set_title(farsi_text(title), weight="bold", fontsize=12, pad=15)
            ax.grid(True, ls=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize="small")
            if interp_text:
                _text_box(ax, interp_text)

        # Row 0
        _p(plt.subplot(gs[0, 0]), res["mizan"], "1. رشد منابع طرح", "#1f77b4",
           prev_res["mizan"] if prev_res else None,
           I.mizan(res["mizan"]))

        _p(plt.subplot(gs[0, 1]), res["portfolio_cof"], "2. هزینه تمام‌شده پول (٪)", "red",
           prev_res["portfolio_cof"] if prev_res else None,
           I.portfolio_cof(res["portfolio_cof"]))

        # Row 1
        _p(plt.subplot(gs[1, 0]), res["motivation"], "3. انگیزه", "purple",
           prev_res["motivation"] if prev_res else None,
           I.motivation(res["motivation"]))

        cum_cost = np.cumsum(res["weekly_cost"])
        prev_cum = np.cumsum(prev_res["weekly_cost"]) if prev_res else None
        _p(plt.subplot(gs[1, 1]), cum_cost, "4. پاداش تجمعی", "#d4ac0d",
           prev_cum,
           I.cumulative_reward(cum_cost))

        # Row 2
        _p(plt.subplot(gs[2, 0]), res["lsi"], "5. شاخص تنش نقدینگی", "orange",
           prev_res["lsi"] if prev_res else None,
           I.lsi(res["lsi"]))

        _p(plt.subplot(gs[2, 1]), res["inflow_cannibal"], "6. کانیبالیزیشن هفتگی", "brown",
           prev_res["inflow_cannibal"] if prev_res else None,
           I.cannibal(res["inflow_cannibal"]))

        # Row 3 — dual-line flow chart
        ax7 = plt.subplot(gs[3, 0])
        inflow = np.asarray(res["inflow_organic"], dtype=float)
        outflow = np.asarray(res["outflow"], dtype=float)
        ax7.plot(inflow, color="green", lw=2, label=farsi_text("ورودی ارگانیک"))
        ax7.plot(outflow, color="red", lw=2, label=farsi_text("خروجی/ریزش"))
        ax7.fill_between(range(len(inflow)), inflow, outflow,
                         where=(inflow >= outflow), color="green", alpha=0.08)
        ax7.fill_between(range(len(inflow)), inflow, outflow,
                         where=(inflow < outflow), color="red", alpha=0.08)
        ax7.set_title(farsi_text("7. جریان ورودی/خروجی"), weight="bold", fontsize=12)
        ax7.legend(fontsize="small")
        ax7.grid(True, ls=":", alpha=0.5)
        _text_box(ax7, I.flow(inflow, outflow))

        # EVA cumulative
        cum_eva = np.cumsum(res["eva"])
        prev_cum_eva = np.cumsum(prev_res["eva"]) if prev_res else None
        _p(plt.subplot(gs[3, 1]), cum_eva, "8. ارزش افزوده تجمعی (EVA)", "green",
           prev_cum_eva,
           I.eva(res["eva"]))

        # Row 4
        _p(plt.subplot(gs[4, 0]), res["burnout"], "9. فرسودگی شغلی", "teal",
           prev_res["burnout"] if prev_res else None,
           I.burnout(res["burnout"]))

        # ROI
        roi = np.divide(cum_eva, cum_cost + 1e-9)
        prev_roi = (np.divide(np.cumsum(prev_res["eva"]),
                              np.cumsum(prev_res["weekly_cost"]) + 1e-9)
                    if prev_res else None)
        _p(plt.subplot(gs[4, 1]), roi, "10. بازگشت سرمایه پاداش (ROI)", "navy",
           prev_roi,
           I.roi(roi, res["eva"], res["weekly_cost"]))

        # Row 5 — full-width total volume
        ax11 = plt.subplot(gs[5, :])
        vol = np.asarray(res["total_vol"], dtype=float)
        ax11.fill_between(range(len(vol)), vol, color="indigo", alpha=0.08)
        ax11.plot(vol, color="indigo", lw=3)
        ax11.set_title(farsi_text("11. تراز کل منابع شعبه در طول دوره"),
                       weight="bold", fontsize=14)
        ax11.set_ylabel(farsi_text(f"مبلغ ({CONSTS.UNIT_LABEL})"))
        ax11.grid(True, alpha=0.3)
        _text_box(ax11, I.total_vol(vol), y_offset=-0.18)

        fig.tight_layout(rect=[0, 0.02, 1, 0.98])

        # ── Build HTML insights summary ──
        insights = _insight_html("📊 خلاصه تفسیر شبیه‌سازی خُرد", [
            ("منابع طرح", I.mizan(res["mizan"]), "#1f77b4"),
            ("انگیزه", I.motivation(res["motivation"]), "#8e44ad"),
            ("ارزش افزوده", I.eva(res["eva"]), "#27ae60"),
            ("فرسودگی", I.burnout(res["burnout"]), "#16a085"),
            ("نقدینگی", I.lsi(res["lsi"]), "#e67e22"),
        ])

        return fig, insights

    # ──────────────────────────────────────────────────────────────────────
    #  2. BEHAVIORAL DYNAMICS (STAGE 3 — retained)
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def plot_behavioral_dynamics(res, cfg):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(farsi_text("دینامیک رفتاری نیروی انسانی"), fontsize=15, weight="bold")
        I = _FarsiInterpreter
        weeks = np.arange(len(res["motivation"]))

        # motivation vs burnout
        ax = axes[0, 0]
        ax.plot(weeks, res["motivation"], color="purple", lw=2, label=farsi_text("انگیزه"))
        ax.plot(weeks, res["burnout"], color="teal", lw=2, label=farsi_text("فرسودگی"))
        ax.fill_between(weeks, res["motivation"], res["burnout"], alpha=0.1, color="purple")
        ax.set_title(farsi_text("انگیزه در برابر فرسودگی"))
        ax.legend(fontsize="small"); ax.grid(True, ls=":", alpha=0.5)
        _text_box(ax, I.motivation(res["motivation"]))

        # effort proxy
        ax = axes[0, 1]
        effort = np.asarray(res.get("effort", res["motivation"] / 100.0), dtype=float)
        ax.plot(weeks, effort, color="#2980b9", lw=2)
        ax.set_title(farsi_text("ضریب تلاش مؤثر"))
        ax.grid(True, ls=":", alpha=0.5)
        avg_e = float(np.mean(effort))
        _text_box(ax, f"میانگین تلاش: {avg_e:.2f} | {'✅ بهره‌وری مناسب' if avg_e > 0.6 else '⚠️ بهره‌وری پایین'}")

        # expected vs actual reward
        ax = axes[1, 0]
        payout = np.asarray(res["payout_cash"], dtype=float) + np.asarray(res["payout_escrow_released"], dtype=float)
        expected = np.asarray(res.get("expected_reward", payout * 1.1), dtype=float)
        ax.plot(weeks, expected, color="gold", lw=2, ls="--", label=farsi_text("انتظار"))
        ax.plot(weeks, payout, color="green", lw=2, label=farsi_text("واقعی"))
        ax.set_title(farsi_text("پاداش انتظاری vs واقعی"))
        ax.legend(fontsize="small"); ax.grid(True, ls=":", alpha=0.5)
        gap = float(np.mean(expected - payout))
        _text_box(ax, f"شکاف میانگین: {to_rial(gap)} | {'⚠️ ناامیدی تجمعی' if gap > 0 else '✅ پاداش فراتر از انتظار'}")

        # motivation heatmap (monthly)
        ax = axes[1, 1]
        mot = np.asarray(res["motivation"], dtype=float)
        n_months = max(1, len(mot) // 4)
        monthly = [float(np.mean(mot[i*4:(i+1)*4])) for i in range(n_months)]
        colors = ["#e74c3c" if m < 40 else "#f39c12" if m < 70 else "#27ae60" for m in monthly]
        ax.bar(range(n_months), monthly, color=colors, edgecolor="white", lw=0.5)
        ax.set_title(farsi_text("میانگین انگیزه ماهانه"))
        ax.set_xlabel(farsi_text("ماه"))
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        bad_months = sum(1 for m in monthly if m < 40)
        _text_box(ax, f"ماه‌های بحرانی (زیر ۴۰٪): {bad_months} از {n_months}")

        fig.tight_layout(rect=[0, 0.02, 1, 0.95])

        insights = _insight_html("🧠 تحلیل رفتاری", [
            ("انگیزه", I.motivation(res["motivation"]), "#8e44ad"),
            ("فرسودگی", I.burnout(res["burnout"]), "#16a085"),
            ("تلاش", f"میانگین ضریب تلاش: {avg_e:.2f}", "#2980b9"),
        ])
        return fig, insights

    # ──────────────────────────────────────────────────────────────────────
    #  3. FINANCIAL PERFORMANCE (STAGE 3 — retained)
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def plot_financial_performance(res, cfg):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(farsi_text("عملکرد مالی طرح"), fontsize=15, weight="bold")
        I = _FarsiInterpreter
        weeks = np.arange(len(res["eva"]))

        # EVA waterfall (approximate as bar)
        ax = axes[0, 0]
        eva = np.asarray(res["eva"], dtype=float)
        colors_eva = ["#27ae60" if v > 0 else "#e74c3c" for v in eva]
        ax.bar(weeks, eva, color=colors_eva, width=1.0, edgecolor="none")
        ax.set_title(farsi_text("EVA هفتگی (آبشاری)"))
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        _text_box(ax, I.eva(eva))

        # cumulative EVA
        ax = axes[0, 1]
        cum = np.cumsum(eva)
        ax.plot(cum, color="green", lw=3)
        ax.fill_between(range(len(cum)), cum, alpha=0.08, color="green")
        ax.set_title(farsi_text("EVA تجمعی"))
        ax.grid(True, ls=":", alpha=0.5)
        _text_box(ax, I.eva(eva))

        # cost vs value
        ax = axes[1, 0]
        cost = np.asarray(res["weekly_cost"], dtype=float)
        ax.plot(np.cumsum(cost), color="gold", lw=2, label=farsi_text("هزینه تجمعی"))
        ax.plot(np.cumsum(eva), color="green", lw=2, label=farsi_text("ارزش تجمعی"))
        ax.set_title(farsi_text("هزینه در برابر ارزش"))
        ax.legend(fontsize="small")
        ax.grid(True, ls=":", alpha=0.5)
        _text_box(ax, I.roi(np.divide(np.cumsum(eva), np.cumsum(cost)+1e-9), eva, cost))

        # cost of funds
        ax = axes[1, 1]
        cof = np.asarray(res["portfolio_cof"], dtype=float)
        ax.plot(cof, color="red", lw=2)
        ax.set_title(farsi_text("روند هزینه پول"))
        ax.grid(True, ls=":", alpha=0.5)
        _text_box(ax, I.portfolio_cof(cof))

        fig.tight_layout(rect=[0,0.02,1,0.95])

        insights = _insight_html("💰 تحلیل مالی",[
            ("EVA", I.eva(eva), "#27ae60"),
            ("ROI", I.roi(np.divide(np.cumsum(eva), np.cumsum(cost)+1e-9), eva, cost), "#1f77b4"),
            ("CoF", I.portfolio_cof(cof), "#e74c3c")
        ])

        return fig, insights


    # ══════════════════════════════════════════════════════════════════════
    # EXECUTIVE CHART 1
    # WAR ROOM SYSTEM DASHBOARD
    # ══════════════════════════════════════════════════════════════════════
    @staticmethod
    def plot_executive_war_room(res, cfg, metrics):

        fig, axes = plt.subplots(2,2, figsize=(14,10))
        fig.suptitle(farsi_text("War Room — وضعیت لحظه‌ای طرح"), fontsize=16, weight="bold")

        # KPI gauges
        kpis = {
            "EVA": metrics.get("total_eva",0),
            "ROI": metrics.get("roi_final",0),
            "Growth %": metrics.get("growth_pct",0),
            "BHI": metrics.get("behavioral_health_index",0)
        }

        for ax,(k,v) in zip(axes.flatten(), kpis.items()):
            ax.axis("off")
            color = "#27ae60" if v>0 else "#e74c3c"
            ax.text(0.5,0.6,str(round(v,2)),
                    fontsize=36,ha="center",color=color,weight="bold")
            ax.text(0.5,0.35,farsi_text(k),
                    fontsize=14,ha="center")

        eva = metrics.get("total_eva",0)
        roi = metrics.get("roi_final",0)

        insights = _insight_html("🎯 War Room Summary",[
            ("EVA کل", f"خلق ارزش برابر {to_rial(eva)} بوده است.", "#27ae60"),
            ("ROI نهایی", f"بازگشت سرمایه پاداش {roi:.2f} برابر.", "#1f77b4"),
            ("رشد منابع", f"{metrics.get('growth_pct',0):.1f}٪ افزایش منابع.", "#8e44ad"),
            ("سلامت رفتاری", f"BHI = {metrics.get('behavioral_health_index',0):.2f}", "#16a085")
        ])

        fig.tight_layout(rect=[0,0.03,1,0.92])
        return fig, insights


    # ══════════════════════════════════════════════════════════════════════
    # EXECUTIVE CHART 2
    # REWARD EFFICIENCY FRONTIER
    # ══════════════════════════════════════════════════════════════════════
    @staticmethod
    def plot_reward_efficiency_frontier(res, cfg):

        fig, ax = plt.subplots(figsize=(10,7))

        eva = np.cumsum(res["eva"])
        cost = np.cumsum(res["weekly_cost"])

        roi = eva/(cost+1e-9)

        ax.scatter(cost, eva, c=roi, cmap="viridis", s=70)
        ax.plot(cost, eva, alpha=0.3)

        ax.set_xlabel(farsi_text("هزینه پاداش"))
        ax.set_ylabel(farsi_text("ارزش اقتصادی (EVA)"))
        ax.set_title(farsi_text("Reward Efficiency Frontier"))

        ax.grid(True, ls=":")

        final_roi = roi[-1]

        insights = _insight_html("📈 کارایی سیستم پاداش",[
            ("ROI نهایی", f"{final_roi:.2f} برابر بازگشت.", "#1f77b4"),
            ("هزینه کل", to_rial(cost[-1]), "#f39c12"),
            ("ارزش خلق‌شده", to_rial(eva[-1]), "#27ae60")
        ])

        return fig, insights


    # ══════════════════════════════════════════════════════════════════════
    # EXECUTIVE CHART 3
    # ORGANIZATIONAL HEALTH RADAR
    # ══════════════════════════════════════════════════════════════════════
    @staticmethod
    def plot_branch_health_radar(res, cfg, metrics):

        labels = [
            "Motivation",
            "Burnout",
            "ROI",
            "Liquidity",
            "Growth"
        ]

        motivation = np.mean(res["motivation"])/100
        burnout = 1 - np.mean(res["burnout"])/100
        roi = metrics.get("roi_final",0)/2
        liquidity = 1 - np.mean(res["lsi"])
        growth = metrics.get("growth_pct",0)/100

        values = [motivation,burnout,roi,liquidity,growth]

        angles = np.linspace(0,2*np.pi,len(labels),endpoint=False)
        values = np.concatenate((values,[values[0]]))
        angles = np.concatenate((angles,[angles[0]]))

        fig = plt.figure(figsize=(8,8))
        ax = plt.subplot(111, polar=True)

        ax.plot(angles, values, linewidth=2)
        ax.fill(angles, values, alpha=0.25)

        ax.set_thetagrids(angles[:-1]*180/np.pi, labels)

        ax.set_title(farsi_text("شاخص سلامت سازمانی شعبه"), pad=20)

        score = np.mean(values)

        insights = _insight_html("🧭 سلامت سازمانی",[
            ("امتیاز کل", f"{score:.2f} از 1", "#2980b9"),
            ("انگیزه", f"{motivation:.2f}", "#8e44ad"),
            ("فرسودگی", f"{burnout:.2f}", "#16a085"),
            ("نقدینگی", f"{liquidity:.2f}", "#e67e22")
        ])

        return fig, insights




# Compatibility alias
VisualizationEngine = Visualizer
