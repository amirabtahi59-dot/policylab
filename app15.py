
from __future__ import annotations

import logging
import html as html_lib
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import differential_evolution

from analytics import AnalyticsEngine
from config import CONSTS, SimulationConfig, to_rial
from data_generator import BranchDataSpec, generate_branch_dataframe
from macro_engine import BranchProfile, MacroEngine
from micro_engine import MicroEngine, to_flat_arrays
from policy_lab_ui import (
    BASE_META,
    KPI_HELP,
    OP_META,
    PALETTE,
    PARAM_HELP,
    POLICY_META,
    QUAL_META,
    apply_qualitative_levers_to_state,
    build_branch_performance_df,
    build_config,
    compute_kpis,
    ensure_session_state,
    inject_shell_css,
    list_saved_scenarios,
    load_saved_scenario,
    make_compare_figure,
    make_gauge_figure,
    make_iran_branch_map,
    make_metric_figure,
    monthly_average_motivation,
    format_lab_metric_value,
    render_branch_detail_panel,
    render_lab_badge_row,
    render_focus_metric_cards,
    qualitative_level_label,
    qualitative_lever_subtitle,
    qualitative_preview_lines,
    render_debug_table,
    render_interpretation_panel,
    render_plotly_with_selection,
    render_section_header,
    render_top_strip,
    rows_to_df,
    sanitize_scenario_name,
    save_current_scenario,
    scenario_kpi_strip,
    set_scenario_base_snapshot,
    update_chart_context,
    render_policy_context_strip,
    render_helper_cards,
    render_level_compare_cards,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Policy Lab انگیزشی بانک ملت",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TAB_NAMES = [
    "Executive Overview",
    "Financial Performance",
    "Behavioral Dynamics",
    "Liquidity & Risk",
    "Branch Diagnostics",
    "Scenario Operations",
    "Data & Debug",
]

QUAL_WIDGET_KEYS = {key: f"{key}_qual_widget" for key in QUAL_META}
NUMERIC_WIDGET_KEYS = {
    "casa_ratio": "casa_ratio_slider",
    "initial_motivation": "initial_motivation_slider",
    "regional_difficulty": "regional_difficulty_slider",
    "total_target": "total_target_input",
    "reward_unit_value": "reward_unit_value_input",
    "max_total_budget": "max_total_budget_input",
    "exogenous_inflow_rate": "exogenous_inflow_rate_input",
    "reward_alpha": "reward_alpha_input",
    "reward_midpoint": "reward_midpoint_input",
    "cannibal_sensitivity": "cannibal_sensitivity_input",
    "retention_period_weeks": "retention_period_weeks_input",
    "motivation_decay_rate": "motivation_decay_rate_input",
    "burnout_recovery_rate": "burnout_recovery_rate_input",
    "escrow_rate": "escrow_rate_input",
    "attraction_block_size": "attraction_block_size_input",
    "base_churn_rate": "base_churn_rate_input",
    "concentration_penalty_thresh": "concentration_penalty_thresh_input",
}
BOOL_WIDGET_KEYS = {
    "use_profit_gate": "use_profit_gate_check",
    "use_growth_gate": "use_growth_gate_check",
    "use_target_gate": "use_target_gate_check",
    "enable_liquidity_override": "enable_liquidity_override_check",
}


TRACE_PARAM_KEYS = [
    "reward_unit_value",
    "max_total_budget",
    "reward_alpha",
    "reward_midpoint",
    "exogenous_inflow_rate",
    "attraction_block_size",
    "base_churn_rate",
    "casa_ratio",
    "initial_motivation",
    "motivation_decay_rate",
    "burnout_recovery_rate",
    "cannibal_sensitivity",
    "concentration_penalty_thresh",
    "retention_period_weeks",
]
TRACE_SIGNAL_COLUMNS = [
    "week",
    "reward_signal_intensity",
    "reward_ratio",
    "expected_reward",
    "expected_reward_amount",
    "actual_reward_ratio",
    "reward_final",
    "payout_total",
    "weekly_cost",
    "motivation",
    "burnout",
    "pressure",
    "lsi",
    "inflow_total",
    "inflow_cannibal",
]
REWARD_LEVEL_LABELS = {1: "حداقلی", 2: "محتاط", 3: "متعادل", 4: "انگیزشی", 5: "پرقدرت"}

LEVER_ORDER = [
    "growth_intensity",
    "reward_intensity",
    "liquidity_conservatism",
    "target_execution_pressure",
    "growth_quality",
    "human_support",
]

SINGLE_LEVER_LAB_CONFIG: Dict[str, Dict[str, Any]] = {
    "reward_intensity": {
        "caption": "Single-Lever Lab | Reward Intensity",
        "title": "آزمایشگاه تک‌اهرم | شدت پاداش",
        "intro": "مقایسه ساختاری سطح‌های پاداش برای سنجش trade-off بین هزینه سیاست، رشد، انگیزش، فرسودگی، و تنش نقدینگی.",
        "cards_metrics": [("total_policy_cost", "هزینه کل"), ("cumulative_eva", "EVA"), ("final_total_vol", "مانده نهایی"), ("avg_motivation", "انگیزه میانگین"), ("final_burnout", "فرسودگی پایانی"), ("peak_lsi", "پیک LSI")],
        "badge_specs": [
            {"label": "هزینه نسبت به مبنا", "key": "total_policy_cost", "kind": "pct", "up": "red", "down": "teal"},
            {"label": "EVA نسبت به مبنا", "key": "cumulative_eva", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "مانده نسبت به مبنا", "key": "final_total_vol", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "LSI نسبت به مبنا", "key": "peak_lsi", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "فرسودگی نسبت به مبنا", "key": "final_burnout", "kind": "delta", "up": "red", "down": "teal"},
        ],
        "frontier": {"x": "policy_cost_bn", "y": "eva_tn", "x_label": "هزینه کل پاداش (میلیارد ریال)", "y_label": "EVA تجمعی (هزار میلیارد ریال)", "title": "مرز هزینه پاداش در برابر EVA", "color": "peak_lsi"},
        "line_charts": [("motivation", "مسیر انگیزش در سه سطح مرجع", "امتیاز انگیزش", 1.0), ("burnout", "مسیر فرسودگی در سه سطح مرجع", "امتیاز فرسودگی", 1.0), ("inflow_total", "ورودی کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("cumulative_reward", "پاداش تجمعی در سه سطح مرجع", "میلیارد ریال", 1e9), ("lsi", "LSI در سه سطح مرجع", "شاخص LSI", 1.0), ("reward_signal_intensity", "شدت سیگنال پاداش در سه سطح مرجع", "شدت سیگنال", 1.0)],
        "table_metrics": [("label", "سطح"), ("total_policy_cost", "هزینه کل"), ("cumulative_eva", "EVA"), ("final_total_vol", "مانده نهایی"), ("avg_motivation", "انگیزه میانگین"), ("final_burnout", "فرسودگی پایانی"), ("peak_lsi", "پیک LSI")],
    },
    "growth_intensity": {
        "caption": "Single-Lever Lab | Growth Intensity",
        "title": "آزمایشگاه تک‌اهرم | شدت رشد",
        "intro": "تحلیل اثر شدت رشد بر جذب برون‌زا، رشد مانده، اصالت ورودی، و فشار جانبی بر LSI و کانیبالیزیشن.",
        "cards_metrics": [("final_inflow", "ورودی پایانی"), ("final_organic", "ورودی ارگانیک"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("cannibal_share_pct", "سهم کانیبالیزیشن"), ("peak_lsi", "پیک LSI")],
        "badge_specs": [
            {"label": "ورودی نسبت به مبنا", "key": "final_inflow", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "مانده نسبت به مبنا", "key": "final_total_vol", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "EVA نسبت به مبنا", "key": "cumulative_eva", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "کانیبالیزیشن نسبت به مبنا", "key": "cannibal_share_pct", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "LSI نسبت به مبنا", "key": "peak_lsi", "kind": "delta", "up": "red", "down": "teal"},
        ],
        "frontier": {"x": "final_inflow_bn", "y": "eva_tn", "x_label": "ورودی پایانی (میلیارد ریال)", "y_label": "EVA تجمعی (هزار میلیارد ریال)", "title": "ورودی پایانی در برابر EVA", "color": "peak_lsi"},
        "line_charts": [("inflow_organic", "جذب ارگانیک در سه سطح مرجع", "میلیارد ریال", 1e9), ("inflow_total", "ورودی کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("total_vol", "مانده کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("cumulative_eva", "EVA تجمعی در سه سطح مرجع", "هزار میلیارد ریال", 1e12), ("inflow_cannibal", "کانیبالیزیشن در سه سطح مرجع", "میلیارد ریال", 1e9), ("lsi", "LSI در سه سطح مرجع", "شاخص LSI", 1.0)],
        "table_metrics": [("label", "سطح"), ("final_inflow", "ورودی پایانی"), ("final_organic", "ورودی ارگانیک"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("cannibal_share_pct", "سهم کانیبالیزیشن"), ("peak_lsi", "پیک LSI")],
    },
    "liquidity_conservatism": {
        "caption": "Single-Lever Lab | Liquidity Conservatism",
        "title": "آزمایشگاه تک‌اهرم | محافظه‌کاری نقدینگی",
        "intro": "تحلیل تعادل رشد و صیانت از نقدینگی از مسیر CASA، LSI، هزینه منابع، و مانده نهایی.",
        "cards_metrics": [("final_casa_ratio", "سهم CASA پایانی"), ("peak_lsi", "پیک LSI"), ("avg_cof", "CoF میانگین"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("total_policy_cost", "هزینه کل")],
        "badge_specs": [
            {"label": "سهم CASA نسبت به مبنا", "key": "final_casa_ratio", "kind": "delta", "up": "teal", "down": "amber"},
            {"label": "LSI نسبت به مبنا", "key": "peak_lsi", "kind": "delta", "up": "teal", "down": "red", "invert": True},
            {"label": "CoF نسبت به مبنا", "key": "avg_cof", "kind": "delta", "up": "amber", "down": "teal", "invert": True},
            {"label": "مانده نسبت به مبنا", "key": "final_total_vol", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "EVA نسبت به مبنا", "key": "cumulative_eva", "kind": "pct", "up": "teal", "down": "amber"},
        ],
        "frontier": {"x": "peak_lsi", "y": "eva_tn", "x_label": "پیک LSI", "y_label": "EVA تجمعی (هزار میلیارد ریال)", "title": "LSI در برابر EVA", "color": "avg_cof"},
        "line_charts": [("casa_ratio_series", "سهم CASA در سه سطح مرجع", "نسبت CASA", 1.0), ("lsi", "LSI در سه سطح مرجع", "شاخص LSI", 1.0), ("portfolio_cof", "هزینه تجهیز در سه سطح مرجع", "درصد", 1.0), ("total_vol", "مانده کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("cumulative_eva", "EVA تجمعی در سه سطح مرجع", "هزار میلیارد ریال", 1e12), ("weekly_cost", "هزینه هفتگی سیاست در سه سطح مرجع", "میلیارد ریال", 1e9)],
        "table_metrics": [("label", "سطح"), ("final_casa_ratio", "سهم CASA پایانی"), ("peak_lsi", "پیک LSI"), ("avg_cof", "CoF میانگین"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("total_policy_cost", "هزینه کل")],
    },
    "target_execution_pressure": {
        "caption": "Single-Lever Lab | Target & Execution Pressure",
        "title": "آزمایشگاه تک‌اهرم | فشار هدف و اجرا",
        "intro": "تحلیل trade-off میان فشار تحقق هدف، رشد کوتاه‌مدت، فرسودگی، و افت پایداری رفتاری شعب.",
        "cards_metrics": [("avg_pressure", "فشار میانگین"), ("final_burnout", "فرسودگی پایانی"), ("avg_effort", "تلاش میانگین"), ("avg_motivation", "انگیزه میانگین"), ("final_total_vol", "مانده نهایی"), ("avg_churn", "ریزش میانگین")],
        "badge_specs": [
            {"label": "فشار نسبت به مبنا", "key": "avg_pressure", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "فرسودگی نسبت به مبنا", "key": "final_burnout", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "انگیزه نسبت به مبنا", "key": "avg_motivation", "kind": "delta", "up": "teal", "down": "amber"},
            {"label": "مانده نسبت به مبنا", "key": "final_total_vol", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "ریزش نسبت به مبنا", "key": "avg_churn", "kind": "delta", "up": "red", "down": "teal"},
        ],
        "frontier": {"x": "final_burnout", "y": "final_total_vol_bn", "x_label": "فرسودگی پایانی", "y_label": "مانده نهایی (میلیارد ریال)", "title": "فرسودگی در برابر مانده نهایی", "color": "avg_pressure"},
        "line_charts": [("pressure", "فشار در سه سطح مرجع", "امتیاز فشار", 1.0), ("burnout", "فرسودگی در سه سطح مرجع", "امتیاز فرسودگی", 1.0), ("motivation", "انگیزش در سه سطح مرجع", "امتیاز انگیزش", 1.0), ("effort", "ضریب تلاش در سه سطح مرجع", "ضریب تلاش", 1.0), ("churn_rate", "نرخ ریزش در سه سطح مرجع", "نرخ ریزش", 1.0), ("total_vol", "مانده کل در سه سطح مرجع", "میلیارد ریال", 1e9)],
        "table_metrics": [("label", "سطح"), ("avg_pressure", "فشار میانگین"), ("final_burnout", "فرسودگی پایانی"), ("avg_effort", "تلاش میانگین"), ("avg_motivation", "انگیزه میانگین"), ("final_total_vol", "مانده نهایی"), ("avg_churn", "ریزش میانگین")],
    },
    "growth_quality": {
        "caption": "Single-Lever Lab | Growth Quality",
        "title": "آزمایشگاه تک‌اهرم | کیفیت رشد",
        "intro": "تحلیل کیفیت رشد از منظر سهم کانیبالیزیشن، سهم جذب ارگانیک، مانده نهایی، و هزینه‌های جانبی رشد کم‌کیفیت.",
        "cards_metrics": [("organic_share_pct", "سهم ارگانیک"), ("cannibal_share_pct", "سهم کانیبالیزیشن"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("peak_lsi", "پیک LSI"), ("avg_churn", "ریزش میانگین")],
        "badge_specs": [
            {"label": "سهم ارگانیک نسبت به مبنا", "key": "organic_share_pct", "kind": "delta", "up": "teal", "down": "amber"},
            {"label": "سهم کانیبالیزیشن نسبت به مبنا", "key": "cannibal_share_pct", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "مانده نسبت به مبنا", "key": "final_total_vol", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "EVA نسبت به مبنا", "key": "cumulative_eva", "kind": "pct", "up": "teal", "down": "amber"},
            {"label": "LSI نسبت به مبنا", "key": "peak_lsi", "kind": "delta", "up": "red", "down": "teal"},
        ],
        "frontier": {"x": "cannibal_share_pct", "y": "eva_tn", "x_label": "سهم کانیبالیزیشن (%)", "y_label": "EVA تجمعی (هزار میلیارد ریال)", "title": "سهم کانیبالیزیشن در برابر EVA", "color": "peak_lsi"},
        "line_charts": [("organic_share_pct", "سهم جذب ارگانیک در سه سطح مرجع", "درصد", 1.0), ("cannibal_share_pct", "سهم کانیبالیزیشن در سه سطح مرجع", "درصد", 1.0), ("inflow_cannibal", "حجم کانیبالیزیشن در سه سطح مرجع", "میلیارد ریال", 1e9), ("inflow_organic", "حجم جذب ارگانیک در سه سطح مرجع", "میلیارد ریال", 1e9), ("total_vol", "مانده کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("cumulative_eva", "EVA تجمعی در سه سطح مرجع", "هزار میلیارد ریال", 1e12)],
        "table_metrics": [("label", "سطح"), ("organic_share_pct", "سهم ارگانیک"), ("cannibal_share_pct", "سهم کانیبالیزیشن"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA"), ("peak_lsi", "پیک LSI"), ("avg_churn", "ریزش میانگین")],
    },
    "human_support": {
        "caption": "Single-Lever Lab | Human Support",
        "title": "آزمایشگاه تک‌اهرم | حمایت انسانی شعب",
        "intro": "تحلیل اثر حمایت انسانی بر ترمیم انگیزش، مهار فرسودگی، پایداری effort، و حفظ رشد بدون فرسایش رفتاری.",
        "cards_metrics": [("avg_motivation", "انگیزه میانگین"), ("final_burnout", "فرسودگی پایانی"), ("avg_effort", "تلاش میانگین"), ("avg_churn", "ریزش میانگین"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA")],
        "badge_specs": [
            {"label": "انگیزه نسبت به مبنا", "key": "avg_motivation", "kind": "delta", "up": "teal", "down": "amber"},
            {"label": "فرسودگی نسبت به مبنا", "key": "final_burnout", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "تلاش نسبت به مبنا", "key": "avg_effort", "kind": "delta", "up": "teal", "down": "amber"},
            {"label": "ریزش نسبت به مبنا", "key": "avg_churn", "kind": "delta", "up": "red", "down": "teal"},
            {"label": "EVA نسبت به مبنا", "key": "cumulative_eva", "kind": "pct", "up": "teal", "down": "amber"},
        ],
        "frontier": {"x": "final_burnout", "y": "avg_motivation", "x_label": "فرسودگی پایانی", "y_label": "انگیزه میانگین", "title": "فرسودگی در برابر انگیزش", "color": "final_total_vol_bn"},
        "line_charts": [("motivation", "انگیزش در سه سطح مرجع", "امتیاز انگیزش", 1.0), ("burnout", "فرسودگی در سه سطح مرجع", "امتیاز فرسودگی", 1.0), ("effort", "ضریب تلاش در سه سطح مرجع", "ضریب تلاش", 1.0), ("churn_rate", "نرخ ریزش در سه سطح مرجع", "نرخ ریزش", 1.0), ("total_vol", "مانده کل در سه سطح مرجع", "میلیارد ریال", 1e9), ("cumulative_eva", "EVA تجمعی در سه سطح مرجع", "هزار میلیارد ریال", 1e12)],
        "table_metrics": [("label", "سطح"), ("avg_motivation", "انگیزه میانگین"), ("final_burnout", "فرسودگی پایانی"), ("avg_effort", "تلاش میانگین"), ("avg_churn", "ریزش میانگین"), ("final_total_vol", "مانده نهایی"), ("cumulative_eva", "EVA")],
    },
}


def _active_lever_key() -> str:
    lever = str(st.session_state.get("active_lever_lab", "reward_intensity"))
    if lever not in QUAL_META:
        lever = "reward_intensity"
    st.session_state["active_lever_lab"] = lever
    return lever


def _current_scenario_name() -> str:
    raw = st.session_state.get("scenario_label_input", st.session_state.get("scenario_label", "scenario"))
    name = str(raw).strip() or str(st.session_state.get("scenario_label", "scenario")).strip() or "scenario"
    st.session_state["scenario_label"] = name
    return name


def _sync_scenario_form_state(force: bool = False) -> None:
    base_snapshot = st.session_state.get("qualitative_base_snapshot")
    if not isinstance(base_snapshot, dict):
        base_snapshot = set_scenario_base_snapshot(st.session_state)
    for key, widget_key in QUAL_WIDGET_KEYS.items():
        if force or widget_key not in st.session_state:
            st.session_state[widget_key] = int(st.session_state.get(key, QUAL_META[key][1]))
    for key, widget_key in NUMERIC_WIDGET_KEYS.items():
        default = base_snapshot.get(
            key,
            st.session_state.get(key, BASE_META.get(key, POLICY_META.get(key, OP_META.get(key, (None, 0))))[1]),
        )
        if force or widget_key not in st.session_state:
            st.session_state[widget_key] = default
    for key, widget_key in BOOL_WIDGET_KEYS.items():
        default = bool(base_snapshot.get(key, st.session_state.get(key, False)))
        if force or widget_key not in st.session_state:
            st.session_state[widget_key] = default
    if force or not st.session_state.get("scenario_label_input"):
        st.session_state["scenario_label_input"] = st.session_state.get("scenario_label", "سناریوی فعال متعادل")


def _collect_base_snapshot_from_widgets() -> Dict[str, Any]:
    base_snapshot = dict(st.session_state.get("qualitative_base_snapshot") or {})
    for key, widget_key in NUMERIC_WIDGET_KEYS.items():
        base_snapshot[key] = st.session_state.get(widget_key, base_snapshot.get(key, st.session_state.get(key)))
    for key, widget_key in BOOL_WIDGET_KEYS.items():
        base_snapshot[key] = bool(st.session_state.get(widget_key, base_snapshot.get(key, st.session_state.get(key, False))))
    return set_scenario_base_snapshot(st.session_state, base_snapshot)


def _esc(value: Any) -> str:
    return html_lib.escape(str(value))



def _trace_level_direction(level: int) -> int:
    return int(level) - 3


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _format_trace_value(key: str, value: Any) -> str:
    if value is None:
        return "—"
    if key in {"reward_unit_value", "max_total_budget", "total_target", "attraction_block_size"}:
        return to_rial(_safe_float(value))
    if key in {"casa_ratio", "base_churn_rate", "motivation_decay_rate", "burnout_recovery_rate", "reward_midpoint", "concentration_penalty_thresh", "reward_alpha", "cannibal_sensitivity", "regional_difficulty"}:
        return f"{_safe_float(value):.4f}"
    if key in {"initial_motivation"}:
        return f"{_safe_float(value):.1f}"
    if key in {"retention_period_weeks"}:
        return str(int(round(_safe_float(value))))
    return str(value)


def _signal_signature(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "empty"
    cols = [c for c in ["total_vol", "cumulative_reward", "cumulative_eva", "motivation", "burnout", "lsi", "pressure"] if c in df.columns]
    tail = df[cols].tail(min(5, len(df))).round(6).to_csv(index=False)
    return hashlib.md5(tail.encode("utf-8")).hexdigest()[:10]


def _build_trace_payload(
    base_snapshot: Dict[str, Any] | None = None,
    effective: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    base_snapshot = dict(base_snapshot or st.session_state.get("qualitative_base_snapshot") or {})
    effective = dict(effective or {key: st.session_state.get(key) for key in TRACE_PARAM_KEYS})
    df = st.session_state.get("micro_df", pd.DataFrame())
    kpis = st.session_state.get("micro_kpis", {})
    run_seq = int(st.session_state.get("run_seq", 0))
    run_at = st.session_state.get("last_run_at", "")
    reward_level = int(st.session_state.get("reward_intensity", 3))
    reward_label = REWARD_LEVEL_LABELS.get(reward_level, str(reward_level))
    rows: List[Dict[str, Any]] = []
    for key in TRACE_PARAM_KEYS:
        base_val = base_snapshot.get(key)
        eff_val = effective.get(key, st.session_state.get(key))
        delta_abs = None
        delta_pct = None
        if isinstance(base_val, (int, float)) and isinstance(eff_val, (int, float)):
            delta_abs = float(eff_val) - float(base_val)
            denom = abs(float(base_val)) if abs(float(base_val)) > 1e-12 else None
            delta_pct = (delta_abs / denom * 100.0) if denom else None
        rows.append({
            "پارامتر": key,
            "مبنای snapshot": _format_trace_value(key, base_val),
            "مقدار مؤثر": _format_trace_value(key, eff_val),
            "تغییر مطلق": "" if delta_abs is None else (f"{delta_abs:,.4f}" if abs(delta_abs) < 1e6 else f"{delta_abs:,.0f}"),
            "تغییر درصدی": "" if delta_pct is None else f"{delta_pct:+.1f}%",
        })
    params_df = pd.DataFrame(rows)
    qual_df = pd.DataFrame([
        {"اهرم": QUAL_META[key][0], "سطح": int(st.session_state.get(key, QUAL_META[key][1])), "برچسب": _qualitative_level_label(key, int(st.session_state.get(key, QUAL_META[key][1])))}
        for key in QUAL_META
    ])
    signal_cols = [c for c in TRACE_SIGNAL_COLUMNS if c in df.columns]
    signal_df = df[signal_cols].copy() if signal_cols else pd.DataFrame()
    if not signal_df.empty:
        signal_df = signal_df.tail(min(8, len(signal_df)))
    end_row = df.iloc[-1].to_dict() if isinstance(df, pd.DataFrame) and not df.empty else {}
    base_reward = _safe_float(base_snapshot.get("reward_unit_value"))
    eff_reward = _safe_float(effective.get("reward_unit_value"))
    base_budget = _safe_float(base_snapshot.get("max_total_budget"))
    eff_budget = _safe_float(effective.get("max_total_budget"))
    assertion_rows = []
    direction = _trace_level_direction(reward_level)
    if direction > 0:
        assertion_rows.append({
            "کنترل": "جهت reward_unit_value",
            "وضعیت": "PASS" if eff_reward > base_reward else "FAIL",
            "شرح": f"باید از مبنا بیشتر باشد. مبنا={to_rial(base_reward)} | مؤثر={to_rial(eff_reward)}",
        })
        assertion_rows.append({
            "کنترل": "جهت max_total_budget",
            "وضعیت": "PASS" if eff_budget > base_budget else "FAIL",
            "شرح": f"باید از مبنا بیشتر باشد. مبنا={to_rial(base_budget)} | مؤثر={to_rial(eff_budget)}",
        })
    elif direction < 0:
        assertion_rows.append({
            "کنترل": "جهت reward_unit_value",
            "وضعیت": "PASS" if eff_reward < base_reward else "FAIL",
            "شرح": f"باید از مبنا کمتر باشد. مبنا={to_rial(base_reward)} | مؤثر={to_rial(eff_reward)}",
        })
        assertion_rows.append({
            "کنترل": "جهت max_total_budget",
            "وضعیت": "PASS" if eff_budget < base_budget else "FAIL",
            "شرح": f"باید از مبنا کمتر باشد. مبنا={to_rial(base_budget)} | مؤثر={to_rial(eff_budget)}",
        })
    else:
        assertion_rows.append({
            "کنترل": "بازگشت به مبنا",
            "وضعیت": "PASS" if abs(eff_reward - base_reward) < max(1.0, base_reward * 1e-9) else "WARN",
            "شرح": f"سطح ۳ باید نزدیک مبنا باشد. مبنا={to_rial(base_reward)} | مؤثر={to_rial(eff_reward)}",
        })
    assertion_rows.append({
        "کنترل": "signal intensity در خروجی",
        "وضعیت": "PASS" if _safe_float(end_row.get("reward_signal_intensity")) > 0 else "FAIL",
        "شرح": f"reward_signal_intensity انتهایی = {_safe_float(end_row.get('reward_signal_intensity')):.3f}",
    })
    assertion_rows.append({
        "کنترل": "رَد پای شبیه‌سازی",
        "وضعیت": "PASS" if not df.empty else "FAIL",
        "شرح": f"run_seq={run_seq} | signature={_signal_signature(df)} | rows={len(df)}",
    })
    assertion_df = pd.DataFrame(assertion_rows)
    meta = {
        "run_seq": run_seq,
        "run_at": run_at,
        "scenario_label": st.session_state.get("scenario_label", ""),
        "reward_level": reward_level,
        "reward_label": reward_label,
        "signature": _signal_signature(df),
        "effective_reward_unit_value": eff_reward,
        "effective_max_total_budget": eff_budget,
        "final_reward_signal_intensity": _safe_float(end_row.get("reward_signal_intensity")),
        "final_cumulative_reward": _safe_float(end_row.get("cumulative_reward")),
        "final_cumulative_eva": _safe_float(end_row.get("cumulative_eva")),
        "final_total_vol": _safe_float(end_row.get("total_vol")),
        "final_motivation": _safe_float(end_row.get("motivation")),
        "final_burnout": _safe_float(end_row.get("burnout")),
        "peak_lsi": float(kpis.get("_peak_lsi", 0.0) or 0.0),
    }
    return {
        "meta": meta,
        "params_df": params_df,
        "qual_df": qual_df,
        "signal_df": signal_df,
        "assertion_df": assertion_df,
    }


def _store_trace_payload(base_snapshot: Dict[str, Any] | None = None, effective: Dict[str, Any] | None = None) -> None:
    st.session_state["trace_payload"] = _build_trace_payload(base_snapshot=base_snapshot, effective=effective)


def _render_trace_panel() -> None:
    payload = st.session_state.get("trace_payload") or {}
    if not payload:
        return
    meta = payload.get("meta", {})
    reward_label = meta.get("reward_label", "—")
    status_df = payload.get("assertion_df", pd.DataFrame())
    has_fail = isinstance(status_df, pd.DataFrame) and (status_df.get("وضعیت") == "FAIL").any()
    has_warn = isinstance(status_df, pd.DataFrame) and (status_df.get("وضعیت") == "WARN").any()
    tone = "alert-red" if has_fail else "alert-amber" if has_warn else "alert-teal"
    st.markdown(
        f'<div class="panel-card" style="margin-top:0.8rem;"><div class="section-caption">trace & assertion audit</div><div class="section-title" style="margin-top:0.18rem;">ردیاب اجرای واقعی سناریو</div><div class="small-muted" style="margin-top:0.35rem;">run #{meta.get("run_seq", "—")} | امضا: {_esc(meta.get("signature", "—"))} | سطح پاداش: {_esc(reward_label)} | زمان اجرا: {_esc(meta.get("run_at", "—"))}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="alert-box {tone}">reward_unit_value مؤثر={to_rial(meta.get("effective_reward_unit_value", 0.0))} | بودجه مؤثر={to_rial(meta.get("effective_max_total_budget", 0.0))} | پاداش تجمعی نهایی={to_rial(meta.get("final_cumulative_reward", 0.0))} | signal={meta.get("final_reward_signal_intensity", 0.0):.3f}</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([1.1, 1.4], gap="large")
    with c1:
        st.dataframe(payload.get("assertion_df", pd.DataFrame()), use_container_width=True, height=220)
    with c2:
        st.dataframe(payload.get("params_df", pd.DataFrame()), use_container_width=True, height=220)
    with st.expander("رد سیگنال‌های انتهایی و ۸ هفته آخر", expanded=False):
        if isinstance(payload.get("signal_df"), pd.DataFrame):
            st.dataframe(payload["signal_df"], use_container_width=True, height=260)
    with st.expander("سطح واقعی اهرم‌ها در همین run", expanded=False):
        if isinstance(payload.get("qual_df"), pd.DataFrame):
            st.dataframe(payload["qual_df"], use_container_width=True, height=220)


def _qualitative_accent_class(key: str) -> str:
    return {
        "growth_intensity": "badge-blue",
        "reward_intensity": "badge-amber",
        "liquidity_conservatism": "badge-red",
        "target_execution_pressure": "badge-red",
        "growth_quality": "badge-violet",
        "human_support": "badge-teal",
    }.get(key, "badge-blue")


def _qualitative_level_label(key: str, level: int) -> str:
    levels = {
        "growth_intensity": {1: "خیلی آرام", 2: "کنترل‌شده", 3: "متعادل", 4: "رشدگرا", 5: "تهاجمی"},
        "reward_intensity": {1: "حداقلی", 2: "محتاط", 3: "متعادل", 4: "انگیزشی", 5: "پرقدرت"},
        "liquidity_conservatism": {1: "رشدگرا", 2: "منعطف", 3: "متعادل", 4: "محتاط", 5: "بسیار محتاط"},
        "target_execution_pressure": {1: "آرام", 2: "ملایم", 3: "متعادل", 4: "فشرده", 5: "بسیار فشرده"},
        "growth_quality": {1: "آزاد", 2: "کنترل سبک", 3: "متعادل", 4: "کیفیت‌محور", 5: "سخت‌گیر"},
        "human_support": {1: "حداقلی", 2: "کم", 3: "متعادل", 4: "تقویتی", 5: "حمایت‌محور"},
    }
    return levels.get(key, {}).get(int(level), str(level))


def _qualitative_lever_subtitle(key: str) -> str:
    return {
        "growth_intensity": "شتاب جذب و سرعت فعال‌سازی رشد را تنظیم می‌کند.",
        "reward_intensity": "شدت انگیزش مالی و دامنه بودجه را کنترل می‌کند.",
        "liquidity_conservatism": "تعادل رشد و صیانت از نقدینگی را جابه‌جا می‌کند.",
        "target_execution_pressure": "فشار تحقق هدف و فرسایش رفتاری را بالا یا پایین می‌برد.",
        "growth_quality": "اصالت ورودی، تمرکز، و ریسک جابه‌جایی را تنظیم می‌کند.",
        "human_support": "توان بازیابی انگیزش و بازگشت از فرسودگی را تقویت می‌کند.",
    }.get(key, "")


def _qualitative_scale_text(key: str) -> str:
    return {
        "growth_intensity": "از رشد آرام تا رشد تهاجمی",
        "reward_intensity": "از مشوق حداقلی تا مشوق پرقدرت",
        "liquidity_conservatism": "از رشدگرا تا بسیار محتاط",
        "target_execution_pressure": "از اجرای آرام تا فشار بسیار بالا",
        "growth_quality": "از رشد آزاد تا رشد سخت‌گیرانه",
        "human_support": "از حمایت حداقلی تا حمایت‌محور",
    }.get(key, "شدت مداخله مدیریتی")


def _qualitative_preview_lines(key: str, level: int) -> List[str]:
    neutral = int(level) == 3
    direction = "↑" if int(level) > 3 else "↓" if int(level) < 3 else "→"
    base = {
        "growth_intensity": ("جذب برون‌زا", "بلوک جذب", "آستانه فعال‌سازی پاداش"),
        "reward_intensity": ("ارزش پاداش", "بودجه سیاست", "سرعت آزادسازی"),
        "liquidity_conservatism": ("سهم CASA", "دامنه بودجه", "تاب‌آوری نقدینگی"),
        "target_execution_pressure": ("هدف کل", "افت انگیزه", "ریسک فرسودگی"),
        "growth_quality": ("کانیبالیزیشن", "ریسک تمرکز", "اصالت رشد"),
        "human_support": ("انگیزه اولیه", "بازیابی فرسودگی", "ماندگاری رفتار"),
    }
    a, b, c = base.get(key, ("اثر ۱", "اثر ۲", "اثر ۳"))
    if neutral:
        return [f"{direction} حفظ تعادل در {a}", f"{direction} حفظ تعادل در {b}", f"{direction} حفظ تعادل در {c}"]
    if int(level) > 3:
        return [f"{direction} افزایش {a}", f"{direction} تقویت {b}", f"{direction} بهبود {c}"]
    return [f"{direction} کاهش {a}", f"{direction} نرم‌تر شدن {b}", f"{direction} افت فشار روی {c}"]


def _render_qual_lever_card(lever_key: str) -> None:
    meta = QUAL_META[lever_key]
    widget_key = QUAL_WIDGET_KEYS[lever_key]
    level = int(st.session_state.get(widget_key, st.session_state.get(lever_key, meta[1])))
    accent = _qualitative_accent_class(lever_key)
    level_label = _qualitative_level_label(lever_key, level)
    subtitle = _qualitative_lever_subtitle(lever_key)
    scale_text = _qualitative_scale_text(lever_key)
    preview_lines = _qualitative_preview_lines(lever_key, level)
    st.markdown(''.join([
        '<div class="exec-card">',
        '<div class="exec-card-head">',
        '<div>',
        f'<div class="exec-card-title">{_esc(meta[0])}</div>',
        f'<div class="exec-card-sub">{_esc(subtitle)}</div>',
        '</div>',
        f'<span class="exec-level-badge {accent}">{_esc(level_label)}</span>',
        '</div>',
        f'<div class="exec-scale">{_esc(scale_text)}</div>',
        '</div>'
    ]), unsafe_allow_html=True)
    st.slider(meta[0], int(meta[2]), int(meta[3]), step=int(meta[4]), key=widget_key, label_visibility="collapsed", help=PARAM_HELP[lever_key])
    preview_html = ''.join(f'<div class="exec-preview-line">{_esc(line)}</div>' for line in preview_lines)
    st.markdown(f'<div class="exec-preview">{preview_html}</div>', unsafe_allow_html=True)


def _render_single_lever_card(lever_key: str) -> None:
    """Compatibility wrapper for the scenario-tab lever cards."""
    _render_qual_lever_card(lever_key)


def _render_lever_summary_stack() -> None:
    cards = []
    for lever_key in QUAL_META:
        level = int(st.session_state.get(lever_key, QUAL_META[lever_key][1]))
        accent = _qualitative_accent_class(lever_key)
        level_label = _qualitative_level_label(lever_key, level)
        preview = _qualitative_preview_lines(lever_key, level)[0]
        cards.append(''.join([
            '<div class="exec-summary-card">',
            '<div class="exec-summary-top">',
            f'<div class="exec-summary-title">{_esc(QUAL_META[lever_key][0])}</div>',
            f'<span class="exec-level-badge {accent}">{_esc(level_label)}</span>',
            '</div>',
            f'<div class="exec-summary-sub">{_esc(preview)}</div>',
            '</div>'
        ]))
    st.markdown(f'<div class="exec-summary-stack">{"".join(cards)}</div>', unsafe_allow_html=True)



def _safe_saved_df() -> pd.DataFrame:
    return st.session_state.get("micro_df") if isinstance(st.session_state.get("micro_df"), pd.DataFrame) else pd.DataFrame()


def _safe_macro_df() -> pd.DataFrame:
    return st.session_state.get("macro_result_df") if isinstance(st.session_state.get("macro_result_df"), pd.DataFrame) else pd.DataFrame()


def _branch_df_to_fleet(branch_df: pd.DataFrame, duration_months: int) -> List[BranchProfile]:
    fleet: List[BranchProfile] = []
    if branch_df is None or branch_df.empty:
        return fleet
    tier_map = {"ممتاز": 1, "درجه ۱": 1, "درجه ۲": 2, "درجه ۳": 3}
    for _, row in branch_df.head(min(10, len(branch_df))).iterrows():
        churn = float(row.get("Churn_Rate", 0.15))
        if churn > 1.0:
            churn /= 100.0
        total_balance = float(
            row.get(
                "Total_Balance",
                row.get("Balance_Jari", 0) + row.get("Balance_Short", 0) + row.get("Balance_Long", 0),
            )
        )
        fleet.append(
            BranchProfile(
                branch_id=str(row.get("Branch_ID", len(fleet) + 1)),
                branch_name=str(row.get("Branch_Name", f"شعبه {len(fleet) + 1}")),
                region=str(row.get("Region", "تهران")),
                tier=tier_map.get(str(row.get("Tier", "درجه ۲")), 2),
                initial_balance=total_balance,
                casa_ratio=float(row.get("CASA_Share", 0.55)),
                total_target=float(row.get("Plan_Actual_Similar", max(total_balance * 0.10, 1.0))),
                regional_difficulty=max(0.55, min(1.5, 1.15 - float(row.get("Digital_Index", 50.0)) / 220.0)),
                initial_motivation=max(40.0, min(95.0, 55.0 + float(row.get("Digital_Index", 50.0)) * 0.45)),
                attraction_block_size=max(float(row.get("Ticket_Size", 2e8)) * 4.0, 1e9),
                reward_unit_value=max(float(row.get("Ticket_Size", 2e8)) * 0.6, 5e7),
                base_churn_rate=max(0.0005, min(0.02, churn)),
                weeks=int(duration_months * 4),
            )
        )
    return fleet


def _macro_to_df(macro_result: Dict[str, Any]) -> pd.DataFrame:
    if not macro_result:
        return pd.DataFrame()
    n = len(macro_result.get("time", []))
    if n == 0:
        return pd.DataFrame()
    df = pd.DataFrame(
        {
            "week": np.arange(1, n + 1),
            "total_vol": macro_result.get("sys_total_vol", np.zeros(n)),
            "eva": macro_result.get("sys_eva", np.zeros(n)),
            "cumulative_eva": macro_result.get("sys_eva_cumsum", np.zeros(n)),
            "weekly_cost": macro_result.get("sys_weekly_cost", np.zeros(n)),
            "inflow_organic": macro_result.get("sys_inflow_organic", np.zeros(n)),
            "inflow_cannibal": macro_result.get("sys_inflow_cannibal", np.zeros(n)),
            "outflow": macro_result.get("sys_outflow", np.zeros(n)),
            "casa": macro_result.get("sys_casa", np.zeros(n)),
            "mizan": macro_result.get("sys_mizan", np.zeros(n)),
            "motivation": macro_result.get("sys_motivation", np.zeros(n)),
            "burnout": macro_result.get("sys_burnout", np.zeros(n)),
            "lsi": macro_result.get("sys_lsi", np.zeros(n)),
            "reward_roi_series": macro_result.get("sys_roi", np.zeros(n)),
        }
    )
    df["portfolio_cof"] = np.where(df["total_vol"].abs() > 1e-9, (df["weekly_cost"] / df["total_vol"]) * 100.0, 0.0)
    df["payout_total"] = df["weekly_cost"]
    df["inflow_total"] = df["inflow_organic"] + df["inflow_cannibal"]
    df["net_inflow"] = df["inflow_total"] - df["outflow"]
    df["resource_growth"] = df["net_inflow"].cumsum()
    df["cumulative_reward"] = df["weekly_cost"].cumsum()
    df["effort"] = np.clip((df["motivation"] / 100.0) * (1.0 - 0.7 * df["burnout"] / 100.0), 0.0, 1.0)
    df["pressure"] = df.get("lsi", 0) * 100.0
    df["churn_rate"] = np.where(df["total_vol"].abs() > 1e-9, (df["outflow"] / df["total_vol"]).clip(lower=0), 0.0)
    return df


def _current_macro_shared_params() -> Dict[str, Any]:
    duration = int(st.session_state.get("duration_months", OP_META["duration_months"][1]))
    monthly_weights = st.session_state.get("monthly_weights") or [1.0] * duration
    if len(monthly_weights) != duration:
        monthly_weights = [1.0] * duration
    return {
        "retail_share_pct": float(st.session_state.get("retail_share_pct", BASE_META["retail_share_pct"][1])),
        "ftp_rate": float(st.session_state.get("ftp_rate", BASE_META["ftp_rate"][1])),
        "mizan_rate": float(st.session_state.get("mizan_rate", BASE_META["mizan_rate"][1])),
        "competitor_rate": float(st.session_state.get("competitor_rate", BASE_META["competitor_rate"][1])),
        "market_capacity_limit": float(st.session_state.get("market_capacity_limit", BASE_META["market_capacity_limit"][1])),
        "max_total_budget": float(st.session_state.get("max_total_budget", POLICY_META["max_total_budget"][1])),
        "reward_alpha": float(st.session_state.get("reward_alpha", POLICY_META["reward_alpha"][1])),
        "reward_midpoint": float(st.session_state.get("reward_midpoint", POLICY_META["reward_midpoint"][1])),
        "enable_liquidity_override": bool(st.session_state.get("enable_liquidity_override", False)),
        "cannibal_sensitivity": float(st.session_state.get("cannibal_sensitivity", POLICY_META["cannibal_sensitivity"][1])),
        "concentration_penalty_thresh": float(st.session_state.get("concentration_penalty_thresh", POLICY_META["concentration_penalty_thresh"][1])),
        "escrow_rate": float(st.session_state.get("escrow_rate", POLICY_META["escrow_rate"][1])),
        "retention_period_weeks": int(st.session_state.get("retention_period_weeks", OP_META["retention_period_weeks"][1])),
        "motivation_decay_rate": float(st.session_state.get("motivation_decay_rate", OP_META["motivation_decay_rate"][1])),
        "burnout_recovery_rate": float(st.session_state.get("burnout_recovery_rate", OP_META["burnout_recovery_rate"][1])),
        "use_profit_gate": bool(st.session_state.get("use_profit_gate", True)),
        "use_growth_gate": bool(st.session_state.get("use_growth_gate", False)),
        "use_target_gate": bool(st.session_state.get("use_target_gate", False)),
        "monthly_weights": list(monthly_weights),
    }


def _run_micro_core() -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], str]:
    cfg = build_config(st.session_state, SimulationConfig)
    rows = MicroEngine(cfg).run()
    df = rows_to_df(rows)
    metrics, html_report = AnalyticsEngine.analyze_micro(to_flat_arrays(rows), cfg)
    kpis = compute_kpis(df)
    st.session_state.current_cfg = cfg
    st.session_state.micro_rows = rows
    st.session_state.micro_df = df
    st.session_state.micro_metrics = metrics
    st.session_state.micro_kpis = kpis
    st.session_state.micro_html = html_report
    st.session_state.run_seq = int(st.session_state.get("run_seq", 0)) + 1
    st.session_state.last_run_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.single_lever_lab_cache = {}
    st.session_state.active_single_lever_payload = {}
    _store_trace_payload()
    return df, metrics, kpis, html_report


def _run_macro_core() -> Tuple[Dict[str, Any] | None, pd.DataFrame]:
    branch_df = None
    if st.session_state.get("uploaded_dfs") and st.session_state.get("selected_sheet"):
        branch_df = st.session_state["uploaded_dfs"][st.session_state["selected_sheet"]]
    elif isinstance(st.session_state.get("generated_branch_df"), pd.DataFrame) and not st.session_state.generated_branch_df.empty:
        branch_df = st.session_state.generated_branch_df

    if branch_df is None or branch_df.empty:
        branch_df = generate_branch_dataframe(BranchDataSpec(n_branches=10, seed=42))
        st.session_state.generated_branch_df = branch_df

    duration = int(st.session_state.get("duration_months", 6))
    fleet = _branch_df_to_fleet(branch_df, duration)
    if not fleet:
        st.session_state.macro_result = None
        st.session_state.macro_result_df = pd.DataFrame()
        st.session_state.macro_branch_df = pd.DataFrame()
        return None, pd.DataFrame()

    shared_params = _current_macro_shared_params()
    macro_result = MacroEngine(fleet, shared_params=shared_params, duration_months=duration).run()
    df = _macro_to_df(macro_result)
    branch_snapshots = pd.DataFrame(macro_result.get("branches", []))
    st.session_state.macro_result = macro_result
    st.session_state.macro_result_df = df
    st.session_state.macro_branch_df = branch_snapshots
    st.session_state.branch_perf_df = build_branch_performance_df(branch_snapshots, branch_df)
    return macro_result, df


def _simulate_micro_from_payload(payload: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cfg = build_config(payload, SimulationConfig)
    rows = MicroEngine(cfg).run()
    df = rows_to_df(rows)
    return df, compute_kpis(df)


def _build_reward_single_lever_payload() -> Dict[str, Any]:
    base_snapshot = dict(st.session_state.get("qualitative_base_snapshot") or _collect_base_snapshot_from_widgets())
    template: Dict[str, Any] = dict(st.session_state)
    for qkey, meta in QUAL_META.items():
        template[qkey] = int(st.session_state.get(qkey, meta[1]))
    template["qualitative_base_snapshot"] = dict(base_snapshot)

    records: List[Dict[str, Any]] = []
    series_payload: Dict[int, pd.DataFrame] = {}
    level_labels = {1: "حداقلی", 2: "محتاط", 3: "متعادل", 4: "انگیزشی", 5: "پرقدرت"}
    level_notes = {
        1: "حداقل‌سازی هزینه پاداش با تحریک رفتاری محدود",
        2: "سیاست محتاط با انگیزش محدود",
        3: "نقطه مبنا برای مقایسه سایر سطوح",
        4: "افزایش انگیزش با فشار هزینه رو‌به‌رشد",
        5: "بیشینه‌سازی سیگنال پاداش همراه با ریسک فشار و LSI",
    }
    series_cols = [
        "week", "motivation", "burnout", "inflow_total", "cumulative_reward", "weekly_cost",
        "cumulative_eva", "lsi", "reward_signal_intensity", "reward_roi_series", "pressure",
        "inflow_organic", "inflow_cannibal", "total_vol"
    ]

    for level in range(1, 6):
        payload = dict(template)
        payload["reward_intensity"] = level
        effective = apply_qualitative_levers_to_state(payload, base_snapshot)
        df, kpis = _simulate_micro_from_payload(payload)
        last = df.iloc[-1] if not df.empty else pd.Series(dtype=float)
        records.append({
            "level": level,
            "label": level_labels.get(level, str(level)),
            "note": level_notes.get(level, ""),
            "total_policy_cost": float(df.get("weekly_cost", pd.Series([0.0])).sum()),
            "cumulative_eva": float(df.get("cumulative_eva", pd.Series([0.0])).iloc[-1]) if not df.empty else 0.0,
            "final_total_vol": float(df.get("total_vol", pd.Series([0.0])).iloc[-1]) if not df.empty else 0.0,
            "net_growth_pct": float(kpis.get("_net_growth_pct", 0.0)),
            "reward_roi": float(kpis.get("_reward_roi", 0.0)),
            "avg_motivation": float(kpis.get("_avg_motivation", 0.0)),
            "final_motivation": float(last.get("motivation", 0.0)),
            "final_burnout": float(last.get("burnout", 0.0)),
            "final_effort": float(last.get("effort", 0.0)),
            "peak_lsi": float(kpis.get("_peak_lsi", 0.0)),
            "final_pressure": float(last.get("pressure", 0.0)),
            "final_inflow": float(last.get("inflow_total", 0.0)),
            "final_outflow": float(last.get("outflow", 0.0)),
            "final_cannibal": float(last.get("inflow_cannibal", 0.0)),
            "cumulative_reward": float(last.get("cumulative_reward", 0.0)),
            "reward_unit_value": float(effective.get("reward_unit_value", 0.0)),
            "max_total_budget": float(effective.get("max_total_budget", 0.0)),
            "signal": float(last.get("reward_signal_intensity", 0.0)),
        })
        if not df.empty:
            keep = [c for c in series_cols if c in df.columns]
            level_df = df[keep].copy()
            level_df["level"] = level
            level_df["label"] = level_labels.get(level, str(level))
            series_payload[level] = level_df

    summary_df = pd.DataFrame(records)
    if summary_df.empty:
        return {"summary_df": summary_df, "anchor_df": pd.DataFrame(), "series": {}, "comparison_table": pd.DataFrame(), "active_level": int(st.session_state.get("reward_intensity", 3)), "verdict": ""}

    base_row = summary_df.loc[summary_df["level"] == 3].iloc[0] if (summary_df["level"] == 3).any() else summary_df.iloc[min(len(summary_df) - 1, 2)]
    for col in ["total_policy_cost", "cumulative_eva", "final_total_vol", "net_growth_pct", "reward_roi", "avg_motivation", "final_motivation", "final_burnout", "peak_lsi", "final_inflow", "final_cannibal", "cumulative_reward", "signal"]:
        summary_df[f"delta_{col}"] = summary_df[col] - float(base_row[col])
        denom = abs(float(base_row[col])) if abs(float(base_row[col])) > 1e-12 else np.nan
        summary_df[f"delta_pct_{col}"] = (summary_df[col] - float(base_row[col])) / denom * 100.0
    summary_df["policy_cost_bn"] = summary_df["total_policy_cost"] / 1e9
    summary_df["eva_tn"] = summary_df["cumulative_eva"] / 1e12
    summary_df["volume_bn"] = summary_df["final_total_vol"] / 1e9
    summary_df["inflow_bn"] = summary_df["final_inflow"] / 1e9
    summary_df["cannibal_bn"] = summary_df["final_cannibal"] / 1e9
    summary_df["reward_bn"] = summary_df["cumulative_reward"] / 1e9

    anchor_df = summary_df.loc[summary_df["level"].isin([1, 3, 5])].copy()
    anchor_df = anchor_df.sort_values("level")

    def _fmt_delta(metric: str, value: float) -> str:
        if metric in {"total_policy_cost", "final_total_vol", "final_inflow", "final_cannibal", "cumulative_reward"}:
            return f"{value / 1e9:+,.1f} میلیارد"
        if metric == "cumulative_eva":
            return f"{value / 1e12:+,.3f} هزار میلیارد"
        if metric in {"avg_motivation", "final_motivation", "final_burnout"}:
            return f"{value:+,.1f}"
        if metric == "peak_lsi":
            return f"{value:+,.3f}"
        if metric == "reward_roi":
            return f"{value:+,.1f}x"
        if metric == "net_growth_pct":
            return f"{value:+,.1f} واحد"
        return f"{value:+,.2f}"

    if len(anchor_df) == 3:
        low, base, high = (anchor_df.iloc[i] for i in range(3))
        comparison_rows = []
        metric_defs = [
            ("هزینه کل پاداش", "total_policy_cost"),
            ("پاداش تجمعی", "cumulative_reward"),
            ("EVA تجمعی", "cumulative_eva"),
            ("مانده نهایی منابع", "final_total_vol"),
            ("خالص ورودی پایانی", "final_inflow"),
            ("انگیزه میانگین", "avg_motivation"),
            ("فرسودگی پایانی", "final_burnout"),
            ("پیک LSI", "peak_lsi"),
            ("ROI پاداش", "reward_roi"),
        ]
        for label, key in metric_defs:
            comparison_rows.append({
                "شاخص": label,
                "حداقلی": format_lab_metric_value(key, low[key]),
                "متعادل": format_lab_metric_value(key, base[key]),
                "پرقدرت": format_lab_metric_value(key, high[key]),
                "Δ حداقلی نسبت به متعادل": _fmt_delta(key, float(low[key]) - float(base[key])),
                "Δ پرقدرت نسبت به متعادل": _fmt_delta(key, float(high[key]) - float(base[key])),
            })
        comparison_table = pd.DataFrame(comparison_rows)
    else:
        comparison_table = pd.DataFrame()

    active_level = int(st.session_state.get("reward_intensity", 3))
    active_row = summary_df.loc[summary_df["level"] == active_level].iloc[0] if (summary_df["level"] == active_level).any() else base_row
    def _pct(current: float, base: float) -> float:
        base_abs = abs(base)
        return ((current / base) - 1.0) * 100.0 if base_abs > 1e-12 else 0.0

    cost_pct = _pct(float(active_row["total_policy_cost"]), float(base_row["total_policy_cost"]))
    eva_pct = _pct(float(active_row["cumulative_eva"]), float(base_row["cumulative_eva"]))
    volume_pct = _pct(float(active_row["final_total_vol"]), float(base_row["final_total_vol"]))
    reward_pct = _pct(float(active_row["cumulative_reward"]), float(base_row["cumulative_reward"]))
    lsi_delta = float(active_row["peak_lsi"]) - float(base_row["peak_lsi"])
    burnout_delta = float(active_row["final_burnout"]) - float(base_row["final_burnout"])
    label = active_row.get("label", "سطح فعال")
    if active_level == 3:
        verdict = "سطح متعادل نقطه مبنا است. از اینجا باید سنجید که هر واحد افزایش یا کاهش شدت پاداش چه trade-offی بین رشد، انگیزش، فرسودگی، و LSI می‌سازد."
    elif active_level > 3:
        verdict = f"سطح {label} نسبت به مبنا هزینه پاداش را {cost_pct:+.1f}٪ و پاداش تجمعی را {reward_pct:+.1f}٪ جابه‌جا می‌کند. هم‌زمان EVA حدود {eva_pct:+.1f}٪، مانده نهایی حدود {volume_pct:+.1f}٪، و LSI حدود {lsi_delta:+.3f} تغییر می‌کند؛ بنابراین این سطح باید به‌صورت trade-off میان رشد و فشار نقدینگی/فرسودگی خوانده شود."
    else:
        verdict = f"سطح {label} نسبت به مبنا هزینه پاداش را {cost_pct:+.1f}٪ پایین می‌آورد، اما هم‌زمان EVA حدود {eva_pct:+.1f}٪ و مانده نهایی حدود {volume_pct:+.1f}٪ تغییر می‌کند. اگر افت انگیزش و کاهش inflow بیش از تحمل مدیر باشد، این سطح بیش‌ازحد محافظه‌کارانه خواهد بود."

    return {
        "summary_df": summary_df,
        "anchor_df": anchor_df,
        "series": series_payload,
        "comparison_table": comparison_table,
        "active_level": active_level,
        "verdict": verdict,
    }


def _build_reward_sensitivity_df() -> pd.DataFrame:
    payload = _build_reward_single_lever_payload()
    return payload.get("summary_df", pd.DataFrame())


def _reward_sensitivity_summary_text(sdf: pd.DataFrame) -> str:
    if sdf is None or sdf.empty:
        return "داده مقایسه‌ای شدت پاداش هنوز ساخته نشده است."
    low = sdf.loc[sdf["level"] == 1].iloc[0] if (sdf["level"] == 1).any() else sdf.iloc[0]
    base = sdf.loc[sdf["level"] == 3].iloc[0] if (sdf["level"] == 3).any() else sdf.iloc[min(len(sdf) - 1, 2)]
    high = sdf.loc[sdf["level"] == 5].iloc[0] if (sdf["level"] == 5).any() else sdf.iloc[-1]
    cost_gain = ((high["total_policy_cost"] / max(low["total_policy_cost"], 1.0)) - 1.0) * 100.0
    volume_gain = ((high["final_total_vol"] / max(low["final_total_vol"], 1.0)) - 1.0) * 100.0
    eva_gain = ((high["cumulative_eva"] / max(low["cumulative_eva"], 1.0)) - 1.0) * 100.0
    mot_gain = high["avg_motivation"] - low["avg_motivation"]
    lsi_shift = high["peak_lsi"] - low["peak_lsi"]
    if cost_gain > 35 and volume_gain < 8:
        return f"از سطح ۱ تا ۵، هزینه پاداش حدود {cost_gain:.0f}٪ بالا می‌رود اما مانده نهایی فقط حدود {volume_gain:.1f}٪ رشد می‌کند. این یعنی سطوح بالای پاداش از نظر اقتصادی مشکوک به غلبه هزینه هستند."
    if eva_gain > 3 and volume_gain > 8:
        return f"از سطح ۱ تا ۵، هم EVA حدود {eva_gain:.1f}٪ و هم مانده نهایی حدود {volume_gain:.1f}٪ بهبود می‌یابد. در عین حال انگیزش متوسط {mot_gain:.1f} واحد بهتر می‌شود."
    return f"از سطح ۱ تا ۵، انگیزش متوسط {mot_gain:.1f} واحد تغییر می‌کند، LSI حدود {lsi_shift:+.3f} جابه‌جا می‌شود و EVA فقط {eva_gain:+.2f}٪ تغییر می‌کند. این نما برای تشخیص بازده نهایی هر واحد پاداش ساخته شده است."


def _make_reward_lab_line_figure(payload: Dict[str, Any], metric: str, title: str, axis_label: str, scale: float = 1.0) -> go.Figure:
    colors = {1: PALETTE["amber"], 3: PALETTE["primary"], 5: PALETTE["red"]}
    labels = {1: "حداقلی", 3: "متعادل", 5: "پرقدرت"}
    fig = go.Figure()
    active_level = int(payload.get("active_level", 3))
    for level in [1, 3, 5]:
        df = payload.get("series", {}).get(level, pd.DataFrame())
        if df is None or df.empty or metric not in df.columns:
            continue
        width = 4 if level == active_level else 2.8
        fig.add_trace(go.Scatter(
            x=df["week"],
            y=df[metric] / scale,
            mode="lines",
            name=labels[level],
            line=dict(color=colors[level], width=width),
            hovertemplate=f"{labels[level]}<br>هفته=%{{x}}<br>مقدار=%{{y:.2f}}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=title, x=0.98, xanchor="right"),
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        height=320,
        margin=dict(l=24, r=14, t=56, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, x=1.0, xanchor="right"),
    )
    fig.update_xaxes(title="هفته", gridcolor="#E9EEF7")
    fig.update_yaxes(title=axis_label, gridcolor="#E9EEF7")
    return fig


def _render_reward_single_lever_lab() -> None:
    payload = st.session_state.get("reward_single_lever_payload") or {}
    sdf = payload.get("summary_df", pd.DataFrame())
    if sdf is None or sdf.empty:
        return
    anchor_df = payload.get("anchor_df", pd.DataFrame())
    active_level = int(payload.get("active_level", 3))
    render_section_header("Single-Lever Lab | Reward Intensity", "آزمایشگاه تک‌اهرم | شدت پاداش")
    st.markdown('<div class="panel-card" style="margin-bottom:0.75rem;"><div class="section-caption">Reward intensity</div><div class="section-title" style="margin-top:0.16rem;">مقایسه ساختاری سطح‌های پاداش</div><div class="small-muted" style="margin-top:0.32rem;">در این نما، یک هسته KPI مشترک و KPIهای اختصاصی شدت پاداش کنار هم قرار گرفته‌اند تا مدیر تفاوت حداقلی، متعادل، و پرقدرت را در یک صفحه ببیند.</div></div>', unsafe_allow_html=True)

    cards: List[Dict[str, Any]] = []
    for _, row in sdf.sort_values("level").iterrows():
        cards.append({
            "level": int(row["level"]),
            "title": row["label"],
            "note": row.get("note", ""),
            "metrics": [
                {"label": "هزینه کل", "value": format_lab_metric_value("total_policy_cost", row["total_policy_cost"])},
                {"label": "EVA", "value": format_lab_metric_value("cumulative_eva", row["cumulative_eva"])},
                {"label": "مانده نهایی", "value": format_lab_metric_value("final_total_vol", row["final_total_vol"])},
                {"label": "انگیزه میانگین", "value": format_lab_metric_value("avg_motivation", row["avg_motivation"])},
                {"label": "فرسودگی پایانی", "value": format_lab_metric_value("final_burnout", row["final_burnout"])},
                {"label": "پیک LSI", "value": format_lab_metric_value("peak_lsi", row["peak_lsi"])},
            ],
        })
    render_reward_lab_compare_cards(cards, active_level=active_level)

    base_row = sdf.loc[sdf["level"] == 3].iloc[0] if (sdf["level"] == 3).any() else sdf.iloc[min(len(sdf) - 1, 2)]
    active_row = sdf.loc[sdf["level"] == active_level].iloc[0] if (sdf["level"] == active_level).any() else base_row

    def _pct(current: float, base: float) -> float:
        return ((current / base) - 1.0) * 100.0 if abs(base) > 1e-12 else 0.0

    badges = [
        {"label": "سطح فعال", "value": str(active_row.get("label", "—")), "tone": "blue"},
        {"label": "هزینه نسبت به مبنا", "value": f"{_pct(float(active_row['total_policy_cost']), float(base_row['total_policy_cost'])):+.1f}%", "tone": "red" if active_level > 3 else "teal" if active_level < 3 else "blue"},
        {"label": "EVA نسبت به مبنا", "value": f"{_pct(float(active_row['cumulative_eva']), float(base_row['cumulative_eva'])):+.1f}%", "tone": "teal" if float(active_row['cumulative_eva']) >= float(base_row['cumulative_eva']) else "amber"},
        {"label": "مانده نسبت به مبنا", "value": f"{_pct(float(active_row['final_total_vol']), float(base_row['final_total_vol'])):+.1f}%", "tone": "teal" if float(active_row['final_total_vol']) >= float(base_row['final_total_vol']) else "amber"},
        {"label": "LSI نسبت به مبنا", "value": f"{float(active_row['peak_lsi']) - float(base_row['peak_lsi']):+.3f}", "tone": "red" if float(active_row['peak_lsi']) > float(base_row['peak_lsi']) else "teal"},
        {"label": "فرسودگی نسبت به مبنا", "value": f"{float(active_row['final_burnout']) - float(base_row['final_burnout']):+.1f}", "tone": "red" if float(active_row['final_burnout']) > float(base_row['final_burnout']) else "teal"},
    ]
    render_lab_badge_row(badges)
    st.markdown(f'<div class="lab-verdict" style="margin-top:0.55rem;">{_esc(payload.get("verdict", ""))}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        frontier = go.Figure()
        frontier.add_trace(go.Scatter(
            x=sdf["policy_cost_bn"],
            y=sdf["eva_tn"],
            mode="lines+markers+text",
            text=sdf["label"],
            textposition="top center",
            marker=dict(size=14, color=sdf["peak_lsi"], colorscale=[[0.0, "#E7F6F3"], [0.5, "#FFF3DA"], [1.0, "#FCEEEE"]], line=dict(width=1, color="#FFFFFF"), showscale=False),
            line=dict(color=PALETTE["primary"], width=2.8),
            hovertemplate="سطح %{text}<br>هزینه کل: %{x:.1f} میلیارد<br>EVA: %{y:.3f} هزار میلیارد<extra></extra>",
        ))
        frontier.update_layout(title=dict(text="مرز هزینه پاداش در برابر EVA", x=0.98, xanchor="right"), paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=360, margin=dict(l=24, r=14, t=56, b=24))
        frontier.update_xaxes(title="هزینه کل پاداش (میلیارد ریال)", gridcolor="#E9EEF7")
        frontier.update_yaxes(title="EVA تجمعی (هزار میلیارد ریال)", gridcolor="#E9EEF7")
        render_plotly_with_selection(frontier, key="reward_lab_frontier_eva")
    with c2:
        st.markdown(f'<div class="alert-box alert-blue">{_reward_sensitivity_summary_text(sdf)}</div>', unsafe_allow_html=True)
        comp_table = payload.get("comparison_table", pd.DataFrame())
        if isinstance(comp_table, pd.DataFrame) and not comp_table.empty:
            st.dataframe(comp_table, use_container_width=True, height=360)

    r1c1, r1c2 = st.columns(2, gap="large")
    with r1c1:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "motivation", "مسیر انگیزش در سه سطح مرجع", "امتیاز انگیزش"), key="reward_lab_motivation")
    with r1c2:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "burnout", "مسیر فرسودگی در سه سطح مرجع", "امتیاز فرسودگی"), key="reward_lab_burnout")

    r2c1, r2c2 = st.columns(2, gap="large")
    with r2c1:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "inflow_total", "ورودی کل در سه سطح مرجع", "میلیارد ریال", scale=1e9), key="reward_lab_inflow")
    with r2c2:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "cumulative_reward", "پاداش تجمعی در سه سطح مرجع", "میلیارد ریال", scale=1e9), key="reward_lab_cum_reward")

    r3c1, r3c2 = st.columns(2, gap="large")
    with r3c1:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "lsi", "LSI در سه سطح مرجع", "شاخص LSI"), key="reward_lab_lsi")
    with r3c2:
        render_plotly_with_selection(_make_reward_lab_line_figure(payload, "reward_signal_intensity", "شدت سیگنال پاداش در سه سطح مرجع", "شدت سیگنال"), key="reward_lab_signal")


def _lab_cache_key(lever_key: str) -> str:
    signature = st.session_state.get("trace_payload", {}).get("meta", {}).get("signature") or _signal_signature(_safe_saved_df())
    levels = "|".join(f"{k}:{int(st.session_state.get(k, QUAL_META[k][1]))}" for k in LEVER_ORDER)
    return f"{signature}|{levels}|{lever_key}"


def _build_single_lever_payload(lever_key: str) -> Dict[str, Any]:
    cfg = SINGLE_LEVER_LAB_CONFIG[lever_key]
    base_snapshot = dict(st.session_state.get("qualitative_base_snapshot") or _collect_base_snapshot_from_widgets())
    template: Dict[str, Any] = dict(st.session_state)
    for qkey, meta in QUAL_META.items():
        template[qkey] = int(st.session_state.get(qkey, meta[1]))
    template["qualitative_base_snapshot"] = dict(base_snapshot)

    records: List[Dict[str, Any]] = []
    series_payload: Dict[int, pd.DataFrame] = {}
    series_cols = {"week", "motivation", "burnout", "inflow_total", "cumulative_reward", "weekly_cost", "cumulative_eva", "lsi", "reward_signal_intensity", "reward_roi_series", "pressure", "inflow_organic", "inflow_cannibal", "total_vol", "portfolio_cof", "effort", "churn_rate", "casa_ratio_series", "organic_share_pct", "cannibal_share_pct"}
    for metric, *_ in cfg.get("line_charts", []):
        series_cols.add(metric)

    for level in range(1, 6):
        payload = dict(template)
        payload[lever_key] = level
        effective = apply_qualitative_levers_to_state(payload, base_snapshot)
        df, kpis = _simulate_micro_from_payload(payload)
        if not df.empty:
            df = df.copy()
            total_vol = df.get("total_vol", pd.Series(np.zeros(len(df))))
            inflow_total = df.get("inflow_total", pd.Series(np.zeros(len(df))))
            df["casa_ratio_series"] = np.where(total_vol.abs() > 1e-9, df.get("casa", pd.Series(np.zeros(len(df)))) / total_vol, 0.0)
            df["organic_share_pct"] = np.where(inflow_total.abs() > 1e-9, (df.get("inflow_organic", pd.Series(np.zeros(len(df)))) / inflow_total) * 100.0, 0.0)
            df["cannibal_share_pct"] = np.where(inflow_total.abs() > 1e-9, (df.get("inflow_cannibal", pd.Series(np.zeros(len(df)))) / inflow_total) * 100.0, 0.0)
        last = df.iloc[-1] if not df.empty else pd.Series(dtype=float)
        final_inflow = float(last.get("inflow_total", 0.0))
        final_organic = float(last.get("inflow_organic", 0.0))
        final_cannibal = float(last.get("inflow_cannibal", 0.0))
        final_total_vol = float(last.get("total_vol", 0.0))
        final_casa_ratio = float(last.get("casa_ratio_series", 0.0)) if not df.empty else 0.0
        avg_cof = float(df.get("portfolio_cof", pd.Series([0.0])).mean()) if not df.empty else 0.0
        avg_effort = float(df.get("effort", pd.Series([0.0])).mean()) if not df.empty else 0.0
        avg_churn = float(df.get("churn_rate", pd.Series([0.0])).mean()) if not df.empty else 0.0
        avg_pressure = float(df.get("pressure", pd.Series([0.0])).mean()) if not df.empty else 0.0
        organic_share_pct = (final_organic / max(final_inflow, 1e-12)) * 100.0 if final_inflow > 1e-12 else 0.0
        cannibal_share_pct = (final_cannibal / max(final_inflow, 1e-12)) * 100.0 if final_inflow > 1e-12 else 0.0
        records.append({
            "level": level,
            "label": qualitative_level_label(lever_key, level),
            "note": qualitative_preview_lines(lever_key, level)[0],
            "total_policy_cost": float(df.get("weekly_cost", pd.Series([0.0])).sum()) if not df.empty else 0.0,
            "cumulative_eva": float(df.get("cumulative_eva", pd.Series([0.0])).iloc[-1]) if not df.empty else 0.0,
            "final_total_vol": final_total_vol,
            "net_growth_pct": float(kpis.get("_net_growth_pct", 0.0)),
            "reward_roi": float(kpis.get("_reward_roi", 0.0)),
            "avg_motivation": float(kpis.get("_avg_motivation", 0.0)),
            "final_motivation": float(last.get("motivation", 0.0)),
            "final_burnout": float(last.get("burnout", 0.0)),
            "avg_effort": avg_effort,
            "final_effort": float(last.get("effort", 0.0)),
            "peak_lsi": float(kpis.get("_peak_lsi", 0.0)),
            "avg_pressure": avg_pressure,
            "final_pressure": float(last.get("pressure", 0.0)),
            "final_inflow": final_inflow,
            "final_organic": final_organic,
            "final_cannibal": final_cannibal,
            "avg_cof": avg_cof,
            "avg_churn": avg_churn,
            "organic_share_pct": organic_share_pct,
            "cannibal_share_pct": cannibal_share_pct,
            "final_casa_ratio": final_casa_ratio,
            "cumulative_reward": float(last.get("cumulative_reward", 0.0)),
            "reward_unit_value": float(effective.get("reward_unit_value", 0.0)),
            "max_total_budget": float(effective.get("max_total_budget", 0.0)),
            "signal": float(last.get("reward_signal_intensity", 0.0)),
        })
        if not df.empty:
            keep = [c for c in series_cols if c in df.columns]
            series_payload[level] = df[keep].copy()

    summary_df = pd.DataFrame(records).sort_values("level").reset_index(drop=True)
    summary_df["policy_cost_bn"] = summary_df["total_policy_cost"] / 1e9
    summary_df["eva_tn"] = summary_df["cumulative_eva"] / 1e12
    summary_df["final_total_vol_bn"] = summary_df["final_total_vol"] / 1e9
    summary_df["final_inflow_bn"] = summary_df["final_inflow"] / 1e9

    active_level = int(st.session_state.get(lever_key, 3))
    if active_level not in summary_df["level"].tolist():
        active_level = 3
    base_row = summary_df.loc[summary_df["level"] == 3].iloc[0] if (summary_df["level"] == 3).any() else summary_df.iloc[min(len(summary_df) - 1, 2)]
    active_row = summary_df.loc[summary_df["level"] == active_level].iloc[0] if (summary_df["level"] == active_level).any() else base_row

    table_cols = cfg.get("table_metrics", [])
    table_df = summary_df.loc[summary_df["level"].isin([1, 3, 5]), [k for k, _ in table_cols]].copy()
    for col, _ in table_cols:
        if col in table_df.columns and col != "label":
            table_df[col] = table_df[col].map(lambda v, c=col: format_lab_metric_value(c, v))
    comparison_table = table_df.rename(columns={k: v for k, v in table_cols})

    return {
        "lever_key": lever_key,
        "config": cfg,
        "summary_df": summary_df,
        "series": series_payload,
        "comparison_table": comparison_table,
        "active_level": active_level,
        "verdict": _build_single_lever_verdict(lever_key, active_row, base_row),
    }


def _get_single_lever_payload(lever_key: str) -> Dict[str, Any]:
    cache = st.session_state.get("single_lever_lab_cache") or {}
    cache_key = _lab_cache_key(lever_key)
    if cache_key not in cache:
        cache[cache_key] = _build_single_lever_payload(lever_key)
        st.session_state["single_lever_lab_cache"] = cache
    payload = cache[cache_key]
    st.session_state["active_single_lever_payload"] = payload
    return payload


def _build_single_lever_verdict(lever_key: str, active_row: pd.Series, base_row: pd.Series) -> str:
    label = active_row.get("label", "سطح فعال")
    level = int(active_row.get("level", 3))
    def pct(cur: float, base: float) -> float:
        return ((cur / base) - 1.0) * 100.0 if abs(base) > 1e-12 else 0.0
    if level == 3:
        return "سطح متعادل نقطه مبنا است. از اینجا باید سنجید که تغییر سطح اهرم چگونه trade-off میان رشد، هزینه، ریسک، و رفتار شعب را جابه‌جا می‌کند."
    if lever_key == "growth_intensity":
        return f"سطح {label} نسبت به مبنا ورودی پایانی را {pct(float(active_row['final_inflow']), float(base_row['final_inflow'])):+.1f}٪، مانده نهایی را {pct(float(active_row['final_total_vol']), float(base_row['final_total_vol'])):+.1f}٪، و سهم کانیبالیزیشن را {float(active_row['cannibal_share_pct']) - float(base_row['cannibal_share_pct']):+.1f} واحد درصد جابه‌جا می‌کند. این اهرم باید به‌صورت trade-off رشد در برابر کیفیت رشد و فشار نقدینگی خوانده شود."
    if lever_key == "reward_intensity":
        return f"سطح {label} نسبت به مبنا هزینه کل سیاست را {pct(float(active_row['total_policy_cost']), float(base_row['total_policy_cost'])):+.1f}٪، EVA را {pct(float(active_row['cumulative_eva']), float(base_row['cumulative_eva'])):+.1f}٪، و LSI را {float(active_row['peak_lsi']) - float(base_row['peak_lsi']):+.3f} تغییر می‌دهد. این اهرم باید به‌صورت trade-off رشد و انگیزش در برابر هزینه و ریسک خوانده شود."
    if lever_key == "liquidity_conservatism":
        return f"سطح {label} نسبت به مبنا سهم CASA را {float(active_row['final_casa_ratio']) - float(base_row['final_casa_ratio']):+.3f}، CoF را {float(active_row['avg_cof']) - float(base_row['avg_cof']):+.3f}، و LSI را {float(active_row['peak_lsi']) - float(base_row['peak_lsi']):+.3f} جابه‌جا می‌کند. این اهرم نشان می‌دهد انضباط نقدینگی دقیقاً با چه هزینه‌ای بر رشد و EVA اثر می‌گذارد."
    if lever_key == "target_execution_pressure":
        return f"سطح {label} نسبت به مبنا فشار میانگین را {float(active_row['avg_pressure']) - float(base_row['avg_pressure']):+.1f}، فرسودگی را {float(active_row['final_burnout']) - float(base_row['final_burnout']):+.1f}، و ریزش را {float(active_row['avg_churn']) - float(base_row['avg_churn']):+.3f} جابه‌جا می‌کند. این اهرم باید به‌صورت trade-off تحقق هدف در برابر فرسایش انسانی دیده شود."
    if lever_key == "growth_quality":
        return f"سطح {label} نسبت به مبنا سهم ارگانیک رشد را {float(active_row['organic_share_pct']) - float(base_row['organic_share_pct']):+.1f} واحد درصد، سهم کانیبالیزیشن را {float(active_row['cannibal_share_pct']) - float(base_row['cannibal_share_pct']):+.1f} واحد درصد، و EVA را {pct(float(active_row['cumulative_eva']), float(base_row['cumulative_eva'])):+.1f}٪ جابه‌جا می‌کند. این اهرم برای سنجش اصالت رشد در برابر هزینه‌های جانبی آن است."
    if lever_key == "human_support":
        return f"سطح {label} نسبت به مبنا انگیزش میانگین را {float(active_row['avg_motivation']) - float(base_row['avg_motivation']):+.1f}، فرسودگی را {float(active_row['final_burnout']) - float(base_row['final_burnout']):+.1f}، و effort را {float(active_row['avg_effort']) - float(base_row['avg_effort']):+.3f} جابه‌جا می‌کند. این اهرم باید از منظر پایداری رفتار شعب و دوام عملکرد خوانده شود."
    return "این نما برای خوانش trade-offهای همان اهرم نسبت به سطح مبنا ساخته شده است."


def _single_lever_summary_text(lever_key: str, sdf: pd.DataFrame) -> str:
    if sdf is None or sdf.empty:
        return "داده مقایسه‌ای این اهرم هنوز ساخته نشده است."
    low = sdf.loc[sdf["level"] == 1].iloc[0]
    high = sdf.loc[sdf["level"] == 5].iloc[0]
    if lever_key == "growth_intensity":
        return f"از سطح ۱ تا ۵، ورودی پایانی حدود {((high['final_inflow']/max(low['final_inflow'],1.0))-1.0)*100:.1f}٪ و مانده نهایی حدود {((high['final_total_vol']/max(low['final_total_vol'],1.0))-1.0)*100:.1f}٪ جابه‌جا می‌شود؛ هم‌زمان سهم کانیبالیزیشن {high['cannibal_share_pct']-low['cannibal_share_pct']:+.1f} واحد درصد تغییر می‌کند."
    if lever_key == "reward_intensity":
        return f"از سطح ۱ تا ۵، هزینه پاداش حدود {((high['total_policy_cost']/max(low['total_policy_cost'],1.0))-1.0)*100:.0f}٪ بالا می‌رود و انگیزش میانگین {high['avg_motivation']-low['avg_motivation']:+.1f} واحد تغییر می‌کند؛ این نما برای سنجش بازده نهایی هر واحد پاداش است."
    if lever_key == "liquidity_conservatism":
        return f"از سطح ۱ تا ۵، سهم CASA {high['final_casa_ratio']-low['final_casa_ratio']:+.3f} و LSI {high['peak_lsi']-low['peak_lsi']:+.3f} جابه‌جا می‌شود. این اهرم باید به‌صورت تعادل انضباط نقدینگی و حفظ رشد خوانده شود."
    if lever_key == "target_execution_pressure":
        return f"از سطح ۱ تا ۵، فشار میانگین {high['avg_pressure']-low['avg_pressure']:+.1f}، فرسودگی پایانی {high['final_burnout']-low['final_burnout']:+.1f}، و ریزش میانگین {high['avg_churn']-low['avg_churn']:+.3f} تغییر می‌کند."
    if lever_key == "growth_quality":
        return f"از سطح ۱ تا ۵، سهم کانیبالیزیشن {high['cannibal_share_pct']-low['cannibal_share_pct']:+.1f} و سهم ارگانیک {high['organic_share_pct']-low['organic_share_pct']:+.1f} واحد درصد تغییر می‌کنند. این نما برای ارزیابی اصالت رشد ساخته شده است."
    if lever_key == "human_support":
        return f"از سطح ۱ تا ۵، انگیزش میانگین {high['avg_motivation']-low['avg_motivation']:+.1f}، فرسودگی {high['final_burnout']-low['final_burnout']:+.1f}، و effort {high['avg_effort']-low['avg_effort']:+.3f} تغییر می‌کند. این اهرم نشان می‌دهد سرمایه‌گذاری حمایتی چگونه دوام رفتاری شعب را تغییر می‌دهد."
    return "خلاصه تحلیلی این اهرم آماده است."


def _make_single_lever_line_figure(payload: Dict[str, Any], metric: str, title: str, axis_label: str, scale: float = 1.0) -> go.Figure:
    colors = {1: PALETTE["amber"], 3: PALETTE["primary"], 5: PALETTE["red"]}
    labels = {1: "سطح ۱", 3: "سطح ۳", 5: "سطح ۵"}
    fig = go.Figure()
    active_level = int(payload.get("active_level", 3))
    for level in [1, 3, 5]:
        df = payload.get("series", {}).get(level, pd.DataFrame())
        if df is None or df.empty or metric not in df.columns:
            continue
        width = 4 if level == active_level else 2.8
        fig.add_trace(go.Scatter(x=df["week"], y=df[metric] / scale, mode="lines", name=labels[level], line=dict(color=colors[level], width=width), hovertemplate=f"{labels[level]}<br>هفته=%{{x}}<br>مقدار=%{{y:.2f}}<extra></extra>"))
    fig.update_layout(title=dict(text=title, x=0.98, xanchor="right"), paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=320, margin=dict(l=24, r=14, t=56, b=24), legend=dict(orientation="h", yanchor="bottom", y=-0.18, x=1.0, xanchor="right"))
    fig.update_xaxes(title="هفته", gridcolor="#E9EEF7")
    fig.update_yaxes(title=axis_label, gridcolor="#E9EEF7")
    return fig


def _build_single_lever_badges(lever_key: str, active_row: pd.Series, base_row: pd.Series) -> List[Dict[str, str]]:
    cfg = SINGLE_LEVER_LAB_CONFIG[lever_key]
    badges = [{"label": "سطح فعال", "value": str(active_row.get("label", "—")), "tone": "blue"}]
    for spec in cfg.get("badge_specs", []):
        key = spec["key"]
        cur = float(active_row.get(key, 0.0))
        base = float(base_row.get(key, 0.0))
        if spec.get("kind") == "pct":
            delta = ((cur / base) - 1.0) * 100.0 if abs(base) > 1e-12 else 0.0
            value = f"{delta:+.1f}%"
        else:
            delta = cur - base
            if key in {"peak_lsi", "avg_churn", "avg_effort", "final_casa_ratio", "avg_cof"}:
                value = f"{delta:+.3f}"
            else:
                value = f"{delta:+.1f}"
        up_tone = spec.get("up", "red")
        down_tone = spec.get("down", "teal")
        if spec.get("invert"):
            up_tone, down_tone = down_tone, up_tone
        tone = "blue" if abs(delta) < 1e-12 else (up_tone if delta > 0 else down_tone)
        badges.append({"label": spec["label"], "value": value, "tone": tone})
    return badges


def _make_single_lever_frontier(payload: Dict[str, Any], lever_key: str) -> go.Figure:
    cfg = SINGLE_LEVER_LAB_CONFIG[lever_key]["frontier"]
    sdf = payload.get("summary_df", pd.DataFrame())
    color_key = cfg.get("color", "peak_lsi")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sdf[cfg["x"]],
        y=sdf[cfg["y"]],
        mode="lines+markers+text",
        text=sdf["label"],
        textposition="top center",
        marker=dict(size=14, color=sdf[color_key], colorscale=[[0.0, "#E7F6F3"], [0.5, "#FFF3DA"], [1.0, "#FCEEEE"]], line=dict(width=1, color="#FFFFFF"), showscale=False),
        line=dict(color=PALETTE["primary"], width=2.8),
        hovertemplate="سطح %{text}<br>x=%{x:.2f}<br>y=%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(title=dict(text=cfg["title"], x=0.98, xanchor="right"), paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=360, margin=dict(l=24, r=14, t=56, b=24))
    fig.update_xaxes(title=cfg["x_label"], gridcolor="#E9EEF7")
    fig.update_yaxes(title=cfg["y_label"], gridcolor="#E9EEF7")
    return fig


def _prepare_current_run_lever_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "week" not in out.columns:
        out["week"] = np.arange(1, len(out) + 1)
    if "cumulative_eva" not in out.columns and "eva" in out.columns:
        out["cumulative_eva"] = out["eva"].cumsum()
    if "cumulative_reward" not in out.columns:
        reward_col = "reward_final" if "reward_final" in out.columns else ("payout_total" if "payout_total" in out.columns else None)
        if reward_col:
            out["cumulative_reward"] = out[reward_col].cumsum()
    total_vol = out.get("total_vol", pd.Series(np.zeros(len(out)), index=out.index)).astype(float)
    inflow_total = out.get("inflow_total", pd.Series(np.zeros(len(out)), index=out.index)).astype(float)
    casa = out.get("casa", pd.Series(np.zeros(len(out)), index=out.index)).astype(float)
    organic = out.get("inflow_organic", pd.Series(np.zeros(len(out)), index=out.index)).astype(float)
    cannibal = out.get("inflow_cannibal", pd.Series(np.zeros(len(out)), index=out.index)).astype(float)
    out["casa_ratio_series"] = np.where(np.abs(total_vol) > 1e-9, casa / total_vol, 0.0)
    out["organic_share_pct"] = np.where(np.abs(inflow_total) > 1e-9, (organic / inflow_total) * 100.0, 0.0)
    out["cannibal_share_pct"] = np.where(np.abs(inflow_total) > 1e-9, (cannibal / inflow_total) * 100.0, 0.0)
    if "reward_ratio" not in out.columns:
        out["reward_ratio"] = 0.0
    if "expected_reward" not in out.columns:
        out["expected_reward"] = 0.0
    if "reward_signal_intensity" not in out.columns:
        out["reward_signal_intensity"] = 0.0
    return out


def _collect_current_run_summary(df: pd.DataFrame, kpis: Dict[str, Any]) -> Dict[str, float]:
    if df is None or df.empty:
        return {k: 0.0 for k in [
            "total_policy_cost", "cumulative_eva", "final_total_vol", "net_growth_pct", "reward_roi",
            "avg_motivation", "final_motivation", "final_burnout", "avg_effort", "final_effort",
            "peak_lsi", "avg_pressure", "final_pressure", "final_inflow", "final_organic",
            "final_cannibal", "avg_cof", "avg_churn", "organic_share_pct", "cannibal_share_pct",
            "final_casa_ratio", "cumulative_reward", "signal"
        ]}
    last = df.iloc[-1]
    return {
        "total_policy_cost": float(df.get("weekly_cost", pd.Series([0.0])).sum()),
        "cumulative_eva": float(df.get("cumulative_eva", pd.Series([0.0])).iloc[-1]),
        "final_total_vol": float(last.get("total_vol", 0.0)),
        "net_growth_pct": float(kpis.get("_net_growth_pct", 0.0)),
        "reward_roi": float(kpis.get("_reward_roi", 0.0)),
        "avg_motivation": float(kpis.get("_avg_motivation", 0.0)),
        "final_motivation": float(last.get("motivation", 0.0)),
        "final_burnout": float(last.get("burnout", 0.0)),
        "avg_effort": float(df.get("effort", pd.Series([0.0])).mean()),
        "final_effort": float(last.get("effort", 0.0)),
        "peak_lsi": float(kpis.get("_peak_lsi", 0.0)),
        "avg_pressure": float(df.get("pressure", pd.Series([0.0])).mean()),
        "final_pressure": float(last.get("pressure", 0.0)),
        "final_inflow": float(last.get("inflow_total", 0.0)),
        "final_organic": float(last.get("inflow_organic", 0.0)),
        "final_cannibal": float(last.get("inflow_cannibal", 0.0)),
        "avg_cof": float(df.get("portfolio_cof", pd.Series([0.0])).mean()),
        "avg_churn": float(df.get("churn_rate", pd.Series([0.0])).mean()),
        "organic_share_pct": float(last.get("organic_share_pct", 0.0)),
        "cannibal_share_pct": float(last.get("cannibal_share_pct", 0.0)),
        "final_casa_ratio": float(last.get("casa_ratio_series", 0.0)),
        "cumulative_reward": float(last.get("cumulative_reward", 0.0)),
        "signal": float(last.get("reward_signal_intensity", 0.0)),
    }


def _build_current_run_badges(lever_key: str, summary: Dict[str, float]) -> List[Dict[str, str]]:
    if lever_key == "reward_intensity":
        return [
            {"label": "هزینه سیاست", "value": format_lab_metric_value("total_policy_cost", summary["total_policy_cost"]), "tone": "amber"},
            {"label": "پاداش تجمعی", "value": format_lab_metric_value("cumulative_reward", summary["cumulative_reward"]), "tone": "blue"},
            {"label": "شدت سیگنال", "value": format_lab_metric_value("signal", summary["signal"]), "tone": "teal" if summary["signal"] >= 0.5 else "amber"},
            {"label": "فرسودگی پایانی", "value": format_lab_metric_value("final_burnout", summary["final_burnout"]), "tone": "red" if summary["final_burnout"] >= 35 else "teal"},
        ]
    if lever_key == "growth_intensity":
        return [
            {"label": "ورودی پایانی", "value": format_lab_metric_value("final_inflow", summary["final_inflow"]), "tone": "teal"},
            {"label": "سهم ارگانیک", "value": format_lab_metric_value("organic_share_pct", summary["organic_share_pct"]), "tone": "blue"},
            {"label": "سهم کانیبالیزیشن", "value": format_lab_metric_value("cannibal_share_pct", summary["cannibal_share_pct"]), "tone": "red" if summary["cannibal_share_pct"] >= 25 else "teal"},
            {"label": "پیک LSI", "value": format_lab_metric_value("peak_lsi", summary["peak_lsi"]), "tone": "red" if summary["peak_lsi"] > CONSTS.LSI_THRESHOLD else "teal"},
        ]
    if lever_key == "liquidity_conservatism":
        return [
            {"label": "سهم CASA پایانی", "value": format_lab_metric_value("final_casa_ratio", summary["final_casa_ratio"]), "tone": "teal"},
            {"label": "پیک LSI", "value": format_lab_metric_value("peak_lsi", summary["peak_lsi"]), "tone": "red" if summary["peak_lsi"] > CONSTS.LSI_THRESHOLD else "teal"},
            {"label": "CoF میانگین", "value": format_lab_metric_value("avg_cof", summary["avg_cof"]), "tone": "amber"},
            {"label": "EVA", "value": format_lab_metric_value("cumulative_eva", summary["cumulative_eva"]), "tone": "blue"},
        ]
    if lever_key == "target_execution_pressure":
        return [
            {"label": "فشار میانگین", "value": format_lab_metric_value("avg_pressure", summary["avg_pressure"]), "tone": "red" if summary["avg_pressure"] >= 0.55 else "amber"},
            {"label": "فرسودگی پایانی", "value": format_lab_metric_value("final_burnout", summary["final_burnout"]), "tone": "red" if summary["final_burnout"] >= 35 else "teal"},
            {"label": "تلاش میانگین", "value": format_lab_metric_value("avg_effort", summary["avg_effort"]), "tone": "blue"},
            {"label": "ریزش میانگین", "value": format_lab_metric_value("avg_churn", summary["avg_churn"]), "tone": "amber"},
        ]
    if lever_key == "growth_quality":
        return [
            {"label": "سهم ارگانیک", "value": format_lab_metric_value("organic_share_pct", summary["organic_share_pct"]), "tone": "teal"},
            {"label": "سهم کانیبالیزیشن", "value": format_lab_metric_value("cannibal_share_pct", summary["cannibal_share_pct"]), "tone": "red" if summary["cannibal_share_pct"] >= 25 else "teal"},
            {"label": "ریزش میانگین", "value": format_lab_metric_value("avg_churn", summary["avg_churn"]), "tone": "amber"},
            {"label": "EVA", "value": format_lab_metric_value("cumulative_eva", summary["cumulative_eva"]), "tone": "blue"},
        ]
    return [
        {"label": "انگیزه میانگین", "value": format_lab_metric_value("avg_motivation", summary["avg_motivation"]), "tone": "teal" if summary["avg_motivation"] >= 45 else "amber"},
        {"label": "فرسودگی پایانی", "value": format_lab_metric_value("final_burnout", summary["final_burnout"]), "tone": "red" if summary["final_burnout"] >= 35 else "teal"},
        {"label": "تلاش میانگین", "value": format_lab_metric_value("avg_effort", summary["avg_effort"]), "tone": "blue"},
        {"label": "ریزش میانگین", "value": format_lab_metric_value("avg_churn", summary["avg_churn"]), "tone": "amber"},
    ]


def _build_current_run_verdict(lever_key: str, summary: Dict[str, float]) -> str:
    if lever_key == "reward_intensity":
        return (
            f"در اجرای فعلی، اهرم پاداش سیگنال {summary['signal']:.2f} ساخته و پاداش تجمعی را به {to_rial(summary['cumulative_reward'])} رسانده است. "
            f"هم‌زمان انگیزش میانگین در سطح {summary['avg_motivation']:.1f} و فرسودگی پایانی در سطح {summary['final_burnout']:.1f} قرار دارد. "
            "این پنل همان اجرای زنده را از منظر trade-off بین انگیزش، هزینه سیاست، و فشار رفتاری تفسیر می‌کند."
        )
    if lever_key == "growth_intensity":
        return (
            f"در اجرای فعلی، ورودی پایانی {to_rial(summary['final_inflow'])} و سهم جذب ارگانیک {summary['organic_share_pct']:.1f}% است. "
            f"هم‌زمان سهم کانیبالیزیشن به {summary['cannibal_share_pct']:.1f}% و پیک LSI به {summary['peak_lsi']:.2f} رسیده است. "
            "این لنز نشان می‌دهد رشد جاری تا چه حد سازنده یا جابه‌جاشونده است."
        )
    if lever_key == "liquidity_conservatism":
        return (
            f"در اجرای فعلی، سهم CASA پایانی {summary['final_casa_ratio']:.2f}، پیک LSI {summary['peak_lsi']:.2f} و CoF میانگین {summary['avg_cof']:.2f} است. "
            "این لنز تعادل رشد و صیانت از نقدینگی را در همان سناریوی ترکیبی فعلی برجسته می‌کند."
        )
    if lever_key == "target_execution_pressure":
        return (
            f"در اجرای فعلی، فشار میانگین {summary['avg_pressure']:.2f}، فرسودگی پایانی {summary['final_burnout']:.1f} و تلاش میانگین {summary['avg_effort']:.2f} است. "
            "این پنل trade-off بین فشار تحقق هدف و فرسایش انسانی را برای همان اجرای زنده نشان می‌دهد."
        )
    if lever_key == "growth_quality":
        return (
            f"در اجرای فعلی، سهم ارگانیک {summary['organic_share_pct']:.1f}% و سهم کانیبالیزیشن {summary['cannibal_share_pct']:.1f}% است. "
            "این لنز کیفیت رشد را از منظر اصالت ورودی و هزینه‌های جانبی رشد کم‌کیفیت توضیح می‌دهد."
        )
    return (
        f"در اجرای فعلی، انگیزه میانگین {summary['avg_motivation']:.1f}، فرسودگی پایانی {summary['final_burnout']:.1f} و تلاش میانگین {summary['avg_effort']:.2f} است. "
        "این لنز نشان می‌دهد حمایت انسانی فعلی تا چه حد توانسته پایداری رفتاری و بهره‌وری شعب را حفظ کند."
    )


def _build_current_run_detail_table(lever_key: str, summary: Dict[str, float]) -> pd.DataFrame:
    rows_map = {
        "reward_intensity": [("هزینه کل سیاست", "total_policy_cost"), ("پاداش تجمعی", "cumulative_reward"), ("شدت سیگنال", "signal"), ("انگیزه میانگین", "avg_motivation"), ("فرسودگی پایانی", "final_burnout"), ("مانده نهایی", "final_total_vol")],
        "growth_intensity": [("ورودی پایانی", "final_inflow"), ("ورودی ارگانیک", "final_organic"), ("سهم ارگانیک", "organic_share_pct"), ("سهم کانیبالیزیشن", "cannibal_share_pct"), ("مانده نهایی", "final_total_vol"), ("پیک LSI", "peak_lsi")],
        "liquidity_conservatism": [("سهم CASA پایانی", "final_casa_ratio"), ("پیک LSI", "peak_lsi"), ("CoF میانگین", "avg_cof"), ("مانده نهایی", "final_total_vol"), ("EVA تجمعی", "cumulative_eva"), ("هزینه کل سیاست", "total_policy_cost")],
        "target_execution_pressure": [("فشار میانگین", "avg_pressure"), ("فرسودگی پایانی", "final_burnout"), ("تلاش میانگین", "avg_effort"), ("انگیزه میانگین", "avg_motivation"), ("ریزش میانگین", "avg_churn"), ("مانده نهایی", "final_total_vol")],
        "growth_quality": [("سهم ارگانیک", "organic_share_pct"), ("سهم کانیبالیزیشن", "cannibal_share_pct"), ("ورودی ارگانیک", "final_organic"), ("کانیبالیزیشن پایانی", "final_cannibal"), ("مانده نهایی", "final_total_vol"), ("EVA تجمعی", "cumulative_eva")],
        "human_support": [("انگیزه میانگین", "avg_motivation"), ("فرسودگی پایانی", "final_burnout"), ("تلاش میانگین", "avg_effort"), ("ریزش میانگین", "avg_churn"), ("مانده نهایی", "final_total_vol"), ("EVA تجمعی", "cumulative_eva")],
    }
    rows = []
    for label, key in rows_map.get(lever_key, []):
        rows.append({"شاخص": label, "مقدار": format_lab_metric_value(key, summary.get(key, 0.0))})
    return pd.DataFrame(rows)


def _build_current_run_lever_payload(lever_key: str) -> Dict[str, Any]:
    cfg = SINGLE_LEVER_LAB_CONFIG[lever_key]
    df = _prepare_current_run_lever_frame(_safe_saved_df())
    kpis = st.session_state.get("micro_kpis", compute_kpis(df))
    summary = _collect_current_run_summary(df, kpis)
    focus_cards = [{"label": label, "value": format_lab_metric_value(metric, summary.get(metric, 0.0))} for metric, label in cfg.get("cards_metrics", [])]
    payload = {
        "lever_key": lever_key,
        "config": cfg,
        "df": df,
        "summary": summary,
        "focus_cards": focus_cards,
        "badges": _build_current_run_badges(lever_key, summary),
        "detail_table": _build_current_run_detail_table(lever_key, summary),
        "verdict": _build_current_run_verdict(lever_key, summary),
        "kpis": kpis,
        "run_seq": int(st.session_state.get("run_seq", 0)),
        "run_at": st.session_state.get("last_run_at", "—"),
        "signature": st.session_state.get("trace_payload", {}).get("meta", {}).get("signature", _signal_signature(df)),
    }
    st.session_state["active_single_lever_payload"] = payload
    return payload


def _make_current_run_line_figure(payload: Dict[str, Any], metric: str, title: str, axis_label: str, scale: float = 1.0) -> go.Figure:
    df = payload.get("df", pd.DataFrame())
    fig = go.Figure()
    if not isinstance(df, pd.DataFrame) or df.empty or metric not in df.columns:
        fig.add_annotation(text="داده‌ای برای این نمودار وجود ندارد", x=0.5, y=0.5, showarrow=False)
    else:
        y = df[metric].astype(float) / (scale if abs(scale) > 1e-12 else 1.0)
        fig.add_trace(go.Scatter(x=df.get("week", pd.Series(np.arange(1, len(df)+1))), y=y, mode="lines", line=dict(color=PALETTE["primary"], width=2.8), fill="tozeroy", fillcolor="rgba(39,93,255,0.12)"))
    fig.update_layout(title=dict(text=title, x=0.98, xanchor="right"), paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=330, margin=dict(l=20, r=12, t=54, b=22))
    fig.update_xaxes(title="هفته", gridcolor="#E9EEF7")
    fig.update_yaxes(title=axis_label, gridcolor="#E9EEF7")
    return fig


def _render_single_lever_workspace() -> None:
    render_section_header("Lever-Focused Interpretation", "تحلیل پویا بر مبنای اجرای فعلی")
    nav_col, detail_col = st.columns([1.05, 2.95], gap="large")
    with nav_col:
        st.markdown('<div class="lever-nav-shell"><div class="section-caption">Live interpretation layer</div><div class="section-title" style="margin-top:0.16rem;">لنز تحلیلی اهرم‌ها</div><div class="lever-nav-note">اسلایدرهای بالا سناریوی ترکیبی را می‌سازند و دکمه اجرای مجدد همان run زنده را تولید می‌کند. انتخاب اهرم در این ستون فقط زاویه تحلیل همین run را عوض می‌کند و هیچ سناریوی ثابتی را جایگزین نمی‌کند.</div></div>', unsafe_allow_html=True)
        def _lever_option_label(key: str) -> str:
            return f"{QUAL_META[key][0]} · {qualitative_level_label(key, int(st.session_state.get(key, QUAL_META[key][1])))}"
        selected = st.radio("اهرم فعال", options=LEVER_ORDER, format_func=_lever_option_label, key="active_lever_lab")
        current_level = int(st.session_state.get(selected, QUAL_META[selected][1]))
        preview = qualitative_preview_lines(selected, current_level)
        st.markdown(f'<div class="lever-nav-shell"><div class="section-caption">same run, different lens</div><div class="section-title" style="margin-top:0.16rem;">{_esc(QUAL_META[selected][0])}</div><div class="lever-nav-selected">سطح فعلی: {_esc(qualitative_level_label(selected, current_level))}</div><div class="lever-nav-note">{_esc(qualitative_lever_subtitle(selected))}</div><div class="lever-nav-note">{_esc(preview[0] if preview else "")}</div></div>', unsafe_allow_html=True)
    payload = _build_current_run_lever_payload(selected)
    cfg = payload["config"]
    with detail_col:
        st.markdown(f'<div class="lever-lab-shell"><div class="section-caption">Run-aware lever workspace</div><div class="section-title" style="margin-top:0.16rem;">{_esc(cfg["title"])}</div><div class="lever-lab-summary">این پنل سناریوی ترکیبی جاری را از منظر اهرم انتخاب‌شده تحلیل می‌کند. run #{payload["run_seq"]} | امضا: {_esc(str(payload["signature"])[:10])} | زمان اجرا: {_esc(payload["run_at"])}.</div></div>', unsafe_allow_html=True)
        render_focus_metric_cards(payload.get("focus_cards", []))
        render_lab_badge_row(payload.get("badges", []))
        st.markdown(f'<div class="lab-verdict" style="margin-top:0.55rem;">{_esc(payload.get("verdict", ""))}</div>', unsafe_allow_html=True)

        info_col, table_col = st.columns([1.25, 1.0], gap="large")
        with info_col:
            core = payload.get("kpis", {})
            st.markdown(f'<div class="alert-box alert-blue">کل EVA: {_esc(str(core.get("کل EVA", "—")))} | هزینه سیاست: {_esc(str(core.get("هزینه سیاست", "—")))} | رشد مانده: {_esc(str(core.get("رشد مانده (%)", "—")))} | پیک LSI: {_esc(str(core.get("پیک LSI", "—")))} | انگیزه: {_esc(str(core.get("انگیزه", "—")))} | فرسودگی: {_esc(str(core.get("فرسودگی", "—")))}</div>', unsafe_allow_html=True)
        with table_col:
            detail_table = payload.get("detail_table", pd.DataFrame())
            if isinstance(detail_table, pd.DataFrame) and not detail_table.empty:
                st.dataframe(detail_table, use_container_width=True, height=270)

        charts = cfg.get("line_charts", [])
        for idx in range(0, len(charts), 2):
            cc1, cc2 = st.columns(2, gap="large")
            metric1, title1, axis1, scale1 = charts[idx]
            with cc1:
                render_plotly_with_selection(_make_current_run_line_figure(payload, metric1, title1, axis1, scale=scale1), key=f"live_lever_{selected}_{metric1}")
            if idx + 1 < len(charts):
                metric2, title2, axis2, scale2 = charts[idx + 1]
                with cc2:
                    render_plotly_with_selection(_make_current_run_line_figure(payload, metric2, title2, axis2, scale=scale2), key=f"live_lever_{selected}_{metric2}")


def _ensure_live_state() -> None:
    if _safe_saved_df().empty:
        _run_micro_core()
    if _safe_macro_df().empty:
        _run_macro_core()


def _render_left_rail() -> None:
    with st.container():
        st.markdown(
            """
            <div class="brand-card">
                <div class="brand-main">BANK<br/>MELLAT</div>
                <div class="brand-sub">Policy Lab</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("اجرای سناریو", key="left_run_btn", type="primary"):
            _run_micro_core()
            _run_macro_core()
        if st.button("ذخیره سناریو", key="left_save_btn"):
            name = _current_scenario_name()
            save_current_scenario(name, st.session_state)
            st.toast("سناریو ذخیره شد.")
        if st.button("بازتنظیم سناریوی کلان", key="left_reset_btn"):
            st.session_state.generated_branch_df = pd.DataFrame()
            st.session_state.macro_result_df = pd.DataFrame()
            _run_macro_core()
        kpis = st.session_state.get("micro_kpis", {})
        lsi = kpis.get("_peak_lsi", 0.0)
        growth = kpis.get("_net_growth_pct", 0.0)
        message = "سناریو در وضعیت پرریسک قرار دارد و بررسی فوری باید مداخله شود" if lsi > 0.55 or growth < 0 else "وضع عمومی سناریو تحت کنترل است اما پایش پیوسته توصیه می‌شود"
        st.markdown(f'<div class="side-alert">{message}</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="side-note">
            راهنمای سریع<br/>
            این پنل برای عملیات فوری طراحی شده است. تفسیر مدیریتی و مسیر اقدام هر بخش در تب متناظر نمایش داده می‌شود.
            </div>
            """,
            unsafe_allow_html=True,
        )



def _apply_pending_loaded_scenario() -> None:
    payload = st.session_state.pop("_pending_loaded_scenario", None)
    loaded_name = st.session_state.pop("_pending_loaded_scenario_name", None)
    if not payload:
        return

    for k, v in payload.items():
        st.session_state[k] = v

    st.session_state["scenario_label"] = str(payload.get("scenario_label") or loaded_name or st.session_state.get("scenario_label", "scenario"))
    st.session_state["scenario_label_input"] = st.session_state["scenario_label"]
    set_scenario_base_snapshot(st.session_state, payload.get("qualitative_base_snapshot"))
    st.session_state["_force_widget_sync"] = True

    st.session_state.micro_df = pd.DataFrame()
    st.session_state.micro_rows = []
    st.session_state.micro_metrics = {}
    st.session_state.micro_kpis = {}
    st.session_state.micro_html = ""
    st.session_state.macro_result = None
    st.session_state.macro_result_df = pd.DataFrame()
    st.session_state.macro_branch_df = pd.DataFrame()
    st.session_state.branch_perf_df = pd.DataFrame()

    if loaded_name:
        st.session_state["_loaded_scenario_notice"] = f"سناریو {loaded_name} بارگذاری شد."


def _render_saved_scenarios_strip() -> None:
    scenarios = list_saved_scenarios()
    with st.expander("سناریوهای ذخیره‌شده", expanded=False):
        if not scenarios:
            st.caption("هنوز سناریویی ذخیره نشده است.")
            return
        selected = st.selectbox("انتخاب سناریوی ذخیره‌شده", scenarios, key="saved_scenario_pick")
        cols = st.columns([1, 1, 2])
        with cols[0]:
            if st.button("بارگذاری", key="load_saved_scenario_btn"):
                payload = load_saved_scenario(selected)
                if payload:
                    st.session_state["_pending_loaded_scenario"] = payload
                    st.session_state["_pending_loaded_scenario_name"] = selected
                    st.rerun()
                else:
                    st.error("بارگذاری سناریو ممکن نشد.")
        with cols[1]:
            st.caption(f"{selected}.json")


def _render_kpi_and_gauges() -> None:
    kpis = st.session_state.get("micro_kpis", {})
    helper_map = {
        "دستیابی به هدف": "نسبت هدف در پایان دوره",
        "کل EVA": "ارزش اقتصادی خلق‌شده",
        "ROI": "کارایی سیاست پاداش",
        "پیک LSI": "بیشینه تنش نقدینگی",
        "انگیزه": "میانگین انگیزش دوره",
        "فرسودگی": "میانگین فرسودگی دوره",
    }
    scenario_kpi_strip(kpis, helper_map)
    g1, g2, g3 = st.columns(3)
    with g1:
        fig = make_gauge_figure(
            value=float(kpis.get("_peak_lsi", 0.0)),
            title="گیج نقدینگی",
            min_val=0.0,
            max_val=0.8,
            steps=[
                (0.0, 0.35, "#E7F6F3"),
                (0.35, 0.45, "#FFF3DA"),
                (0.45, 0.8, "#FCEEEE"),
            ],
            threshold=CONSTS.LSI_THRESHOLD,
        )
        render_plotly_with_selection(fig, key="gauge_liquidity")
    with g2:
        fig = make_gauge_figure(
            value=float(kpis.get("_avg_motivation", 0.0)),
            title="سلامت انگیزش",
            min_val=0.0,
            max_val=100.0,
            steps=[
                (0.0, 35.0, "#FCEEEE"),
                (35.0, 55.0, "#FFF3DA"),
                (55.0, 100.0, "#E7F6F3"),
            ],
            threshold=55.0,
        )
        render_plotly_with_selection(fig, key="gauge_motivation")
    with g3:
        fig = make_gauge_figure(
            value=float(kpis.get("_reward_roi", 0.0)),
            title="کارایی سیاست پاداش",
            min_val=0.0,
            max_val=max(2.0, float(kpis.get("_reward_roi", 0.0)) + 0.5),
            steps=[
                (0.0, 0.5, "#FCEEEE"),
                (0.5, 1.0, "#FFF3DA"),
                (1.0, max(2.0, float(kpis.get("_reward_roi", 0.0)) + 0.5), "#E7F6F3"),
            ],
            threshold=1.0,
            suffix="x",
        )
        render_plotly_with_selection(fig, key="gauge_roi")
    render_helper_cards([
        {"title": "گیج نقدینگی", "text": "این گیج نشان می‌دهد تنش نقدینگی bundle فعلی تا چه حد به مرز هشدار نزدیک شده است. پایین‌تر بودن آن بهتر است و عبور از آستانه، رشد را از منظر نقدینگی پرهزینه‌تر می‌کند."},
        {"title": "سلامت انگیزش", "text": "میانگین انگیزش جاری شبکه را در یک قاب فشرده نشان می‌دهد. هرچه این شاخص بالاتر باشد، توان پیگیری هدف و ماندگاری انرژی رفتاری بهتر است."},
        {"title": "کارایی سیاست پاداش", "text": "نسبت خلق ارزش اقتصادی به هزینه سیاست پاداش است. عدد بزرگ‌تر یعنی به ازای هر واحد هزینه پاداش، خروجی اقتصادی قوی‌تری ساخته شده است."},
    ])


def _render_overview_tab(df: pd.DataFrame) -> None:
    render_section_header("Executive Overview", "مرور مدیریتی سناریو")
    left, right = st.columns([2.1, 1.0], gap="large")
    with left:
        c1, c2 = st.columns(2)
        with c1:
            fig = make_metric_figure(df, "cumulative_reward", "پاداش تجمعی", color=PALETTE["amber"])
            render_plotly_with_selection(fig, key="ov_cum_reward")
            update_chart_context(None, "پاداش تجمعی", st.session_state.get("scenario_label"), df["cumulative_reward"])
        with c2:
            fig = make_metric_figure(df, "cumulative_eva", "EVA تجمعی", color=PALETTE["primary"])
            render_plotly_with_selection(fig, key="ov_cum_eva")
            update_chart_context(None, "EVA تجمعی", st.session_state.get("scenario_label"), df["cumulative_eva"])
        c3, c4 = st.columns(2)
        with c3:
            fig = make_metric_figure(df, "total_vol", "تراز کل منابع", color=PALETTE["violet"])
            render_plotly_with_selection(fig, key="ov_total_vol")
        with c4:
            fig = make_compare_figure(df, "inflow_total", "outflow", "جریان ورودی در برابر خروجی", PALETTE["teal"], PALETTE["red"])
            render_plotly_with_selection(fig, key="ov_inout")
    with right:
        render_interpretation_panel()
        st.markdown('<div class="alert-box alert-blue">در این نما، شاخص‌های کلی، کیفیت خلق ارزش، و پایداری سناریو در یک قاب فشرده دیده می‌شود.</div>', unsafe_allow_html=True)
        sdf = st.session_state.get("reward_sensitivity_df", pd.DataFrame())
        if isinstance(sdf, pd.DataFrame) and not sdf.empty:
            st.markdown(f'<div class="alert-box alert-teal">{_reward_sensitivity_summary_text(sdf)}</div>', unsafe_allow_html=True)
        render_debug_table(df[["week", "total_vol", "eva", "weekly_cost", "motivation", "lsi"]], label="داده کلان سناریو")


def _render_financial_tab(df: pd.DataFrame) -> None:
    render_section_header("Financial Performance", "عملکرد مالی و کارایی پاداش")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_metric_figure(df, "cumulative_eva", "EVA تجمعی", PALETTE["primary"]), key="fin_cum_eva")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "cumulative_reward", "پاداش تجمعی", PALETTE["amber"]), key="fin_cum_reward")
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(make_metric_figure(df, "weekly_cost", "هزینه هفتگی سیاست", PALETTE["red"], kind="bar"), key="fin_weekly_cost")
    with r2c2:
        render_plotly_with_selection(make_metric_figure(df, "reward_roi_series", "بازگشت سرمایه پاداش", PALETTE["teal"]), key="fin_roi")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        render_plotly_with_selection(make_metric_figure(df, "resource_growth", "رشد تجمعی منابع", PALETTE["violet"]), key="fin_resource_growth")
    with r3c2:
        render_plotly_with_selection(make_compare_figure(df, "inflow_total", "outflow", "ورودی در برابر خروجی", PALETTE["teal"], PALETTE["red"]), key="fin_flow_compare")


def _render_behavioral_tab(df: pd.DataFrame) -> None:
    render_section_header("Behavioral Dynamics", "دینامیک رفتاری منابع انسانی")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_compare_figure(df, "motivation", "burnout", "انگیزه در برابر فرسودگی", PALETTE["violet"], PALETTE["amber"]), key="beh_mot_burn")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "effort", "ضریب تلاش مؤثر", PALETTE["teal"]), key="beh_effort")
    compare_ratio_df = df.assign(
        expected_reward_ratio=df.get("expected_reward", pd.Series(np.zeros(len(df)))),
        actual_reward_ratio=df.get("reward_ratio", pd.Series(np.zeros(len(df)))),
    )
    compare_amount_df = df.assign(
        expected_reward_signal=df.get("expected_reward_amount", pd.Series(np.zeros(len(df)))),
        actual_reward_signal=df.get("payout_total", pd.Series(np.zeros(len(df)))),
    )
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(
            make_compare_figure(compare_ratio_df, "expected_reward_ratio", "actual_reward_ratio", "انتظار نسبتی در برابر تحقق نسبتی پاداش", PALETTE["indigo"], PALETTE["teal"]),
            key="beh_reward_ratio_gap",
        )
    with r2c2:
        render_plotly_with_selection(
            make_compare_figure(compare_amount_df, "expected_reward_signal", "actual_reward_signal", "پاداش انتظاری ریالی در برابر تخصیص‌یافته", PALETTE["indigo"], PALETTE["teal"]),
            key="beh_reward_amount_gap",
        )
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        monthly = monthly_average_motivation(df)
        if monthly.empty:
            monthly = pd.DataFrame({"week": [], "motivation": []})
        else:
            monthly = monthly.rename(columns={"month": "week", "avg_motivation": "motivation"})
        render_plotly_with_selection(make_metric_figure(monthly, "motivation", "میانگین ماهانه انگیزه", PALETTE["primary"]), key="beh_monthly_mot")
    with r3c2:
        if "reward_signal_intensity" in df.columns:
            render_plotly_with_selection(make_metric_figure(df, "reward_signal_intensity", "شدت سیگنال پاداش", PALETTE["amber"]), key="beh_reward_signal")
        else:
            render_plotly_with_selection(make_metric_figure(df, "pressure", "فشار عملیاتی", PALETTE["red"]), key="beh_pressure_fallback")


def _render_liquidity_tab(df: pd.DataFrame) -> None:
    render_section_header("Liquidity & Risk", "نقدینگی، ریسک، و فشار عملیاتی")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_metric_figure(df, "lsi", "شاخص تنش نقدینگی", PALETTE["red"]), key="risk_lsi")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "portfolio_cof", "هزینه تمام‌شده پول", PALETTE["amber"]), key="risk_cof")
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(make_metric_figure(df, "inflow_cannibal", "کانیبالیزیشن هفتگی", PALETTE["amber"], kind="bar"), key="risk_cannibal")
    with r2c2:
        render_plotly_with_selection(make_compare_figure(df, "pressure", "churn_rate", "فشار در برابر نرخ ریزش", PALETTE["red"], PALETTE["indigo"]), key="risk_pressure")
    c1, c2, c3 = st.columns(3)
    lsi = float(st.session_state.micro_kpis.get("_peak_lsi", 0.0))
    c1.markdown(f'<div class="alert-box {"alert-red" if lsi > 0.55 else "alert-amber" if lsi > CONSTS.LSI_THRESHOLD else "alert-teal"}">LSI پیک برابر با {lsi:.2f} ثبت شده است.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="alert-box alert-blue">ترکیب جذب و فشار خروج باید هم‌زمان پایش شود تا ظاهر رشد با فرسایش نقدینگی همراه نشود.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="alert-box alert-amber">در صورت افزایش کانیبالیزیشن، کیفیت رشد و اصالت ورودی باید بازبینی شود.</div>', unsafe_allow_html=True)


def _render_branch_tab() -> None:
    render_section_header("Branch Diagnostics", "تحلیل شعب، منطقه، و سطح عملکرد")
    branch_perf = st.session_state.get("branch_perf_df")
    if branch_perf is None or len(branch_perf) == 0:
        st.info("برای تحلیل شعب، داده کافی موجود نیست.")
        return
    left, right = st.columns([2.2, 1.0], gap="large")
    with left:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            render_plotly_with_selection(make_iran_branch_map(branch_perf, title="نقشه عملکرد شعب"), key="branch_map")
        with r1c2:
            region_eva = branch_perf.groupby("region", as_index=False)["total_eva"].mean().sort_values("total_eva", ascending=False)
            region_eva = region_eva.rename(columns={"region": "week", "total_eva": "value"})
            fig = go.Figure(go.Bar(x=region_eva["week"], y=region_eva["value"], marker_color=PALETTE["primary"]))
            fig.update_layout(
                title=dict(text="به تفکیک منطقه EVA میانگین", x=0.98, xanchor="right"),
                paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=350, margin=dict(l=24, r=12, t=48, b=24)
            )
            fig.update_yaxes(gridcolor="#E9EEF7")
            render_plotly_with_selection(fig, key="branch_region_eva")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            tier_perf = branch_perf.groupby("tier", as_index=False)["total_eva"].sum().rename(columns={"tier": "week", "total_eva": "value"})
            fig = go.Figure(go.Bar(x=tier_perf["week"], y=tier_perf["value"], marker_color=PALETTE["teal"]))
            fig.update_layout(
                title=dict(text="عملکرد به تفکیک سطح شعبه", x=0.98, xanchor="right"),
                paper_bgcolor=PALETTE["panel"], plot_bgcolor=PALETTE["panel"], height=320, margin=dict(l=24, r=12, t=48, b=24)
            )
            fig.update_yaxes(gridcolor="#E9EEF7")
            render_plotly_with_selection(fig, key="branch_tier_perf")
        with r2c2:
            with st.expander("فیلتر داده", expanded=False):
                region_filter = st.multiselect("منطقه", sorted(branch_perf["region"].astype(str).unique().tolist()), default=sorted(branch_perf["region"].astype(str).unique().tolist()), key="branch_region_filter")
            filtered = branch_perf[branch_perf["region"].astype(str).isin(region_filter)] if region_filter else branch_perf
            st.dataframe(filtered[["branch_id", "branch_name", "region", "tier", "total_eva", "growth_pct", "avg_lsi"]], use_container_width=True, height=340)
    with right:
        render_branch_detail_panel(branch_perf)
        top_risk = branch_perf.sort_values(["performance_band", "avg_lsi"], ascending=[True, False]).head(4)
        st.dataframe(top_risk[["branch_name", "region", "total_eva"]], use_container_width=True, height=210)


def _render_scenario_tab() -> None:
    render_section_header("Scenario Operations", "کنترل سناریو و مداخله عملیاتی")
    _sync_scenario_form_state(force=bool(st.session_state.pop("_force_widget_sync", False)))
    left, right = st.columns([1.5, 1.0], gap="large")
    with left:
        with st.form("scenario_controls_form"):
            st.markdown('<div class="scenario-form-shell"><div class="panel-card"><div class="section-caption">لایه مدیریتی کیفی</div><div class="section-title" style="margin-top:0.2rem;">اهرم‌های سریع برای مدیران</div><div class="small-muted" style="margin-top:0.35rem;">عدد ۳ حالت خنثی است و مقادیر ۱ تا ۵ شدت مداخله را نشان می‌دهد.</div><div class="exec-grid-note">برای سناریوهای مدیران، ابتدا از همین ۶ اهرم استفاده شود و فقط در صورت نیاز به بخش تنظیمات عددی مراجعه شود.</div></div>', unsafe_allow_html=True)
            row1 = st.columns(3)
            for col, lever_key in zip(row1, ["growth_intensity", "reward_intensity", "growth_quality"]):
                with col:
                    _render_qual_lever_card(lever_key)
            row2 = st.columns(3)
            for col, lever_key in zip(row2, ["liquidity_conservatism", "target_execution_pressure", "human_support"]):
                with col:
                    _render_qual_lever_card(lever_key)

            with st.expander("پنل پیشرفته عددی", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    meta = BASE_META["casa_ratio"]
                    st.slider(meta[0], float(meta[2]), float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["casa_ratio"], help=PARAM_HELP["casa_ratio"])
                    meta = BASE_META["initial_motivation"]
                    st.slider(meta[0], float(meta[2]), float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["initial_motivation"], help=PARAM_HELP["initial_motivation"])
                    meta = BASE_META["regional_difficulty"]
                    st.slider(meta[0], float(meta[2]), float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["regional_difficulty"], help=PARAM_HELP["regional_difficulty"])
                    meta = BASE_META["base_churn_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.4f", key=NUMERIC_WIDGET_KEYS["base_churn_rate"], help=PARAM_HELP["base_churn_rate"])
                with c2:
                    meta = BASE_META["total_target"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["total_target"], help=PARAM_HELP["total_target"])
                    meta = POLICY_META["reward_unit_value"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["reward_unit_value"], help=PARAM_HELP["reward_unit_value"])
                    meta = POLICY_META["max_total_budget"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["max_total_budget"], help=PARAM_HELP["max_total_budget"])
                    meta = OP_META["exogenous_inflow_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.4f", key=NUMERIC_WIDGET_KEYS["exogenous_inflow_rate"], help=PARAM_HELP["exogenous_inflow_rate"])
                with c3:
                    meta = POLICY_META["reward_alpha"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["reward_alpha"], help=PARAM_HELP["reward_alpha"])
                    meta = POLICY_META["reward_midpoint"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.2f", key=NUMERIC_WIDGET_KEYS["reward_midpoint"], help=PARAM_HELP["reward_midpoint"])
                    meta = POLICY_META["cannibal_sensitivity"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["cannibal_sensitivity"], help=PARAM_HELP["cannibal_sensitivity"])
                    meta = POLICY_META["concentration_penalty_thresh"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["concentration_penalty_thresh"], help=PARAM_HELP["concentration_penalty_thresh"])
                with c4:
                    meta = POLICY_META["escrow_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["escrow_rate"], help=PARAM_HELP["escrow_rate"])
                    meta = POLICY_META["attraction_block_size"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["attraction_block_size"], help=PARAM_HELP["attraction_block_size"])
                    meta = OP_META["retention_period_weeks"]
                    st.number_input(meta[0], min_value=int(meta[2]), max_value=int(meta[3]), step=int(meta[4]), key=NUMERIC_WIDGET_KEYS["retention_period_weeks"], help=PARAM_HELP["retention_period_weeks"])
                    meta = OP_META["motivation_decay_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.3f", key=NUMERIC_WIDGET_KEYS["motivation_decay_rate"], help=PARAM_HELP["motivation_decay_rate"])
                    meta = OP_META["burnout_recovery_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.3f", key=NUMERIC_WIDGET_KEYS["burnout_recovery_rate"], help=PARAM_HELP["burnout_recovery_rate"])
                g1, g2, g3, g4 = st.columns(4)
                with g1:
                    st.checkbox("گیت سودآوری", key=BOOL_WIDGET_KEYS["use_profit_gate"], help=PARAM_HELP["use_profit_gate"])
                with g2:
                    st.checkbox("گیت رشد", key=BOOL_WIDGET_KEYS["use_growth_gate"], help=PARAM_HELP["use_growth_gate"])
                with g3:
                    st.checkbox("گیت هدف", key=BOOL_WIDGET_KEYS["use_target_gate"], help=PARAM_HELP["use_target_gate"])
                with g4:
                    st.checkbox("Liquidity override", key=BOOL_WIDGET_KEYS["enable_liquidity_override"], help=PARAM_HELP["enable_liquidity_override"])

            submitted = st.form_submit_button("اعمال و اجرای مجدد", type="primary")
        if submitted:
            for key, widget_key in QUAL_WIDGET_KEYS.items():
                st.session_state[key] = int(st.session_state.get(widget_key, QUAL_META[key][1]))
            for key, widget_key in NUMERIC_WIDGET_KEYS.items():
                st.session_state[key] = st.session_state.get(widget_key, st.session_state.get(key))
            for key, widget_key in BOOL_WIDGET_KEYS.items():
                st.session_state[key] = bool(st.session_state.get(widget_key, False))
            base_snapshot = _collect_base_snapshot_from_widgets()
            effective = apply_qualitative_levers_to_state(st.session_state, base_snapshot)
            st.session_state["last_effective_params"] = {key: effective.get(key) for key in [
                "reward_unit_value", "max_total_budget", "reward_alpha", "escrow_rate",
                "exogenous_inflow_rate", "attraction_block_size", "casa_ratio",
                "total_target", "initial_motivation", "motivation_decay_rate",
                "burnout_recovery_rate", "cannibal_sensitivity", "concentration_penalty_thresh",
            ]}
            st.session_state["scenario_label"] = _current_scenario_name()
            _run_micro_core()
            _store_trace_payload(base_snapshot=base_snapshot, effective=effective)
            _run_macro_core()
            st.success("سناریو به‌روزرسانی شد.")
    with right:
        kpis = st.session_state.get("micro_kpis", {})
        recommendation = "افزایش شدت جذب و حفظ کنترل نقدینگی" if kpis.get("_net_growth_pct", 0.0) <= 0 else "تداوم رشد با پایش نزدیک تنش نقدینگی"
        st.markdown('<div class="panel-card" style="margin-bottom:0.65rem;"><div class="section-caption">جمع‌بندی مداخله</div><div class="section-title" style="margin-top:0.16rem;">تصویر فشرده اهرم‌ها</div><div class="small-muted" style="margin-top:0.3rem;">سطح هر اهرم و اولین اثر مورد انتظار آن در یک قاب فشرده دیده می‌شود.</div></div>', unsafe_allow_html=True)
        _render_lever_summary_stack()
        _render_trace_panel()
        st.markdown(f'<div class="alert-box alert-blue">پیشنهاد عملیاتی: {recommendation}</div>', unsafe_allow_html=True)
        st.markdown('<div class="alert-box alert-amber">اهرم‌های کیفی روی snapshot پایه سناریو اعمال می‌شوند و از انباشته‌شدن خطاهای تنظیمی جلوگیری می‌کنند.</div>', unsafe_allow_html=True)
        st.markdown('<div class="alert-box alert-teal">پنل عددی پیشرفته مبنای محاسبه را نگه می‌دارد و لایه مدیریتی فقط روی همان مبنا map می‌شود.</div>', unsafe_allow_html=True)
    _render_single_lever_workspace()


def _render_debug_tab() -> None:
    render_section_header("Data & Debug", "جداول خام و خروجی‌های بررسی")
    micro_df = st.session_state.get("micro_df", pd.DataFrame())
    macro_df = st.session_state.get("macro_result_df", pd.DataFrame())
    branch_df = st.session_state.get("branch_perf_df", pd.DataFrame())
    trace_payload = st.session_state.get("trace_payload") or {}
    if trace_payload:
        render_debug_table(pd.DataFrame([trace_payload.get("meta", {})]), "فراداده اجرای آخر")
        render_debug_table(trace_payload.get("assertion_df", pd.DataFrame()), "کنترل‌های assertion اجرای آخر")
        render_debug_table(trace_payload.get("params_df", pd.DataFrame()), "نگاشت snapshot به پارامترهای مؤثر")
        render_debug_table(trace_payload.get("signal_df", pd.DataFrame()), "هشت هفته آخر سیگنال‌های پاداش و فشار")
    active_lab_payload = st.session_state.get("active_single_lever_payload") or {}
    if active_lab_payload:
        render_debug_table(pd.DataFrame([active_lab_payload.get("summary", {})]), f"خلاصه لنز تحلیلی اجرای جاری | {QUAL_META.get(active_lab_payload.get("lever_key"), ("اهرم",))[0]}")
        render_debug_table(active_lab_payload.get("detail_table", pd.DataFrame()), "جدول شاخص‌های برجسته اهرم فعال")
    render_debug_table(micro_df, "خروجی سناریوی خرد")
    render_debug_table(macro_df, "خروجی سناریوی کلان")
    render_debug_table(branch_df, "خروجی شعب")


def main() -> None:
    inject_shell_css()
    ensure_session_state()
    _apply_pending_loaded_scenario()
    _ensure_live_state()

    if not st.session_state.get("scenario_label_input"):
        st.session_state["scenario_label_input"] = st.session_state.get("scenario_label", "سناریوی فعال متعادل")
    micro_df = _safe_saved_df()
    kpis = st.session_state.get("micro_kpis", compute_kpis(micro_df))
    scenario_label = st.session_state.get("scenario_label_input", st.session_state.get("scenario_label", "سناریوی فعال متعادل"))

    layout_cols = st.columns([1.05, 8.95], gap="large")
    with layout_cols[0]:
        _render_left_rail()
    with layout_cols[1]:
        render_top_strip(kpis, scenario_label)
        if st.session_state.get("_loaded_scenario_notice"):
            st.success(st.session_state.pop("_loaded_scenario_notice"))
        actions = st.columns([1.08, 1.08, 2.05], gap="medium")
        with actions[0]:
            if st.button("اجرای سناریو", key="top_run", type="primary"):
                _run_micro_core()
                _run_macro_core()
                micro_df = _safe_saved_df()
                kpis = st.session_state.get("micro_kpis", compute_kpis(micro_df))
        with actions[1]:
            if st.button("ذخیره سناریو", key="top_save"):
                save_current_scenario(_current_scenario_name(), st.session_state)
                st.success("سناریو ذخیره شد.")
        with actions[2]:
            st.text_input("نام سناریوی فعال", key="scenario_label_input", help=PARAM_HELP["scenario_label"])
            st.session_state["scenario_label"] = st.session_state.get("scenario_label_input", st.session_state.get("scenario_label", "scenario"))
        _render_kpi_and_gauges()
        _render_saved_scenarios_strip()

        tabs = st.tabs(TAB_NAMES)
        with tabs[0]:
            _render_overview_tab(micro_df)
        with tabs[1]:
            _render_financial_tab(micro_df)
        with tabs[2]:
            _render_behavioral_tab(micro_df)
        with tabs[3]:
            _render_liquidity_tab(micro_df)
        with tabs[4]:
            _render_branch_tab()
        with tabs[5]:
            _render_scenario_tab()
        with tabs[6]:
            _render_debug_tab()


# ====== v13 dynamic bundle + lever compare overrides ======
TAB_NAMES = [
    "Executive Overview",
    "Financial Performance",
    "Behavioral Dynamics",
    "Liquidity & Risk",
    "Branch Diagnostics",
    "Scenario Operations",
    "Bundle Narrative",
    "Data & Debug",
]

TAB_HELPERS: Dict[str, List[Dict[str, str]]] = {
    "Executive Overview": [
        {"title": "الان چه چیزی دیده می‌شود؟", "text": "این تب خلاصه مدیریتی اجرای زنده سناریوی ترکیبی فعلی را نشان می‌دهد، نه یک سناریوی فرضی از پیش‌ساخته."},
        {"title": "چرا مهم است؟", "text": "اگر اسلایدرها را عوض کنید و اجرای مجدد بزنید، همین نما باید بلافاصله تفاوت خلق ارزش، رشد و کیفیت جریان‌ها را نشان دهد."},
        {"title": "چطور بخوانیم؟", "text": "اول پاداش تجمعی و EVA را ببینید، بعد مسیر منابع و خالص جریان ورودی را کنار هم بخوانید تا trade-off سناریو روشن شود."},
    ],
    "Financial Performance": [
        {"title": "فوکوس تب", "text": "این تب برای خواندن کارایی اقتصادی bundle فعلی است: EVA، هزینه سیاست، ROI، و رشد تجمعی منابع."},
        {"title": "نشانه خوب", "text": "اگر EVA، رشد منابع، و ROI هم‌زمان بالا بمانند، سناریو از منظر مالی قابل‌دفاع‌تر است."},
        {"title": "نشانه هشدار", "text": "اگر هزینه پاداش خیلی تند بالا برود ولی EVA یا رشد منابع پاسخ کافی ندهد، سیاست از نظر مالی تحت فشار است."},
    ],
    "Behavioral Dynamics": [
        {"title": "فوکوس تب", "text": "این تب نشان می‌دهد bundle فعلی با انگیزش، فرسودگی، تلاش، و تحقق پاداش چه می‌کند."},
        {"title": "نشانه خوب", "text": "انگیزش پایدار، effort بالا، و فرسودگی کنترل‌شده یعنی سناریو روی نیروی انسانی بیش‌ازحد خشن نیست."},
        {"title": "نشانه هشدار", "text": "اگر فشار و فرسودگی بالا برود اما رشد خالص یا پاداش محقق‌شده جهش نکند، سیاست از منظر انسانی ناکارا می‌شود."},
    ],
    "Liquidity & Risk": [
        {"title": "فوکوس تب", "text": "این تب سمت بانکی سناریو را می‌خواند: LSI، CASA، CoF و نسبت جریان‌های ارگانیک و جابه‌جاشده."},
        {"title": "نشانه خوب", "text": "رشد با LSI کنترل‌شده و CoF قابل‌تحمل یعنی سیاست از نظر نقدینگی قابل‌پشتیبانی‌تر است."},
        {"title": "نشانه هشدار", "text": "اگر رشد دیده می‌شود اما LSI، CoF، یا سهم کانیبالیزیشن زیاد می‌شود، کیفیت سناریو پایین آمده است."},
    ],
    "Scenario Operations": [
        {"title": "منطق این تب", "text": "بالای صفحه سناریوی ترکیبی زنده را می‌سازید. پایین صفحه، با کلیک روی هر اهرم، فقط همان اهرم را در سه سطح ضعیف، متوسط و قوی مقایسه می‌کنید."},
        {"title": "نکته مهم", "text": "پنل پایین سناریوی زنده را عوض نمی‌کند. فقط یک مقایسه تحلیلی حول همان اهرم روی بستر وضعیت جاری انجام می‌دهد."},
        {"title": "چطور استفاده شود؟", "text": "اول bundle دلخواه را بسازید و اجرا کنید. بعد روی اهرم موردنظر کلیک کنید تا معلوم شود اگر فقط همان اهرم پایین یا بالا برود، چه تغییری دیده می‌شود."},
    ],
    "Bundle Narrative": [
        {"title": "هدف تب", "text": "این تب با زبان محاوره‌ای و مدیریتی توضیح می‌دهد بسته فعلی از چه ترکیب اهرم‌هایی ساخته شده و چه پیامدهایی ایجاد کرده است."},
        {"title": "فایده", "text": "برای جلسه با مدیران، این بخش کمک می‌کند خروجی عددی را به زبان تصمیم و عمل ترجمه کنید."},
        {"title": "خوانش سریع", "text": "اول ترکیب اهرم‌ها را بخوانید، بعد پیامدهای رشد، نقدینگی، رفتار شعب و ریسک را کنار هم ببینید."},
    ],
}


def _policy_chips() -> List[Dict[str, str]]:
    chips: List[Dict[str, str]] = []
    for key in LEVER_ORDER:
        chips.append({"label": QUAL_META[key][0], "value": qualitative_level_label(key, int(st.session_state.get(key, QUAL_META[key][1])))})
    return chips


def _render_tab_context(tab_name: str, note: str) -> None:
    render_policy_context_strip(
        scenario_label=st.session_state.get("scenario_label", "سناریوی فعال"),
        chips=_policy_chips(),
        note=note,
    )
    render_helper_cards(TAB_HELPERS.get(tab_name, []))


def _three_level_cards_from_payload(payload: Dict[str, Any], lever_key: str) -> List[Dict[str, Any]]:
    sdf = payload.get("summary_df", pd.DataFrame())
    cards: List[Dict[str, Any]] = []
    show_metrics = SINGLE_LEVER_LAB_CONFIG[lever_key].get("cards_metrics", [])[:4]
    for level in [1, 3, 5]:
        row_df = sdf.loc[sdf["level"] == level]
        if row_df.empty:
            continue
        row = row_df.iloc[0]
        cards.append({
            "level": level,
            "caption": "سطح مرجع اهرم",
            "title": row.get("label", f"سطح {level}"),
            "note": row.get("note", ""),
            "metrics": [{"label": label, "value": format_lab_metric_value(metric, row.get(metric, 0.0))} for metric, label in show_metrics],
        })
    return cards


def _make_single_lever_line_figure_three(payload: Dict[str, Any], metric: str, title: str, axis_label: str, scale: float = 1.0) -> go.Figure:
    fig = go.Figure()
    palette = {1: PALETTE["amber"], 3: PALETTE["primary"], 5: PALETTE["teal"]}
    series_map = payload.get("series", {})
    for level in [1, 3, 5]:
        df = series_map.get(level)
        if df is None or getattr(df, "empty", True) or metric not in df.columns:
            continue
        y = df[metric].astype(float) / (scale if abs(scale) > 1e-12 else 1.0)
        fig.add_trace(go.Scatter(
            x=df.get("week", pd.Series(np.arange(1, len(df) + 1))),
            y=y,
            mode="lines",
            name=qualitative_level_label(payload["lever_key"], level),
            line=dict(color=palette[level], width=2.7),
        ))
    fig.update_layout(
        title=dict(text=title, x=0.98, xanchor="right"),
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        height=315,
        margin=dict(l=18, r=10, t=52, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.01),
    )
    fig.update_xaxes(title="هفته", gridcolor="#E9EEF7")
    fig.update_yaxes(title=axis_label, gridcolor="#E9EEF7")
    return fig


def _render_single_lever_compare_panel() -> None:
    render_section_header("Single-Lever Lab", "مقایسه تک‌اهرم روی بستر سناریوی ترکیبی جاری")
    st.markdown('<div class="lever-button-note">با انتخاب هر اهرم، فقط پنل پایین به‌روز می‌شود و همان اهرم را در سه سطح ضعیف، متوسط و قوی روی بستر سناریوی ترکیبی فعلی مقایسه می‌کند.</div>', unsafe_allow_html=True)
    btn_cols = st.columns(6, gap="small")
    for idx, key in enumerate(LEVER_ORDER):
        label = QUAL_META[key][0]
        level = qualitative_level_label(key, int(st.session_state.get(key, QUAL_META[key][1])))
        button_type = "primary" if st.session_state.get("active_lever_lab", "reward_intensity") == key else "secondary"
        if btn_cols[idx].button(f"{label}\n{level}", key=f"lever_pick_{key}", type=button_type):
            st.session_state["active_lever_lab"] = key
    selected = _active_lever_key()
    payload = _get_single_lever_payload(selected)
    st.session_state["active_single_lever_payload"] = payload
    render_policy_context_strip(
        scenario_label=f"لنز فعال: {QUAL_META[selected][0]}",
        chips=[
            {"label": "سطح جاری", "value": qualitative_level_label(selected, int(st.session_state.get(selected, 3)))},
            {"label": "زیرنویس", "value": qualitative_lever_subtitle(selected)},
        ],
        note="در این قاب، فقط اهرم انتخاب‌شده بین سه سطح مرجع جابه‌جا می‌شود و سایر اهرم‌ها همان سطح bundle فعلی را حفظ می‌کنند.",
    )
    render_level_compare_cards(_three_level_cards_from_payload(payload, selected), active_level=int(st.session_state.get(selected, 3)))
    render_lab_badge_row(_build_single_lever_badges(selected, payload["summary_df"].loc[payload["summary_df"]["level"] == int(st.session_state.get(selected, 3))].iloc[0] if (payload["summary_df"]["level"] == int(st.session_state.get(selected, 3))).any() else payload["summary_df"].loc[payload["summary_df"]["level"] == 3].iloc[0], payload["summary_df"].loc[payload["summary_df"]["level"] == 3].iloc[0]))
    st.markdown(f'<div class="lab-verdict">{_esc(payload.get("verdict", ""))}</div>', unsafe_allow_html=True)
    charts = payload["config"].get("line_charts", [])
    for idx in range(0, len(charts), 3):
        cols = st.columns(3, gap="large")
        for inner in range(3):
            if idx + inner >= len(charts):
                continue
            metric, title, axis_label, scale = charts[idx + inner]
            with cols[inner]:
                render_plotly_with_selection(_make_single_lever_line_figure_three(payload, metric, title, axis_label, scale), key=f"slab_{selected}_{metric}")
    table_df = payload.get("comparison_table", pd.DataFrame())
    if isinstance(table_df, pd.DataFrame) and not table_df.empty:
        st.dataframe(table_df, use_container_width=True, height=260)


def _render_overview_tab(df: pd.DataFrame) -> None:
    render_section_header("Executive Overview", "مرور مدیریتی سناریوی ترکیبی جاری")
    _render_tab_context("Executive Overview", "نمودارهای این تب اجرای زنده bundle فعلی را نشان می‌دهند. هر اهرم در سطح فعلی خود در این run مشارکت دارد.")
    left, right = st.columns([2.1, 1.0], gap="large")
    with left:
        c1, c2 = st.columns(2)
        with c1:
            fig = make_metric_figure(df, "cumulative_reward", "پاداش تجمعی", color=PALETTE["amber"])
            render_plotly_with_selection(fig, key="ov_cum_reward")
        with c2:
            fig = make_metric_figure(df, "cumulative_eva", "EVA تجمعی", color=PALETTE["primary"])
            render_plotly_with_selection(fig, key="ov_cum_eva")
        c3, c4 = st.columns(2)
        with c3:
            fig = make_metric_figure(df, "total_vol", "تراز کل منابع", color=PALETTE["violet"])
            render_plotly_with_selection(fig, key="ov_total_vol")
        with c4:
            fig = make_compare_figure(df, "inflow_total", "outflow", "جریان ورودی در برابر خروجی", PALETTE["teal"], PALETTE["red"])
            render_plotly_with_selection(fig, key="ov_inout")
    with right:
        render_interpretation_panel()
        st.markdown('<div class="alert-box alert-blue">در این نما، شاخص‌های کلی، کیفیت خلق ارزش، و پایداری bundle فعلی در یک قاب فشرده دیده می‌شود.</div>', unsafe_allow_html=True)
        render_debug_table(df[[c for c in ["week", "total_vol", "eva", "weekly_cost", "motivation", "lsi"] if c in df.columns]], label="داده خلاصه سناریوی جاری")


def _render_financial_tab(df: pd.DataFrame) -> None:
    render_section_header("Financial Performance", "عملکرد مالی سناریوی ترکیبی جاری")
    _render_tab_context("Financial Performance", "این تب عملکرد مالی سناریوی ترکیبی فعلی را نشان می‌دهد. هر تغییری در اسلایدرها باید پس از اجرای مجدد، همین نمودارها را جابه‌جا کند.")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_metric_figure(df, "cumulative_eva", "EVA تجمعی", PALETTE["primary"]), key="fin_cum_eva")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "cumulative_reward", "پاداش تجمعی", PALETTE["amber"]), key="fin_cum_reward")
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(make_metric_figure(df, "weekly_cost", "هزینه هفتگی سیاست", PALETTE["red"], kind="bar"), key="fin_weekly_cost")
    with r2c2:
        render_plotly_with_selection(make_metric_figure(df, "reward_roi_series", "بازگشت سرمایه پاداش", PALETTE["teal"]), key="fin_roi")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        render_plotly_with_selection(make_metric_figure(df, "resource_growth", "رشد تجمعی منابع", PALETTE["violet"]), key="fin_resource_growth")
    with r3c2:
        render_plotly_with_selection(make_compare_figure(df, "inflow_total", "outflow", "ورودی در برابر خروجی", PALETTE["teal"], PALETTE["red"]), key="fin_flow_compare")


def _render_behavioral_tab(df: pd.DataFrame) -> None:
    render_section_header("Behavioral Dynamics", "دینامیک رفتاری سناریوی ترکیبی جاری")
    _render_tab_context("Behavioral Dynamics", "این تب نشان می‌دهد bundle فعلی با انگیزش، فرسودگی، تلاش و تحقق پاداش چه کرده است.")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_compare_figure(df, "motivation", "burnout", "انگیزه در برابر فرسودگی", PALETTE["violet"], PALETTE["amber"]), key="beh_mot_burn")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "effort", "ضریب تلاش مؤثر", PALETTE["teal"]), key="beh_effort")
    compare_ratio_df = df.assign(
        expected_reward_ratio=df.get("expected_reward", pd.Series(np.zeros(len(df)))),
        actual_reward_ratio=df.get("reward_ratio", pd.Series(np.zeros(len(df)))),
    )
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(make_compare_figure(compare_ratio_df, "expected_reward_ratio", "actual_reward_ratio", "انتظار پاداش در برابر تحقق پاداش", PALETTE["primary"], PALETTE["amber"]), key="beh_reward_ratio")
    with r2c2:
        render_plotly_with_selection(make_metric_figure(df, "reward_signal_intensity", "شدت سیگنال پاداش", PALETTE["amber"]), key="beh_signal")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        render_plotly_with_selection(make_metric_figure(monthly_average_motivation(df), "monthly_avg_motivation", "میانگین ماهانه انگیزش", PALETTE["violet"], x_col="month"), key="beh_monthly_mot")
    with r3c2:
        render_plotly_with_selection(make_metric_figure(df, "pressure", "فشار عملیاتی", PALETTE["red"]), key="beh_pressure")


def _render_liquidity_tab(df: pd.DataFrame) -> None:
    render_section_header("Liquidity & Risk", "نقدینگی، ریسک، و کیفیت رشد در سناریوی ترکیبی جاری")
    _render_tab_context("Liquidity & Risk", "این تب نشان می‌دهد bundle فعلی رشد را با چه هزینه‌ای برای نقدینگی، کیفیت منابع، و ریسک سیستمیک خریده است.")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_with_selection(make_metric_figure(df, "lsi", "شاخص LSI", PALETTE["red"]), key="liq_lsi")
    with r1c2:
        render_plotly_with_selection(make_metric_figure(df, "portfolio_cof", "هزینه تجهیز منابع", PALETTE["amber"]), key="liq_cof")
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_plotly_with_selection(make_compare_figure(df, "inflow_organic", "inflow_cannibal", "جذب ارگانیک در برابر کانیبالیزیشن", PALETTE["teal"], PALETTE["red"]), key="liq_org_can")
    with r2c2:
        df2 = df.copy()
        total = df2.get("inflow_total", pd.Series(np.zeros(len(df2)))).replace(0, np.nan)
        df2["organic_share_pct"] = (df2.get("inflow_organic", 0) / total * 100.0).fillna(0.0)
        render_plotly_with_selection(make_metric_figure(df2, "organic_share_pct", "سهم رشد ارگانیک", PALETTE["teal"]), key="liq_org_share")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        render_plotly_with_selection(make_metric_figure(df, "casa_ratio_series", "سهم CASA", PALETTE["primary"]), key="liq_casa")
    with r3c2:
        render_plotly_with_selection(make_metric_figure(df, "churn_rate", "ریزش منابع", PALETTE["violet"]), key="liq_churn")


def _bundle_narrative_text(df: pd.DataFrame) -> Dict[str, str]:
    k = st.session_state.get("micro_kpis", {})
    levels = {key: qualitative_level_label(key, int(st.session_state.get(key, QUAL_META[key][1]))) for key in LEVER_ORDER}
    intro = (
        f"الان سناریوی ترکیبی جاری با این چیدمان اجرا شده است: شدت رشد در سطح {levels['growth_intensity']}، شدت پاداش در سطح {levels['reward_intensity']}، "
        f"محافظه‌کاری نقدینگی در سطح {levels['liquidity_conservatism']}، فشار هدف و اجرا در سطح {levels['target_execution_pressure']}، "
        f"کیفیت رشد در سطح {levels['growth_quality']} و حمایت انسانی شعب در سطح {levels['human_support']}."
    )
    body = (
        f"خروجی این ترکیب می‌گوید کل EVA به {k.get('کل EVA', '—')} رسیده، هزینه سیاست {k.get('هزینه سیاست', '—')} بوده، "
        f"رشد مانده {k.get('رشد مانده (%)', '—')} ثبت شده و پیک LSI روی {k.get('پیک LSI', '—')} ایستاده است. "
        f"از نظر انسانی هم انگیزه در سطح {k.get('انگیزه', '—')} و فرسودگی در سطح {k.get('فرسودگی', '—')} قرار دارد."
    )
    if float(st.session_state.get('reward_intensity', 3)) >= 4 and float(st.session_state.get('liquidity_conservatism', 3)) <= 3:
        reading = 'ترکیب فعلی بوی یک سیاست رشد-محور با موتور پاداش قوی می‌دهد. یعنی سیستم تلاش کرده با محرک مالی قوی‌تر، جذب و effort را بالا ببرد؛ اما در عوض فشار روی هزینه و ریسک نقدینگی هم بیشتر شده است.'
    elif float(st.session_state.get('liquidity_conservatism', 3)) >= 4:
        reading = 'ترکیب فعلی بیشتر شبیه یک سیاست محافظه‌کارانه و نقدینگی‌محور است. یعنی اولویت روی مهار LSI و حفظ کیفیت منابع قرار گرفته، حتی اگر بخشی از رشد کوتاه‌مدت قربانی شود.'
    elif float(st.session_state.get('human_support', 3)) >= 4:
        reading = 'ترکیب فعلی یک سناریوی انسان‌محورتر ساخته است. یعنی مدل دارد بخشی از کارایی را از مسیر حفظ انگیزش، کنترل فرسودگی، و پایدار نگه‌داشتن effort می‌گیرد.'
    else:
        reading = 'ترکیب فعلی به bundle متعادل نزدیک است. یعنی هیچ اهرمی به‌تنهایی سلطه پیدا نکرده و سیستم بیشتر دنبال تعادل میان رشد، هزینه، رفتار و نقدینگی بوده است.'
    action = 'اگر هدف جلسه مدیران مقایسه bundleهاست، باید همین متن را کنار تب‌های اصلی بخوانید و بعد برای هر اهرم، در پنل پایین Scenario Operations ببینید که ضعیف، متوسط و قوی شدن همان اهرم چه تفاوتی ایجاد می‌کند.'
    return {"intro": intro, "body": body, "reading": reading, "action": action}


def _render_bundle_narrative_tab(df: pd.DataFrame) -> None:
    render_section_header("Bundle Narrative", "روایت مدیریتی و محاوره‌ای سناریوی ترکیبی جاری")
    _render_tab_context("Bundle Narrative", "این تب توضیح می‌دهد که bundle فعلی چرا چنین نتیجه‌ای ساخته و اگر همین ترکیب را ادامه دهید، احتمالاً چه الگوی رفتاری و مالی بیشتری خواهید دید.")
    text = _bundle_narrative_text(df)
    st.markdown(
        f'<div class="narrative-shell"><p class="narrative-p">{_esc(text["intro"])}</p><p class="narrative-p">{_esc(text["body"])}</p><p class="narrative-p"><span class="narrative-key">خوانش مدیریتی:</span> {_esc(text["reading"])}</p><p class="narrative-p"><span class="narrative-key">پیشنهاد استفاده:</span> {_esc(text["action"])}</p></div>',
        unsafe_allow_html=True,
    )


def _render_scenario_tab() -> None:
    render_section_header("Scenario Operations", "کنترل سناریوی ترکیبی و آزمایشگاه تک‌اهرم")
    _render_tab_context("Scenario Operations", "بالا، bundle واقعی را می‌سازید. پایین، فقط همان اهرمی که انتخاب می‌کنید در سه سطح مرجع مقایسه می‌شود.")
    _sync_scenario_form_state(force=bool(st.session_state.pop("_force_widget_sync", False)))
    left, right = st.columns([2.35, 1.2], gap="large")
    with left:
        with st.form("scenario_ops_form"):
            st.markdown('<div class="panel-card" style="margin-bottom:0.72rem;"><div class="section-caption">Quick managerial controls</div><div class="section-title" style="margin-top:0.16rem;">اهرم‌های سریع مدیریتی</div><div class="small-muted" style="margin-top:0.28rem;">لایه اول برای سیاست‌های ترکیبی: سطح اهرم‌ها را تنظیم کنید، اجرا را بزنید، و نتیجه bundle فعلی را در تب‌های اصلی ببینید.</div></div>', unsafe_allow_html=True)
            row1 = st.columns(3, gap="medium")
            row2 = st.columns(3, gap="medium")
            for idx, key in enumerate(QUAL_META.keys()):
                col = row1[idx] if idx < 3 else row2[idx - 3]
                with col:
                    _render_single_lever_card(key)
            with st.expander("پنل عددی پیشرفته", expanded=False):
                st.markdown('<div class="alert-box alert-blue" style="margin-bottom:0.55rem;">این بخش مبنای محاسبه را می‌سازد. اهرم‌های کیفی روی همین مبنا map می‌شوند و هر دو لایه با هم سناریوی ترکیبی نهایی را شکل می‌دهند.</div>', unsafe_allow_html=True)
                c1, c2, c3, c4 = st.columns(4, gap="medium")
                with c1:
                    meta = BASE_META["casa_ratio"]
                    st.slider(meta[0], int(meta[2]), int(meta[3]), step=int(meta[4]), key=NUMERIC_WIDGET_KEYS["casa_ratio"], help=PARAM_HELP["casa_ratio"])
                    meta = BASE_META["initial_motivation"]
                    st.slider(meta[0], int(meta[2]), int(meta[3]), step=int(meta[4]), key=NUMERIC_WIDGET_KEYS["initial_motivation"], help=PARAM_HELP["initial_motivation"])
                    meta = BASE_META["regional_difficulty"]
                    st.slider(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["regional_difficulty"], help=PARAM_HELP["regional_difficulty"])
                    meta = BASE_META["total_target"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["total_target"], help=PARAM_HELP["total_target"])
                with c2:
                    meta = POLICY_META["reward_unit_value"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["reward_unit_value"], help=PARAM_HELP["reward_unit_value"])
                    meta = POLICY_META["max_total_budget"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["max_total_budget"], help=PARAM_HELP["max_total_budget"])
                    meta = OP_META["exogenous_inflow_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.4f", key=NUMERIC_WIDGET_KEYS["exogenous_inflow_rate"], help=PARAM_HELP["exogenous_inflow_rate"])
                with c3:
                    meta = POLICY_META["reward_alpha"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["reward_alpha"], help=PARAM_HELP["reward_alpha"])
                    meta = POLICY_META["reward_midpoint"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.2f", key=NUMERIC_WIDGET_KEYS["reward_midpoint"], help=PARAM_HELP["reward_midpoint"])
                    meta = POLICY_META["cannibal_sensitivity"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["cannibal_sensitivity"], help=PARAM_HELP["cannibal_sensitivity"])
                    meta = POLICY_META["concentration_penalty_thresh"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["concentration_penalty_thresh"], help=PARAM_HELP["concentration_penalty_thresh"])
                with c4:
                    meta = POLICY_META["escrow_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["escrow_rate"], help=PARAM_HELP["escrow_rate"])
                    meta = POLICY_META["attraction_block_size"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), key=NUMERIC_WIDGET_KEYS["attraction_block_size"], help=PARAM_HELP["attraction_block_size"])
                    meta = OP_META["retention_period_weeks"]
                    st.number_input(meta[0], min_value=int(meta[2]), max_value=int(meta[3]), step=int(meta[4]), key=NUMERIC_WIDGET_KEYS["retention_period_weeks"], help=PARAM_HELP["retention_period_weeks"])
                    meta = OP_META["motivation_decay_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.3f", key=NUMERIC_WIDGET_KEYS["motivation_decay_rate"], help=PARAM_HELP["motivation_decay_rate"])
                    meta = OP_META["burnout_recovery_rate"]
                    st.number_input(meta[0], min_value=float(meta[2]), max_value=float(meta[3]), step=float(meta[4]), format="%.3f", key=NUMERIC_WIDGET_KEYS["burnout_recovery_rate"], help=PARAM_HELP["burnout_recovery_rate"])
                g1, g2, g3, g4 = st.columns(4)
                with g1:
                    st.checkbox("گیت سودآوری", key=BOOL_WIDGET_KEYS["use_profit_gate"], help=PARAM_HELP["use_profit_gate"])
                with g2:
                    st.checkbox("گیت رشد", key=BOOL_WIDGET_KEYS["use_growth_gate"], help=PARAM_HELP["use_growth_gate"])
                with g3:
                    st.checkbox("گیت هدف", key=BOOL_WIDGET_KEYS["use_target_gate"], help=PARAM_HELP["use_target_gate"])
                with g4:
                    st.checkbox("Liquidity override", key=BOOL_WIDGET_KEYS["enable_liquidity_override"], help=PARAM_HELP["enable_liquidity_override"])
            submitted = st.form_submit_button("اعمال و اجرای مجدد", type="primary")
        if submitted:
            for key, widget_key in QUAL_WIDGET_KEYS.items():
                st.session_state[key] = int(st.session_state.get(widget_key, QUAL_META[key][1]))
            for key, widget_key in NUMERIC_WIDGET_KEYS.items():
                st.session_state[key] = st.session_state.get(widget_key, st.session_state.get(key))
            for key, widget_key in BOOL_WIDGET_KEYS.items():
                st.session_state[key] = bool(st.session_state.get(widget_key, False))
            base_snapshot = _collect_base_snapshot_from_widgets()
            effective = apply_qualitative_levers_to_state(st.session_state, base_snapshot)
            st.session_state["last_effective_params"] = {key: effective.get(key) for key in [
                "reward_unit_value", "max_total_budget", "reward_alpha", "escrow_rate",
                "exogenous_inflow_rate", "attraction_block_size", "casa_ratio",
                "total_target", "initial_motivation", "motivation_decay_rate",
                "burnout_recovery_rate", "cannibal_sensitivity", "concentration_penalty_thresh",
            ]}
            st.session_state["scenario_label"] = _current_scenario_name()
            _run_micro_core()
            _store_trace_payload(base_snapshot=base_snapshot, effective=effective)
            _run_macro_core()
            st.success("سناریو به‌روزرسانی شد.")
    with right:
        st.markdown('<div class="side-note">در این تب، سناریوی ترکیبی جاری را با اسلایدرها تنظیم می‌کنید و در بخش پایین فقط مقایسه تک‌اهرم همان اهرم انتخاب‌شده را می‌بینید.</div>', unsafe_allow_html=True)
    _render_single_lever_compare_panel()


def _render_bundle_narrative_tab_wrapper(df: pd.DataFrame) -> None:
    _render_bundle_narrative_tab(df)


def _render_debug_tab() -> None:
    render_section_header("Data & Debug", "جداول خام و خروجی‌های بررسی")
    micro_df = st.session_state.get("micro_df", pd.DataFrame())
    macro_df = st.session_state.get("macro_result_df", pd.DataFrame())
    branch_df = st.session_state.get("branch_perf_df", pd.DataFrame())
    trace_payload = st.session_state.get("trace_payload") or {}
    if trace_payload:
        render_debug_table(pd.DataFrame([trace_payload.get("meta", {})]), "فراداده اجرای آخر")
        render_debug_table(trace_payload.get("assertion_df", pd.DataFrame()), "کنترل‌های assertion اجرای آخر")
        render_debug_table(trace_payload.get("params_df", pd.DataFrame()), "نگاشت snapshot به پارامترهای مؤثر")
        render_debug_table(trace_payload.get("signal_df", pd.DataFrame()), "هشت هفته آخر سیگنال‌های پاداش و فشار")
    active_lab_payload = st.session_state.get("active_single_lever_payload") or {}
    if active_lab_payload:
        render_debug_table(active_lab_payload.get("summary_df", pd.DataFrame()), f"خلاصه مقایسه تک‌اهرم | {QUAL_META.get(active_lab_payload.get('lever_key'), ('اهرم',))[0]}")
        render_debug_table(active_lab_payload.get("comparison_table", pd.DataFrame()), "جدول مرجع ۱/۳/۵")
    render_debug_table(micro_df, "خروجی سناریوی خرد")
    render_debug_table(macro_df, "خروجی سناریوی کلان")
    render_debug_table(branch_df, "خروجی شعب")


def main() -> None:
    inject_shell_css()
    ensure_session_state()
    _apply_pending_loaded_scenario()
    _ensure_live_state()

    if not st.session_state.get("scenario_label_input"):
        st.session_state["scenario_label_input"] = st.session_state.get("scenario_label", "سناریوی فعال متعادل")
    micro_df = _safe_saved_df()
    kpis = st.session_state.get("micro_kpis", compute_kpis(micro_df))
    scenario_label = st.session_state.get("scenario_label_input", st.session_state.get("scenario_label", "سناریوی فعال متعادل"))

    layout_cols = st.columns([1.05, 8.95], gap="large")
    with layout_cols[0]:
        _render_left_rail()
    with layout_cols[1]:
        render_top_strip(kpis, scenario_label)
        if st.session_state.get("_loaded_scenario_notice"):
            st.success(st.session_state.pop("_loaded_scenario_notice"))
        actions = st.columns([1.08, 1.08, 2.05], gap="medium")
        with actions[0]:
            if st.button("اجرای سناریو", key="top_run", type="primary"):
                _run_micro_core()
                _run_macro_core()
                micro_df = _safe_saved_df()
                kpis = st.session_state.get("micro_kpis", compute_kpis(micro_df))
        with actions[1]:
            if st.button("ذخیره سناریو", key="top_save"):
                save_current_scenario(_current_scenario_name(), st.session_state)
                st.success("سناریو ذخیره شد.")
        with actions[2]:
            st.text_input("نام سناریوی فعال", key="scenario_label_input", help=PARAM_HELP["scenario_label"])
            st.session_state["scenario_label"] = st.session_state.get("scenario_label_input", st.session_state.get("scenario_label", "scenario"))
        _render_kpi_and_gauges()
        _render_saved_scenarios_strip()

        tabs = st.tabs(TAB_NAMES)
        with tabs[0]:
            _render_overview_tab(micro_df)
        with tabs[1]:
            _render_financial_tab(micro_df)
        with tabs[2]:
            _render_behavioral_tab(micro_df)
        with tabs[3]:
            _render_liquidity_tab(micro_df)
        with tabs[4]:
            _render_branch_tab()
        with tabs[5]:
            _render_scenario_tab()
        with tabs[6]:
            _render_bundle_narrative_tab_wrapper(micro_df)
        with tabs[7]:
            _render_debug_tab()


if __name__ == "__main__":
    main()
