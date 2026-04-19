
from __future__ import annotations

import json
import html as html_lib
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CONSTS, SimulationConfig, to_rial

APP_ROOT = Path(__file__).resolve().parent
UI_MONEY_SCALE = 1_000_000
SCENARIO_STORE = APP_ROOT / "data" / "scenarios"
SCENARIO_STORE.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "bg": "#F5F7FB",
    "panel": "#FFFFFF",
    "panel_soft": "#EEF3FB",
    "border": "#D6DFEC",
    "text": "#0F172A",
    "muted": "#64748B",
    "primary": "#275DFF",
    "primary_dark": "#163C9E",
    "teal": "#0F9D8A",
    "amber": "#D99A1B",
    "red": "#D14E4E",
    "violet": "#6F49D9",
    "indigo": "#1E3A8A",
}

SCREENSHOT_SHELL_CSS = f"""
<style>
[data-testid="stHeader"], .stApp > header {{display:none !important;}}
#MainMenu, footer {{visibility:hidden;}}
section[data-testid="stSidebar"] {{display:none !important;}}
.stApp {{
    background:{PALETTE['bg']};
    color:{PALETTE['text']};
}}
[data-testid="stAppViewContainer"], .stMarkdown, div[data-testid="stMarkdownContainer"],
div[data-testid="stText"], div[data-testid="stCaptionContainer"], p, span, label,
h1, h2, h3, h4, h5, h6, li {{
    direction: rtl;
    text-align: right;
}}
.stTabs [data-baseweb="tab-list"] button {{
    text-align: center !important;
}}
.block-container {{
    padding-top:0.65rem !important;
    padding-bottom:1rem !important;
    max-width:100% !important;
}}
div[data-testid="stTabs"] {{
    margin-top:0.15rem;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap:0.4rem;
    border-bottom:1px solid {PALETTE['border']};
}}
.stTabs [data-baseweb="tab"] {{
    height:42px;
    background:{PALETTE['panel_soft']};
    border:1px solid {PALETTE['border']};
    border-radius:999px;
    padding:0 1rem;
    color:{PALETTE['muted']};
    font-weight:600;
}}
.stTabs [aria-selected="true"] {{
    background:#EAF0FF;
    color:{PALETTE['primary_dark']};
    border-color:#BFD0FF;
    box-shadow:inset 0 -2px 0 {PALETTE['primary']};
}}
.stButton > button {{
    width:100%;
    min-height:2.7rem;
    border-radius:14px;
    border:1px solid {PALETTE['border']};
    background:{PALETTE['panel']};
    color:{PALETTE['text']};
    font-weight:700;
}}
.stButton > button:hover {{
    border-color:#AFC4FF;
    color:{PALETTE['primary_dark']};
}}
div[data-testid="stSelectbox"] > div,
div[data-testid="stMultiSelect"] > div,
div[data-testid="stNumberInput"] > div,
div[data-testid="stTextInput"] > div {{
    border-radius:14px;
}}
div[data-testid="stExpander"] {{
    background:{PALETTE['panel']};
    border:1px solid {PALETTE['border']};
    border-radius:16px;
}}
 .top-strip {{
    direction:rtl;
    display:flex;
    justify-content:space-between;
    gap:1rem;
    align-items:flex-start;
    padding:1.08rem 1.2rem;
    border-radius:24px;
    background:
        radial-gradient(circle at top right, rgba(125,164,255,0.16) 0%, rgba(125,164,255,0.00) 34%),
        radial-gradient(circle at bottom left, rgba(15,157,138,0.11) 0%, rgba(15,157,138,0.00) 28%),
        linear-gradient(135deg,#FFFFFF 0%,#F5F8FF 58%,#EEF5FF 100%);
    border:1px solid #D7E3FF;
    box-shadow:0 14px 34px rgba(39,93,255,0.10);
    margin-bottom:1rem;
}}
 .top-strip-left {{
    direction:rtl;
    display:flex;
    gap:0.9rem;
    align-items:flex-start;
}}
.top-icon {{
    width:50px;
    height:50px;
    border-radius:16px;
    display:flex;
    align-items:center;
    justify-content:center;
    background:linear-gradient(135deg,#F1F6FF 0%,#DDE9FF 58%,#D3E2FF 100%);
    color:{PALETTE['primary_dark']};
    font-size:1.55rem;
    border:1px solid #C7D9FF;
    box-shadow:0 10px 22px rgba(39,93,255,0.14);
}}
.top-title {{
    font-size:1.75rem;
    font-weight:800;
    color:{PALETTE['text']};
    line-height:1.2;
}}
.top-sub {{
    font-size:0.85rem;
    color:{PALETTE['muted']};
    margin-top:0.25rem;
}}
.top-tags {{
    display:flex;
    flex-wrap:wrap;
    gap:0.45rem;
    margin-top:0.8rem;
}}
.top-tag {{
    padding:0.38rem 0.8rem;
    border-radius:999px;
    font-size:0.76rem;
    font-weight:700;
    border:1px solid transparent;
}}
.tag-blue {{background:#E9F0FF; color:{PALETTE['primary_dark']}; border-color:#CAD9FF;}}
.tag-teal {{background:#E8F7F5; color:#0D6D60; border-color:#C2E8E2;}}
.tag-amber {{background:#FFF6E7; color:#8C6210; border-color:#F5DEB0;}}
.tag-red {{background:#FCEEEE; color:#A23939; border-color:#F4CACA;}}
 .top-strip-right {{
    direction:rtl;
    display:grid;
    grid-template-columns:repeat(3, minmax(0, 1fr));
    gap:0.75rem;
    min-width:380px;
}}
 .summary-pill {{
    direction:rtl;
    text-align:right;
    background:{PALETTE['panel']};
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.82rem 0.95rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.045);
    min-height:118px;
}}
.summary-label {{
    font-size:0.72rem;
    color:{PALETTE['muted']};
    margin-bottom:0.2rem;
}}
.summary-value {{
    font-size:0.92rem;
    color:{PALETTE['text']};
    font-weight:800;
}}
.summary-sub {{
    font-size:0.72rem;
    color:{PALETTE['muted']};
}}
.side-rail {{
    display:flex;
    flex-direction:column;
    gap:0.85rem;
    position:sticky;
    top:0.75rem;
}}
 .brand-card {{
    direction:rtl;
    background:linear-gradient(180deg,#FFFFFF 0%,#F5F9FF 100%);
    border:1px solid #D7E3FF;
    border-radius:22px;
    padding:1rem 0.72rem;
    text-align:center;
    box-shadow:0 12px 26px rgba(39,93,255,0.08);
}}
.brand-main {{
    color:{PALETTE['primary']};
    font-weight:900;
    font-size:0.96rem;
    line-height:1.15;
}}
.brand-sub {{
    color:{PALETTE['muted']};
    font-size:0.72rem;
    margin-top:0.35rem;
}}
 .side-note {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:18px;
    padding:0.95rem 0.9rem;
    color:{PALETTE['muted']};
    font-size:0.82rem;
    line-height:1.95;
    box-shadow:0 6px 16px rgba(15,23,42,0.035);
}}
 .side-alert {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFF8F5 0%,#FFF2EE 100%);
    border:1px solid #F4D6CD;
    color:#9A4434;
    border-radius:18px;
    padding:0.92rem 0.88rem;
    font-size:0.83rem;
    line-height:1.85;
    font-weight:700;
    box-shadow:0 6px 16px rgba(209,78,78,0.045);
}}
 .section-header {{
    direction:rtl;
    display:flex;
    justify-content:space-between;
    align-items:flex-end;
    border-bottom:1px solid {PALETTE['border']};
    padding-bottom:0.45rem;
    margin-bottom:0.75rem;
}}
.section-caption {{
    color:{PALETTE['muted']};
    font-size:0.76rem;
}}
.section-title {{
    color:{PALETTE['text']};
    font-size:1.08rem;
    font-weight:800;
}}
 .kpi-card {{
    direction:rtl;
    text-align:right;
    background:{PALETTE['panel']};
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.92rem 1rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.05);
    min-height:158px;
    height:100%;
}}
.kpi-label {{
    color:{PALETTE['muted']};
    font-size:0.73rem;
}}
.kpi-value {{
    color:{PALETTE['text']};
    font-size:0.98rem;
    font-weight:800;
    margin-top:0.25rem;
    line-height:1.18;
    min-height:2.25rem;
    display:flex;
    align-items:flex-start;
    justify-content:flex-end;
    text-wrap:balance;
}}
.kpi-helper {{
    color:{PALETTE['muted']};
    font-size:0.74rem;
    margin-top:0.35rem;
}}
 .panel-card {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:1rem 1.02rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.045);
    height:100%;
}}
 .interpretation-panel {{
    direction:rtl;
    text-align:right;
    background:{PALETTE['panel']};
    border:1px solid {PALETTE['border']};
    border-radius:18px;
    padding:0.95rem 1rem;
    font-size:0.86rem;
    line-height:1.95;
    color:{PALETTE['text']};
}}
 .alert-box {{
    direction:rtl;
    text-align:right;
    border-radius:16px;
    padding:0.8rem 0.95rem;
    font-size:0.83rem;
    line-height:1.85;
    border:1px solid transparent;
}}
.alert-blue {{background:#ECF4FF; border-color:#D7E7FF; color:#164985;}}
.alert-amber {{background:#FFF8E8; border-color:#F4E0A6; color:#8A620F;}}
.alert-red {{background:#FCEEEE; border-color:#F4CACA; color:#A23939;}}
.alert-teal {{background:#EAF8F6; border-color:#C4EAE2; color:#0C6A5E;}}
.small-muted {{
    font-size:0.77rem;
    color:{PALETTE['muted']};
}}
.summary-pill, .kpi-card, .panel-card, .brand-card, .side-note, .alert-box {{
    transition:transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}}
.summary-pill:hover, .kpi-card:hover, .panel-card:hover, .brand-card:hover, .side-note:hover {{
    transform:translateY(-1px);
    box-shadow:0 10px 24px rgba(15,23,42,0.06);
    border-color:#C7D8FF;
}}
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {{
    background:linear-gradient(135deg,{PALETTE['primary']} 0%,#5B8BFF 100%) !important;
    color:#FFFFFF !important;
    border-color:#4C78FF !important;
    box-shadow:0 8px 18px rgba(39,93,255,0.22) !important;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover {{
    filter:brightness(1.02);
    transform:translateY(-1px);
}}
div[data-testid="stSlider"] {{
    direction:ltr !important;
}}
div[data-testid="stSlider"] > label,
div[data-testid="stSlider"] label,
div[data-testid="stSlider"] .stMarkdown,
div[data-testid="stSlider"] .stCaptionContainer {{
    direction:rtl !important;
    text-align:right !important;
    width:100%;
}}
div[data-testid="stSlider"] [data-baseweb="slider"],
div[data-testid="stSlider"] [data-baseweb="slider"] * {{
    direction:ltr !important;
    text-align:left !important;
}}
div[data-testid="stSlider"] [data-baseweb="slider"] {{
    padding-top:0.18rem;
    padding-bottom:0.05rem;
}}
div[data-testid="stSlider"] [role="slider"] {{
    width:18px !important;
    height:18px !important;
    border-radius:999px !important;
    background:linear-gradient(135deg,{PALETTE['primary']} 0%,#5B8BFF 100%) !important;
    border:3px solid #FFFFFF !important;
    box-shadow:0 6px 16px rgba(39,93,255,0.28) !important;
}}
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {{
    height:6px !important;
    border-radius:999px !important;
    background:#DCE5F7 !important;
}}
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:nth-child(2) {{
    height:6px !important;
    border-radius:999px !important;
    background:linear-gradient(90deg,{PALETTE['primary']} 0%,#6C8FFF 100%) !important;
}}
div[data-testid="stSlider"] [data-testid="stThumbValue"],
div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] + div,
div[data-testid="stSlider"] [data-baseweb="slider"] [aria-valuenow] + div {{
    display:none !important;
}}
.exec-card {{
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.95rem 1rem;
    box-shadow:0 10px 22px rgba(15,23,42,0.05);
    margin-bottom:0.58rem;
    min-height:142px;
    height:142px;
    display:flex;
    flex-direction:column;
    justify-content:space-between;
}}
.exec-card-head {{
    display:flex;
    align-items:flex-start;
    justify-content:space-between;
    gap:0.7rem;
}}
.exec-card-title {{
    color:{PALETTE['text']};
    font-size:0.95rem;
    font-weight:800;
    line-height:1.35;
}}
.exec-card-sub {{
    color:{PALETTE['muted']};
    font-size:0.74rem;
    line-height:1.8;
    margin-top:0.18rem;
}}
.exec-scale {{
    color:{PALETTE['muted']};
    font-size:0.72rem;
    margin-top:0.45rem;
}}
.exec-level-badge {{
    display:inline-flex;
    align-items:center;
    justify-content:center;
    border-radius:999px;
    padding:0.26rem 0.7rem;
    font-size:0.72rem;
    font-weight:800;
    white-space:nowrap;
    border:1px solid transparent;
}}
.badge-blue {{background:#EAF0FF; color:{PALETTE['primary_dark']}; border-color:#CAD9FF;}}
.badge-teal {{background:#EAF8F6; color:#0C6A5E; border-color:#C4EAE2;}}
.badge-amber {{background:#FFF8E8; color:#8A620F; border-color:#F4E0A6;}}
.badge-red {{background:#FCEEEE; color:#A23939; border-color:#F4CACA;}}
.badge-violet {{background:#F3EEFF; color:#5A35B5; border-color:#DACBFF;}}
.exec-preview {{
    margin-top:0.38rem;
    background:linear-gradient(180deg,#F9FBFF 0%,#F4F8FF 100%);
    border:1px dashed #D8E2F3;
    border-radius:15px;
    padding:0.72rem 0.82rem;
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.9);
    min-height:96px;
}}
.exec-preview-line {{
    font-size:0.75rem;
    color:{PALETTE['text']};
    line-height:1.8;
}}
.exec-summary-stack {{
    display:flex;
    flex-direction:column;
    gap:0.55rem;
}}
.exec-summary-card {{
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:17px;
    padding:0.82rem 0.92rem;
    box-shadow:0 8px 18px rgba(15,23,42,0.04);
}}
.exec-summary-top {{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:0.55rem;
}}
.exec-summary-title {{
    color:{PALETTE['text']};
    font-size:0.83rem;
    font-weight:800;
}}
.exec-summary-sub {{
    color:{PALETTE['muted']};
    font-size:0.72rem;
    margin-top:0.22rem;
    line-height:1.7;
}}
.kpi-top {{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:0.45rem;
}}
.kpi-status-chip {{
    display:inline-flex;
    align-items:center;
    border-radius:999px;
    padding:0.16rem 0.5rem;
    font-size:0.68rem;
    font-weight:800;
    border:1px solid transparent;
}}
.kpi-delta {{
    font-size:0.72rem;
    margin-top:0.22rem;
    font-weight:700;
}}
.kpi-delta-pos {{ color:#0C6A5E; }}
.kpi-delta-neg {{ color:#A23939; }}
.kpi-delta-neutral {{ color:{PALETTE['muted']}; }}
.kpi-helper {{
    color:{PALETTE['muted']};
    font-size:0.73rem;
    margin-top:0.28rem;
    line-height:1.7;
}}
.summary-pill-good, .kpi-card-good {{
    border-color:#BFE5DB;
    background:linear-gradient(180deg,#FFFFFF 0%,#F5FEFB 100%);
    box-shadow:0 10px 24px rgba(15,157,138,0.07);
}}
.summary-pill-warn, .kpi-card-warn {{
    border-color:#F2D38B;
    background:linear-gradient(180deg,#FFFFFF 0%,#FFFBEF 100%);
    box-shadow:0 10px 24px rgba(217,154,27,0.08);
}}
.summary-pill-bad, .kpi-card-bad {{
    border-color:#EDC1C1;
    background:linear-gradient(180deg,#FFFFFF 0%,#FFF7F7 100%);
    box-shadow:0 10px 24px rgba(209,78,78,0.07);
}}
.summary-pill-neutral, .kpi-card-neutral {{
    border-color:#D6E0F2;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    box-shadow:0 10px 24px rgba(39,93,255,0.05);
}}
.summary-pill-good::before, .summary-pill-warn::before, .summary-pill-bad::before, .summary-pill-neutral::before,
.kpi-card-good::before, .kpi-card-warn::before, .kpi-card-bad::before, .kpi-card-neutral::before {{
    content:"";
    display:block;
    width:48px;
    height:4px;
    border-radius:999px;
    margin-bottom:0.55rem;
}}
.summary-pill-good::before, .kpi-card-good::before {{ background:linear-gradient(90deg,#72D0BD 0%,#A8E7DA 100%); }}
.summary-pill-warn::before, .kpi-card-warn::before {{ background:linear-gradient(90deg,#E5B94A 0%,#F5D98A 100%); }}
.summary-pill-bad::before, .kpi-card-bad::before {{ background:linear-gradient(90deg,#E37D7D 0%,#F2B5B5 100%); }}
.summary-pill-neutral::before, .kpi-card-neutral::before {{ background:linear-gradient(90deg,#AFC4FF 0%,#D7E3FF 100%); }}
.executive-note {{
    margin-top:0.95rem;
    padding:0.72rem 0.85rem;
    border-radius:14px;
    background:linear-gradient(180deg,rgba(255,255,255,0.88) 0%,rgba(246,250,255,0.92) 100%);
    border:1px solid #DDE7F7;
    color:{PALETTE['text']};
    font-size:0.79rem;
    line-height:1.95;
}}
.plotly-shell {{
    background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFF 100%);
    border:1px solid #DFE7F3;
    border-radius:20px;
    padding:0.35rem 0.35rem 0.1rem 0.35rem;
    box-shadow:0 6px 18px rgba(15,23,42,0.04);
    margin-bottom:0.2rem;
}}
div[data-testid="stTextInput"] input {{
    background:#FFFFFF !important;
    border:1px solid #D9E3F2 !important;
    box-shadow:inset 0 1px 1px rgba(15,23,42,0.02) !important;
    border-radius:14px !important;
}}

.scenario-form-shell {{
    background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFF 100%);
    border:1px solid #DFE7F3;
    border-radius:22px;
    padding:0.9rem 0.95rem 1rem 0.95rem;
    box-shadow:0 12px 26px rgba(15,23,42,0.045);
}}
.exec-grid-note {{
    margin-top:0.2rem;
    color:{PALETTE['muted']};
    font-size:0.76rem;
    line-height:1.8;
}}


.lab-compare-grid {{
    display:grid;
    grid-template-columns:repeat(5, minmax(0, 1fr));
    gap:0.72rem;
    margin-top:0.6rem;
}}
.lab-compare-card {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:18px;
    padding:0.88rem 0.92rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.045);
}}
.lab-compare-card.active {{
    border-color:#AFC4FF;
    box-shadow:0 12px 26px rgba(39,93,255,0.16);
    background:linear-gradient(180deg,#FFFFFF 0%,#F4F8FF 100%);
}}
.lab-card-top {{
    display:flex;
    justify-content:space-between;
    align-items:flex-start;
    gap:0.6rem;
}}
.lab-kicker {{
    font-size:0.70rem;
    color:{PALETTE['muted']};
}}
.lab-card-title {{
    font-size:0.96rem;
    font-weight:800;
    color:{PALETTE['text']};
    margin-top:0.12rem;
}}
.lab-state-chip {{
    padding:0.24rem 0.58rem;
    border-radius:999px;
    font-size:0.68rem;
    font-weight:800;
    background:#EEF4FF;
    color:{PALETTE['primary_dark']};
    border:1px solid #CAD9FF;
    white-space:nowrap;
}}
.lab-card-note {{
    color:{PALETTE['muted']};
    font-size:0.74rem;
    line-height:1.75;
    margin-top:0.45rem;
}}
.lab-card-metrics {{
    display:grid;
    grid-template-columns:repeat(2, minmax(0, 1fr));
    gap:0.45rem 0.55rem;
    margin-top:0.65rem;
}}
.lab-metric-block {{
    background:{PALETTE['panel_soft']};
    border:1px solid #E2EAF6;
    border-radius:12px;
    padding:0.45rem 0.5rem;
}}
.lab-metric-label {{
    font-size:0.67rem;
    color:{PALETTE['muted']};
}}
.lab-metric-value {{
    font-size:0.78rem;
    color:{PALETTE['text']};
    font-weight:800;
    margin-top:0.16rem;
}}
.lab-badge-row {{
    display:flex;
    flex-wrap:wrap;
    gap:0.5rem;
    margin:0.55rem 0 0.15rem 0;
}}
.lab-badge {{
    display:inline-flex;
    align-items:center;
    gap:0.35rem;
    padding:0.44rem 0.72rem;
    border-radius:999px;
    font-size:0.74rem;
    font-weight:800;
    border:1px solid transparent;
}}
.lab-badge small {{
    font-size:0.68rem;
    font-weight:700;
    opacity:0.92;
}}
.lab-badge-blue {{background:#EAF0FF; color:{PALETTE['primary_dark']}; border-color:#CAD9FF;}}
.lab-badge-teal {{background:#EAF8F6; color:#0C6A5E; border-color:#C4EAE2;}}
.lab-badge-amber {{background:#FFF6E7; color:#8C6210; border-color:#F5DEB0;}}
.lab-badge-red {{background:#FCEEEE; color:#A23939; border-color:#F4CACA;}}
.lab-verdict {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(135deg,#F8FBFF 0%,#FFFFFF 42%,#F6FAFF 100%);
    border:1px solid #D8E4FF;
    border-radius:18px;
    padding:0.88rem 0.94rem;
    color:{PALETTE['text']};
    line-height:1.9;
    font-size:0.84rem;
}}
.lever-nav-shell {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.92rem 0.9rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.04);
    margin-bottom:0.7rem;
}}
.lever-nav-note {{
    font-size:0.76rem;
    color:{PALETTE['muted']};
    line-height:1.85;
    margin-top:0.32rem;
}}
.lever-nav-selected {{
    font-size:0.78rem;
    color:{PALETTE['primary_dark']};
    font-weight:800;
    margin-top:0.32rem;
}}
.lever-lab-shell {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.92rem 0.96rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.04);
    margin-bottom:0.72rem;
}}
.lever-lab-summary {{
    font-size:0.79rem;
    color:{PALETTE['muted']};
    line-height:1.9;
    margin-top:0.3rem;
}}
.focus-card-grid {{
    display:grid;
    grid-template-columns:repeat(3, minmax(0, 1fr));
    gap:0.6rem;
    margin:0.55rem 0 0.25rem 0;
}}
.focus-card {{
    direction:rtl;
    text-align:right;
    background:{PALETTE['panel_soft']};
    border:1px solid #DDE6F3;
    border-radius:16px;
    padding:0.72rem 0.78rem;
}}
.focus-card-label {{
    font-size:0.72rem;
    color:{PALETTE['muted']};
}}
.focus-card-value {{
    font-size:0.92rem;
    color:{PALETTE['text']};
    font-weight:800;
    margin-top:0.18rem;
}}
@media (max-width: 1200px) {{
    .lab-compare-grid {{grid-template-columns:repeat(2, minmax(0, 1fr));}}
    .focus-card-grid {{grid-template-columns:repeat(2, minmax(0, 1fr));}}
}}

</style>
"""



_SCREENSHOT_SHELL_CSS_EXTRA = f"""
.policy-context-shell {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FAFCFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:0.85rem 0.95rem;
    box-shadow:0 8px 18px rgba(15,23,42,0.04);
    margin-bottom:0.75rem;
}}
.policy-context-top {{
    display:flex;
    justify-content:space-between;
    gap:0.8rem;
    align-items:flex-start;
    flex-wrap:wrap;
}}
.policy-context-title {{font-size:0.93rem; font-weight:800; color:{PALETTE['text']};}}
.policy-context-sub {{font-size:0.76rem; color:{PALETTE['muted']}; margin-top:0.2rem; line-height:1.8;}}
.policy-chip-row {{display:flex; flex-wrap:wrap; gap:0.45rem; margin-top:0.75rem;}}
.policy-chip {{
    padding:0.34rem 0.72rem;
    border-radius:999px;
    border:1px solid {PALETTE['border']};
    background:{PALETTE['panel_soft']};
    font-size:0.73rem;
    font-weight:700;
    color:{PALETTE['text']};
}}
.helper-grid {{
    display:grid;
    grid-template-columns:repeat(3, minmax(0,1fr));
    gap:0.65rem;
    margin-bottom:0.85rem;
}}
.helper-card {{
    direction:rtl;
    text-align:right;
    background:#FFFFFF;
    border:1px solid {PALETTE['border']};
    border-radius:18px;
    padding:0.8rem 0.9rem;
    box-shadow:0 6px 16px rgba(15,23,42,0.035);
}}
.helper-card-title {{font-size:0.8rem; font-weight:800; color:{PALETTE['text']};}}
.helper-card-text {{font-size:0.75rem; color:{PALETTE['muted']}; margin-top:0.22rem; line-height:1.9;}}
.level-compare-grid {{
    display:grid;
    grid-template-columns:repeat(3, minmax(0,1fr));
    gap:0.7rem;
    margin-top:0.65rem;
    margin-bottom:0.65rem;
}}
.level-compare-card {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FBFDFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:18px;
    padding:0.82rem 0.9rem;
    min-height:168px;
    box-shadow:0 8px 18px rgba(15,23,42,0.04);
}}
.level-compare-card.active {{border-color:#BFD0FF; box-shadow:0 10px 22px rgba(39,93,255,0.12);}}
.level-compare-top {{display:flex; justify-content:space-between; gap:0.55rem; align-items:flex-start;}}
.level-compare-title {{font-size:0.78rem; color:{PALETTE['muted']};}}
.level-compare-value {{font-size:0.94rem; font-weight:800; color:{PALETTE['text']}; margin-top:0.16rem;}}
.level-compare-note {{font-size:0.74rem; color:{PALETTE['muted']}; line-height:1.9; margin-top:0.32rem;}}
.level-compare-metrics {{display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:0.4rem; margin-top:0.55rem;}}
.level-compare-metric {{background:{PALETTE['panel_soft']}; border-radius:12px; padding:0.45rem 0.5rem;}}
.level-compare-metric-label {{font-size:0.67rem; color:{PALETTE['muted']};}}
.level-compare-metric-value {{font-size:0.77rem; font-weight:800; color:{PALETTE['text']}; margin-top:0.1rem;}}
.lever-button-note {{font-size:0.75rem; color:{PALETTE['muted']}; line-height:1.85; margin-top:0.18rem;}}
.narrative-shell {{
    direction:rtl;
    text-align:right;
    background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFF 100%);
    border:1px solid {PALETTE['border']};
    border-radius:20px;
    padding:1rem 1.05rem;
    box-shadow:0 8px 20px rgba(15,23,42,0.04);
    margin-bottom:0.75rem;
}}
.narrative-p {{font-size:0.87rem; color:{PALETTE['text']}; line-height:2.05; margin:0.1rem 0 0.55rem 0;}}
.narrative-key {{font-weight:800; color:{PALETTE['primary_dark']};}}
@media (max-width: 1200px) {{
    .helper-grid, .level-compare-grid, .focus-card-grid {{grid-template-columns:repeat(2, minmax(0,1fr));}}
}}
@media (max-width: 820px) {{
    .helper-grid, .level-compare-grid, .focus-card-grid {{grid-template-columns:repeat(1, minmax(0,1fr));}}
}}
"""
SCREENSHOT_SHELL_CSS = SCREENSHOT_SHELL_CSS.replace("</style>", _SCREENSHOT_SHELL_CSS_EXTRA + "\n</style>")

BASE_META: Dict[str, tuple] = {
    "initial_balance": ("مانده اولیه", 180_000_000_000.0, 50_000_000_000.0, 1_500_000_000_000.0, 10_000_000_000.0),
    "casa_ratio": ("سهم CASA (%)", 76.0, 30.0, 95.0, 1.0),
    "initial_motivation": ("انگیزه اولیه", 90.0, 30.0, 100.0, 1.0),
    "retail_share_pct": ("سهم پرتفوی خرد (%)", 55.0, 5.0, 100.0, 1.0),
    "ftp_rate": ("FTP (%)", 25.0, 5.0, 40.0, 0.5),
    "mizan_rate": ("نرخ میزان (%)", 18.0, 5.0, 35.0, 0.5),
    "competitor_rate": ("نرخ رقیب (%)", 23.0, 5.0, 40.0, 0.5),
    "market_capacity_limit": ("سقف ظرفیت بازار", 2_200_000_000_000.0, 500_000_000_000.0, 10_000_000_000_000.0, 50_000_000_000.0),
    "base_churn_rate": ("نرخ پایه ریزش", 0.0015, 0.0001, 0.05, 0.0001),
    "total_target": ("هدف کل", 25_000_000_000.0, 5_000_000_000.0, 300_000_000_000.0, 5_000_000_000.0),
    "regional_difficulty": ("سختی منطقه", 0.60, 0.50, 2.00, 0.05),
}
POLICY_META: Dict[str, tuple] = {
    "reward_unit_value": ("ارزش واحد پاداش", 120_000_000.0, 10_000_000.0, 2_000_000_000.0, 10_000_000.0),
    "attraction_block_size": ("بلوک جذب", 3_000_000_000.0, 200_000_000.0, 12_000_000_000.0, 100_000_000.0),
    "escrow_rate": ("نرخ Escrow (%)", 8.0, 0.0, 80.0, 1.0),
    "reward_alpha": ("شیب پاداش", 4.0, 0.5, 10.0, 0.1),
    "reward_midpoint": ("نقطه میانی پاداش", 0.65, 0.10, 1.50, 0.05),
    "cannibal_sensitivity": ("حساسیت کانیبالیزیشن", 0.70, 0.0, 5.0, 0.1),
    "concentration_penalty_thresh": ("آستانه تمرکز (%)", 30.0, 0.0, 100.0, 1.0),
    "max_total_budget": ("بودجه کل", 60_000_000_000.0, 0.0, 500_000_000_000.0, 1_000_000_000.0),
}
OP_META: Dict[str, tuple] = {
    "duration_months": ("مدت شبیه‌سازی (ماه)", 6, 1, 24, 1),
    "retention_period_weeks": ("دوره نگهداری Escrow", 3, 1, 52, 1),
    "motivation_decay_rate": ("نرخ افت انگیزه", 0.001, 0.0, 0.30, 0.001),
    "burnout_recovery_rate": ("نرخ بازیابی فرسودگی", 0.10, 0.0, 0.30, 0.005),
    "exogenous_inflow_rate": ("نرخ جذب برون زا", 0.0012, 0.0, 0.01, 0.0001),
}
QUAL_META: Dict[str, tuple] = {
    "growth_intensity": ("شدت رشد", 3, 1, 5, 1),
    "reward_intensity": ("شدت پاداش", 3, 1, 5, 1),
    "liquidity_conservatism": ("محافظه‌کاری نقدینگی", 3, 1, 5, 1),
    "target_execution_pressure": ("فشار هدف و اجرا", 3, 1, 5, 1),
    "growth_quality": ("کیفیت رشد", 3, 1, 5, 1),
    "human_support": ("حمایت انسانی شعب", 3, 1, 5, 1),
}

QUAL_ACCENT_CLASS: Dict[str, str] = {
    "growth_intensity": "badge-blue",
    "reward_intensity": "badge-amber",
    "liquidity_conservatism": "badge-red",
    "target_execution_pressure": "badge-red",
    "growth_quality": "badge-violet",
    "human_support": "badge-teal",
}

QUAL_SUBTITLE: Dict[str, str] = {
    "growth_intensity": "شتاب موتور جذب و سرعت فعال‌سازی رشد را تنظیم می‌کند.",
    "reward_intensity": "شدت انگیزش مالی و سقف صرف بودجه را کنترل می‌کند.",
    "liquidity_conservatism": "تعادل بین رشد و صیانت از نقدینگی را جابه‌جا می‌کند.",
    "target_execution_pressure": "فشار تحقق هدف و فرسایش رفتاری را بالا یا پایین می‌برد.",
    "growth_quality": "اصالت ورودی، تمرکز، و ریسک کانیبالیزیشن را تنظیم می‌کند.",
    "human_support": "توان ترمیم انگیزش و بازگشت از فرسودگی را تقویت می‌کند.",
}

QUAL_LEVEL_TEXT: Dict[str, Dict[int, str]] = {
    "growth_intensity": {1: "خیلی آرام", 2: "کنترل‌شده", 3: "متعادل", 4: "رشدگرا", 5: "بسیار تهاجمی"},
    "reward_intensity": {1: "حداقلی", 2: "محتاط", 3: "متعادل", 4: "انگیزشی", 5: "بسیار پرقدرت"},
    "liquidity_conservatism": {1: "رشدگرا", 2: "منعطف", 3: "متعادل", 4: "محتاط", 5: "بسیار محتاط"},
    "target_execution_pressure": {1: "آرام", 2: "ملایم", 3: "متعادل", 4: "فشرده", 5: "بسیار فشرده"},
    "growth_quality": {1: "آزاد", 2: "کنترل سبک", 3: "متعادل", 4: "کیفیت‌محور", 5: "بسیار سخت‌گیر"},
    "human_support": {1: "حداقلی", 2: "کم", 3: "متعادل", 4: "تقویتی", 5: "حمایت‌محور"},
}

QUAL_SCALE_TEXT: Dict[str, str] = {
    "growth_intensity": "از رشد آرام تا رشد تهاجمی",
    "reward_intensity": "از مشوق حداقلی تا مشوق پرقدرت",
    "liquidity_conservatism": "از رشدگرا تا بسیار محتاط",
    "target_execution_pressure": "از اجرای آرام تا فشار بسیار بالا",
    "growth_quality": "از رشد آزاد تا رشد سخت‌گیرانه",
    "human_support": "از حمایت حداقلی تا حمایت‌محور",
}

QUAL_PREVIEW_BASE: Dict[str, Tuple[str, str, str]] = {
    "growth_intensity": ("جذب برون‌زا", "بلوک جذب", "آستانه فعال‌سازی پاداش"),
    "reward_intensity": ("ارزش پاداش", "بودجه سیاست", "سرعت آزادسازی"),
    "liquidity_conservatism": ("سهم CASA", "دامنه بودجه", "تاب‌آوری نقدینگی"),
    "target_execution_pressure": ("هدف کل", "افت انگیزه", "ریسک فرسودگی"),
    "growth_quality": ("کانیبالیزیشن", "ریسک تمرکز", "اصالت رشد"),
    "human_support": ("انگیزه اولیه", "بازیابی فرسودگی", "ماندگاری رفتار"),
}


def qualitative_level_label(key: str, level: int) -> str:
    level_int = int(max(1, min(5, level)))
    return QUAL_LEVEL_TEXT.get(key, {}).get(level_int, str(level_int))


def qualitative_lever_subtitle(key: str) -> str:
    return QUAL_SUBTITLE.get(key, "")


def qualitative_accent_class(key: str) -> str:
    return QUAL_ACCENT_CLASS.get(key, "badge-blue")


def qualitative_scale_text(key: str) -> str:
    return QUAL_SCALE_TEXT.get(key, "شدت مداخله مدیریتی")


def qualitative_preview_lines(key: str, level: int) -> List[str]:
    level_int = int(max(1, min(5, level)))
    direction = "↑" if level_int > 3 else "↓" if level_int < 3 else "→"
    neutral = level_int == 3
    a, b, c = QUAL_PREVIEW_BASE.get(key, ("اثر ۱", "اثر ۲", "اثر ۳"))
    if key == "growth_quality":
        if level_int > 3:
            return [f"{direction} سخت‌گیری روی {a}", f"{direction} کنترل پررنگ‌تر {b}", f"{direction} تقویت {c}"]
        if level_int < 3:
            return [f"{direction} آزادی بیشتر در {a}", f"{direction} انعطاف بیشتر در {b}", f"{direction} افت تمرکز بر {c}"]
    if key == "liquidity_conservatism":
        if level_int > 3:
            return [f"{direction} تقویت {a}", f"{direction} احتیاط بیشتر در {b}", f"{direction} بهبود {c}"]
        if level_int < 3:
            return [f"{direction} انعطاف بیشتر در {a}", f"{direction} بازشدن دامنه {b}", f"{direction} تحمل کمتر برای {c}"]
    if neutral:
        return [f"{direction} حفظ تعادل در {a}", f"{direction} حفظ تعادل در {b}", f"{direction} حفظ تعادل در {c}"]
    if level_int > 3:
        return [f"{direction} افزایش {a}", f"{direction} افزایش {b}", f"{direction} تقویت {c}"]
    return [f"{direction} کاهش {a}", f"{direction} کاهش {b}", f"{direction} نرم‌تر شدن {c}"]


PARAM_HELP: Dict[str, str] = {
    "scenario_label": "نام نسخه سناریو برای ذخیره، بازیابی و مقایسه مدیریتی.",
    "initial_balance": "مانده شروع شبیه‌سازی شعبه یا سناریوی خرد. این مقدار پایه تراز کل است.",
    "casa_ratio": "سهم منابع ارزان در ترکیب منابع. افزایش آن معمولاً LSI را بهبود می‌دهد.",
    "initial_motivation": "سطح اولیه انرژی و آمادگی اجرایی شعبه پیش از اعمال شوک‌های پاداش و فشار.",
    "retail_share_pct": "سهم پرتفوی خرد در ترکیب جذب. برای کنترل تمرکز و کیفیت رشد اهمیت دارد.",
    "ftp_rate": "نرخ مرجع انتقال وجوه داخلی بانک برای محاسبه spread و سود عملیاتی.",
    "mizan_rate": "نرخ محصول یا سیاست جذب که بر فشار رقابتی و هزینه تجهیز اثر می‌گذارد.",
    "competitor_rate": "نرخ بازار یا رقیب برای برآورد فشار رقابتی و سختی جذب.",
    "market_capacity_limit": "حد سقف بازار قابل جذب برای این سناریو. هرچه بزرگ‌تر باشد ظرفیت رشد بیشتر است.",
    "base_churn_rate": "نرخ پایه خروج منابع پیش از اعمال فشار بازار، فرسودگی و شوک‌های رفتاری.",
    "total_target": "هدف کل جذب برای کل دوره شبیه‌سازی. افزایش آن فشار اجرا و ریسک عدم تحقق را بالا می‌برد.",
    "regional_difficulty": "ضریب دشواری منطقه برای جذب و نگهداشت منابع. عدد بالاتر یعنی میدان سخت‌تر.",
    "reward_unit_value": "ارزش هر واحد پاداش. مستقیماً شدت انگیزش مالی و هزینه سیاست را تغییر می‌دهد.",
    "attraction_block_size": "حجم جذب لازم برای فعال شدن هر بلوک پاداش. عدد کوچک‌تر یعنی پاداش‌پذیری سریع‌تر.",
    "escrow_rate": "درصدی از پاداش که به‌صورت نگهداشت‌شده آزاد می‌شود. ابزار کنترل ریسک و پایداری رفتاری.",
    "reward_alpha": "شیب منحنی S پاداش. عدد بالاتر یعنی تغییرات شدت پاداش در حوالی نقطه میانی تندتر است.",
    "reward_midpoint": "نقطه میانی منحنی پاداش. عدد پایین‌تر یعنی فعال‌سازی پاداش با تحقق کمتر آغاز می‌شود.",
    "cannibal_sensitivity": "حساسیت مدل به رشد ناشی از جابه‌جایی داخلی به‌جای جذب خالص.",
    "concentration_penalty_thresh": "آستانه‌ای برای اعمال جریمه تمرکز. در کنترل کیفیت رشد و اصالت ورودی مؤثر است.",
    "max_total_budget": "سقف کل بودجه قابل خرج برای سیاست پاداش در کل دوره.",
    "duration_months": "طول افق شبیه‌سازی. برای تحلیل پایداری کوتاه‌مدت در برابر میان‌مدت مهم است.",
    "retention_period_weeks": "مدت زمان نگهداشت بخش escrow پیش از آزادسازی.",
    "motivation_decay_rate": "سرعت افت انگیزه در صورت دریافت کمتر از انتظار یا تداوم فشار اجرایی.",
    "burnout_recovery_rate": "سرعت بازیابی فرسودگی پس از کاهش فشار یا تقویت حمایت سازمانی.",
    "exogenous_inflow_rate": "نرخ جذب برون‌زا از بازار. یک اهرم مستقیم برای رشد عددی مدل.",
    "enable_liquidity_override": "در بحران نقدینگی، بخشی از پاداش را با منطق اضطراری آزاد می‌کند.",
    "use_profit_gate": "پرداخت پاداش را به عبور از شرط سودآوری مقید می‌کند.",
    "use_growth_gate": "پرداخت پاداش را به مثبت بودن خالص رشد منابع مقید می‌کند.",
    "use_target_gate": "شدت پاداش را به نسبت تحقق هدف و منطق منحنی S متصل می‌کند.",
    "growth_intensity": "شدت موتور رشد. این اهرم نرخ جذب برون‌زا، بلوک جذب و آستانه شروع پاداش را تنظیم می‌کند.",
    "reward_intensity": "شدت انگیزش مالی. این اهرم ارزش پاداش، سقف بودجه و بخشی از سرعت آزادسازی را تغییر می‌دهد.",
    "liquidity_conservatism": "درجه محافظه‌کاری نسبت به نقدینگی. CASA بالاتر و بودجه محتاطانه‌تر ایجاد می‌کند.",
    "target_execution_pressure": "فشار تحقق هدف و شدت مطالبه از شعب. هدف کل و فرسایش انگیزشی را تغییر می‌دهد.",
    "growth_quality": "کیفیت رشد از منظر اصالت ورودی، تمرکز و ریسک کانیبالیزیشن.",
    "human_support": "سطح حمایت انسانی و ترمیم رفتاری شعب. انگیزه اولیه، بازیابی فرسودگی و سرعت آزادسازی را بهبود می‌دهد.",
}

KPI_HELP: Dict[str, str] = {
    "دستیابی به هدف": "نسبت مانده جذب‌شده به هدف کل سناریو در پایان دوره.",
    "کل EVA": "ارزش اقتصادی خلق‌شده پس از کسر هزینه‌های عملیاتی، ریسک، سرمایه و پاداش.",
    "رشد مانده": "تغییر مانده کل منابع نسبت به آغاز دوره.",
    "رشد مانده (%)": "نرخ رشد مانده کل منابع در کل دوره.",
    "ROI": "نسبت EVA ایجادشده به هزینه سیاست پاداش.",
    "پیک LSI": "بیشترین سطح تنش نقدینگی ثبت‌شده در طول سناریو.",
    "انگیزه": "میانگین انگیزش شعبه یا شبکه در دوره شبیه‌سازی.",
    "فرسودگی": "میانگین فرسودگی رفتاری در طول دوره.",
}

ALL_PARAM_META: Dict[str, tuple] = {}
for _meta_group in (BASE_META, POLICY_META, OP_META, QUAL_META):
    ALL_PARAM_META.update(_meta_group)

NUMERIC_STATE_KEYS: List[str] = list(BASE_META) + list(POLICY_META) + list(OP_META)
BOOLEAN_STATE_KEYS: List[str] = [
    "enable_liquidity_override",
    "use_profit_gate",
    "use_growth_gate",
    "use_target_gate",
]


def snapshot_numeric_state(source: Any) -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {}
    for key in NUMERIC_STATE_KEYS:
        snapshot[key] = source.get(key) if hasattr(source, "get") else getattr(source, key, None)
    for key in BOOLEAN_STATE_KEYS:
        snapshot[key] = bool(source.get(key, False)) if hasattr(source, "get") else bool(getattr(source, key, False))
    return snapshot


def _param_bounds(key: str) -> Tuple[float, float]:
    meta = ALL_PARAM_META.get(key)
    if not meta:
        return float("-inf"), float("inf")
    return float(meta[2]), float(meta[3])


def _clamp_param(key: str, value: Any) -> Any:
    if key in BOOLEAN_STATE_KEYS:
        return bool(value)
    lo, hi = _param_bounds(key)
    if key in {"duration_months", "retention_period_weeks"}:
        return int(max(lo, min(hi, round(float(value)))))
    return float(max(lo, min(hi, float(value))))


def _neutral_qual_payload() -> Dict[str, int]:
    return {key: int(meta[1]) for key, meta in QUAL_META.items()}


def sanitize_scenario_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", " ", "ـ"} else "_" for ch in str(name).strip())
    cleaned = " ".join(cleaned.split())
    return cleaned or "scenario"


def coerce_scenario_payload(payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not payload:
        merged = optimistic_defaults()
        merged["qualitative_base_snapshot"] = snapshot_numeric_state(merged)
        merged["scenario_label_input"] = merged.get("scenario_label", "scenario")
        return merged
    merged = optimistic_defaults()
    merged.update(payload)
    for key, value in _neutral_qual_payload().items():
        merged[key] = int(payload.get(key, value))
    base_snapshot = payload.get("qualitative_base_snapshot")
    if not isinstance(base_snapshot, dict):
        base_snapshot = {key: payload.get(key, merged.get(key)) for key in NUMERIC_STATE_KEYS + BOOLEAN_STATE_KEYS}
    merged["qualitative_base_snapshot"] = {key: _clamp_param(key, base_snapshot.get(key, merged.get(key))) for key in NUMERIC_STATE_KEYS}
    merged["qualitative_base_snapshot"].update({key: bool(base_snapshot.get(key, merged.get(key, False))) for key in BOOLEAN_STATE_KEYS})
    merged["scenario_label"] = str(merged.get("scenario_label") or payload.get("scenario_label") or "scenario")
    merged["scenario_label_input"] = merged["scenario_label"]
    return merged


def set_scenario_base_snapshot(ss: Any, base_snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    snapshot = base_snapshot or snapshot_numeric_state(ss)
    cleaned: Dict[str, Any] = {key: _clamp_param(key, snapshot.get(key, ss.get(key))) for key in NUMERIC_STATE_KEYS}
    cleaned.update({key: bool(snapshot.get(key, ss.get(key, False))) for key in BOOLEAN_STATE_KEYS})
    ss["qualitative_base_snapshot"] = cleaned
    return cleaned


def _scaled_delta(value: Any) -> float:
    return (float(value) - 3.0) / 2.0




def apply_qualitative_levers_to_state(ss: Any, base_snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = dict(base_snapshot or ss.get("qualitative_base_snapshot") or snapshot_numeric_state(ss))
    effective = {key: base.get(key, ss.get(key)) for key in NUMERIC_STATE_KEYS + BOOLEAN_STATE_KEYS}

    growth_delta = _scaled_delta(ss.get("growth_intensity", 3))
    reward_delta = _scaled_delta(ss.get("reward_intensity", 3))
    liquidity_delta = _scaled_delta(ss.get("liquidity_conservatism", 3))
    pressure_delta = _scaled_delta(ss.get("target_execution_pressure", 3))
    quality_delta = _scaled_delta(ss.get("growth_quality", 3))
    human_delta = _scaled_delta(ss.get("human_support", 3))

    # Growth and market response
    effective["exogenous_inflow_rate"] = _clamp_param(
        "exogenous_inflow_rate",
        base["exogenous_inflow_rate"] * (1.0 + 0.75 * growth_delta + 0.35 * reward_delta - 0.30 * liquidity_delta - 0.15 * quality_delta + 0.15 * human_delta),
    )
    effective["attraction_block_size"] = _clamp_param(
        "attraction_block_size",
        base["attraction_block_size"] * (1.0 - 0.42 * growth_delta - 0.30 * reward_delta + 0.24 * quality_delta + 0.10 * liquidity_delta),
    )
    effective["reward_midpoint"] = _clamp_param(
        "reward_midpoint",
        base["reward_midpoint"] * (1.0 - 0.28 * growth_delta - 0.18 * reward_delta + 0.10 * liquidity_delta + 0.10 * pressure_delta),
    )

    # Reward policy sensitivity
    effective["reward_unit_value"] = _clamp_param(
        "reward_unit_value",
        base["reward_unit_value"] * (1.0 + 1.10 * reward_delta),
    )
    effective["max_total_budget"] = _clamp_param(
        "max_total_budget",
        base["max_total_budget"] * (1.0 + 1.30 * reward_delta - 0.15 * liquidity_delta + 0.10 * growth_delta),
    )
    effective["reward_alpha"] = _clamp_param(
        "reward_alpha",
        base["reward_alpha"] * (1.0 + 0.32 * reward_delta + 0.10 * growth_delta - 0.06 * human_delta),
    )
    effective["escrow_rate"] = _clamp_param(
        "escrow_rate",
        base["escrow_rate"] * (1.0 - 0.38 * reward_delta - 0.20 * human_delta + 0.12 * liquidity_delta),
    )

    # Liquidity discipline
    effective["casa_ratio"] = _clamp_param(
        "casa_ratio",
        base["casa_ratio"] + (14.0 * liquidity_delta) - (5.0 * growth_delta) - (6.0 * reward_delta) + (4.0 * quality_delta),
    )
    effective["enable_liquidity_override"] = bool(base.get("enable_liquidity_override", False) or liquidity_delta >= 0.5)

    # Human and execution strain
    effective["total_target"] = _clamp_param(
        "total_target",
        base["total_target"] * (1.0 + 0.55 * pressure_delta + 0.18 * growth_delta - 0.10 * liquidity_delta),
    )
    effective["regional_difficulty"] = _clamp_param(
        "regional_difficulty",
        base["regional_difficulty"] * (1.0 + 0.20 * growth_delta + 0.95 * pressure_delta + 0.25 * reward_delta - 0.35 * human_delta - 0.18 * quality_delta),
    )
    effective["initial_motivation"] = _clamp_param(
        "initial_motivation",
        base["initial_motivation"] + (14.0 * reward_delta) - (8.0 * pressure_delta) + (18.0 * human_delta) + (4.0 * growth_delta),
    )
    effective["motivation_decay_rate"] = _clamp_param(
        "motivation_decay_rate",
        base["motivation_decay_rate"] * (1.0 - 0.45 * reward_delta + 0.62 * pressure_delta - 0.42 * human_delta - 0.08 * growth_delta),
    )
    effective["burnout_recovery_rate"] = _clamp_param(
        "burnout_recovery_rate",
        base["burnout_recovery_rate"] * (1.0 + 0.12 * reward_delta - 0.38 * pressure_delta + 0.74 * human_delta),
    )

    # Quality and cannibalization
    effective["cannibal_sensitivity"] = _clamp_param(
        "cannibal_sensitivity",
        base["cannibal_sensitivity"] * (1.0 + 0.34 * growth_delta + 0.28 * reward_delta - 0.78 * quality_delta - 0.10 * liquidity_delta),
    )
    effective["concentration_penalty_thresh"] = _clamp_param(
        "concentration_penalty_thresh",
        base["concentration_penalty_thresh"] + (14.0 * quality_delta) - (6.0 * growth_delta) - (5.0 * reward_delta),
    )
    effective["base_churn_rate"] = _clamp_param(
        "base_churn_rate",
        base["base_churn_rate"] * (1.0 - 0.28 * reward_delta - 0.30 * quality_delta - 0.34 * human_delta + 0.58 * pressure_delta + 0.20 * growth_delta + 0.12 * liquidity_delta),
    )
    effective["retention_period_weeks"] = _clamp_param(
        "retention_period_weeks",
        base["retention_period_weeks"] * (1.0 - 0.38 * reward_delta - 0.42 * human_delta + 0.08 * pressure_delta),
    )

    for key, value in effective.items():
        ss[key] = value
    return effective


REGION_COORDS: Dict[str, Tuple[float, float]] = {
    "تهران": (35.70, 51.42),
    "اصفهان": (32.65, 51.68),
    "شیراز": (29.59, 52.58),
    "مشهد": (36.30, 59.60),
    "تبریز": (38.07, 46.30),
    "اهواز": (31.32, 48.67),
    "کرمان": (30.28, 57.08),
    "رشت": (37.28, 49.58),
    "یزد": (31.90, 54.37),
    "ساری": (36.56, 53.06),
}

def inject_shell_css() -> None:
    st.markdown(SCREENSHOT_SHELL_CSS, unsafe_allow_html=True)


def _render_html(html: str) -> None:
    st.markdown(dedent(html).strip(), unsafe_allow_html=True)


def _escape_html(value: Any) -> str:
    return html_lib.escape(str(value), quote=True)

def optimistic_defaults() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {}
    for meta in (BASE_META, POLICY_META, OP_META, QUAL_META):
        for key, entry in meta.items():
            defaults[key] = entry[1]
    defaults.update({
        "enable_liquidity_override": False,
        "use_profit_gate": True,
        "use_growth_gate": False,
        "use_target_gate": False,
        "scenario_label": "سناریوی فعال متعادل",
        "scenario_label_input": "سناریوی فعال متعادل",
        "monthly_weights": [1.00, 1.02, 1.05, 1.06, 1.08, 1.10],
        "selected_branch_id": None,
        "active_tab": "Executive Overview",
    })
    defaults["qualitative_base_snapshot"] = snapshot_numeric_state(defaults)
    return defaults



def render_policy_context_strip(scenario_label: str, chips: List[Dict[str, str]], note: str = "") -> None:
    chip_html = "".join(
        f'<span class="policy-chip">{html_lib.escape(str(item.get("label", "")))}: {html_lib.escape(str(item.get("value", "")))}</span>'
        for item in chips
    )
    st.markdown(
        f'<div class="policy-context-shell"><div class="policy-context-top"><div><div class="policy-context-title">سیاست جاری: {html_lib.escape(str(scenario_label or "سناریوی فعال"))}</div><div class="policy-context-sub">{html_lib.escape(str(note or "نمودارهای این تب، اجرای زنده سناریوی ترکیبی فعلی را نشان می‌دهند."))}</div></div></div><div class="policy-chip-row">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_helper_cards(items: List[Dict[str, str]]) -> None:
    if not items:
        return
    cards = []
    for item in items:
        cards.append(
            f'<div class="helper-card"><div class="helper-card-title">{html_lib.escape(str(item.get("title", "")))}</div><div class="helper-card-text">{html_lib.escape(str(item.get("text", "")))}</div></div>'
        )
    st.markdown(f'<div class="helper-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_level_compare_cards(cards: List[Dict[str, Any]], active_level: int = 3) -> None:
    blocks = []
    for card in cards:
        level = int(card.get("level", 3))
        active_cls = " active" if level == int(active_level) else ""
        metrics = card.get("metrics", [])
        metrics_html = "".join(
            f'<div class="level-compare-metric"><div class="level-compare-metric-label">{html_lib.escape(str(m.get("label", "")))}</div><div class="level-compare-metric-value">{html_lib.escape(str(m.get("value", "")))}</div></div>'
            for m in metrics[:4]
        )
        blocks.append(
            ''.join([
                f'<div class="level-compare-card{active_cls}">',
                '<div class="level-compare-top">',
                '<div>',
                f'<div class="level-compare-title">{html_lib.escape(str(card.get("caption", "")))}</div>',
                f'<div class="level-compare-value">{html_lib.escape(str(card.get("title", "")))}</div>',
                '</div>',
                f'<span class="policy-chip">سطح {level}</span>',
                '</div>',
                f'<div class="level-compare-note">{html_lib.escape(str(card.get("note", "")))}</div>',
                f'<div class="level-compare-metrics">{metrics_html}</div>',
                '</div>'
            ])
        )
    st.markdown(f'<div class="level-compare-grid">{"".join(blocks)}</div>', unsafe_allow_html=True)


def ensure_session_state() -> None:
    defaults = optimistic_defaults()
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    extra_defaults = {
        "chart_context": {},
        "selected_chart_context": None,
        "selected_branch_context": None,
        "micro_df": pd.DataFrame(),
        "micro_rows": [],
        "micro_metrics": {},
        "micro_kpis": {},
        "micro_html": "",
        "macro_result": None,
        "macro_result_df": pd.DataFrame(),
        "macro_branch_df": pd.DataFrame(),
        "branch_perf_df": pd.DataFrame(),
        "generated_branch_df": pd.DataFrame(),
        "optimization_result": None,
        "uploaded_dfs": {},
        "selected_sheet": None,
        "opt_params": {key: False for key in POLICY_META},
        "active_lever_lab": "reward_intensity",
        "single_lever_lab_cache": {},
        "active_single_lever_payload": {},
    }
    for key, value in extra_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not isinstance(st.session_state.get("qualitative_base_snapshot"), dict):
        st.session_state["qualitative_base_snapshot"] = snapshot_numeric_state(st.session_state)
    if not st.session_state.get("scenario_label_input"):
        st.session_state["scenario_label_input"] = st.session_state.get("scenario_label", "سناریوی فعال متعادل")

def build_config(ss: Any, config_cls: type[SimulationConfig]) -> SimulationConfig:
    monthly_weights = ss.get("monthly_weights") or [1.0] * int(ss.get("duration_months", 6))
    duration = int(ss.get("duration_months", 6))
    if len(monthly_weights) != duration:
        monthly_weights = [1.0] * duration
    payload = {
        "duration_months": duration,
        "initial_balance": float(ss.get("initial_balance", BASE_META["initial_balance"][1])),
        "casa_ratio": float(ss.get("casa_ratio", BASE_META["casa_ratio"][1])) / 100.0,
        "initial_motivation": float(ss.get("initial_motivation", BASE_META["initial_motivation"][1])),
        "retail_share_pct": float(ss.get("retail_share_pct", BASE_META["retail_share_pct"][1])),
        "ftp_rate": float(ss.get("ftp_rate", BASE_META["ftp_rate"][1])),
        "mizan_rate": float(ss.get("mizan_rate", BASE_META["mizan_rate"][1])),
        "competitor_rate": float(ss.get("competitor_rate", BASE_META["competitor_rate"][1])),
        "market_capacity_limit": float(ss.get("market_capacity_limit", BASE_META["market_capacity_limit"][1])),
        "base_churn_rate": float(ss.get("base_churn_rate", BASE_META["base_churn_rate"][1])),
        "total_target": float(ss.get("total_target", BASE_META["total_target"][1])),
        "regional_difficulty": float(ss.get("regional_difficulty", BASE_META["regional_difficulty"][1])),
        "attraction_block_size": float(ss.get("attraction_block_size", POLICY_META["attraction_block_size"][1])),
        "reward_unit_value": float(ss.get("reward_unit_value", POLICY_META["reward_unit_value"][1])),
        "max_total_budget": float(ss.get("max_total_budget", POLICY_META["max_total_budget"][1])),
        "reward_alpha": float(ss.get("reward_alpha", POLICY_META["reward_alpha"][1])),
        "reward_midpoint": float(ss.get("reward_midpoint", POLICY_META["reward_midpoint"][1])),
        "enable_liquidity_override": bool(ss.get("enable_liquidity_override", False)),
        "cannibal_sensitivity": float(ss.get("cannibal_sensitivity", POLICY_META["cannibal_sensitivity"][1])),
        "concentration_penalty_thresh": float(ss.get("concentration_penalty_thresh", POLICY_META["concentration_penalty_thresh"][1])),
        "escrow_rate": float(ss.get("escrow_rate", POLICY_META["escrow_rate"][1])),
        "retention_period_weeks": int(ss.get("retention_period_weeks", OP_META["retention_period_weeks"][1])),
        "motivation_decay_rate": float(ss.get("motivation_decay_rate", OP_META["motivation_decay_rate"][1])),
        "burnout_recovery_rate": float(ss.get("burnout_recovery_rate", OP_META["burnout_recovery_rate"][1])),
        "use_profit_gate": bool(ss.get("use_profit_gate", True)),
        "use_growth_gate": bool(ss.get("use_growth_gate", False)),
        "use_target_gate": bool(ss.get("use_target_gate", False)),
        "monthly_weights": list(monthly_weights),
        "exogenous_inflow_rate": float(ss.get("exogenous_inflow_rate", OP_META["exogenous_inflow_rate"][1])),
    }
    return config_cls(**payload)

def rows_to_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).copy()
    if "week" not in df.columns:
        df["week"] = np.arange(1, len(df) + 1)
    df["week"] = np.arange(1, len(df) + 1)
    if "inflow_total" not in df.columns:
        df["inflow_total"] = df.get("inflow_organic", 0) + df.get("inflow_cannibal", 0) + df.get("inflow_exogenous", 0)
    if "resource_growth" not in df.columns:
        df["resource_growth"] = df["net_inflow"].cumsum() if "net_inflow" in df.columns else df["inflow_total"].cumsum()
    if "cumulative_reward" not in df.columns:
        df["cumulative_reward"] = df.get("weekly_cost", 0).cumsum()
    if "cumulative_eva" not in df.columns:
        df["cumulative_eva"] = df.get("eva", 0).cumsum()
    if "reward_roi_series" not in df.columns:
        numerator = df["cumulative_eva"]
        denominator = df["cumulative_reward"].replace(0, np.nan)
        df["reward_roi_series"] = (numerator / denominator).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "payout_total" not in df.columns and "weekly_cost" in df.columns:
        df["payout_total"] = df["weekly_cost"]
    return df

def _series_trend(series: pd.Series) -> str:
    if series.empty or len(series) < 2:
        return "پایدار"
    delta = float(series.iloc[-1] - series.iloc[0])
    if abs(series.iloc[0]) > 1e-9:
        ratio = delta / abs(float(series.iloc[0]))
    else:
        ratio = 0.0
    if ratio > 0.05:
        return "صعودی"
    if ratio < -0.05:
        return "نزولی"
    return "پایدار"

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default

def _compact_money_label(value: float) -> str:
    val = float(value or 0.0)
    sign = '-' if val < 0 else ''
    aval = abs(val)
    if aval >= 1e12:
        return f"{sign}{aval/1e12:,.2f} همت"
    if aval >= 1e9:
        return f"{sign}{aval/1e9:,.2f} میلیارد"
    if aval >= 1e6:
        return f"{sign}{aval/1e6:,.2f} میلیون"
    return f"{val:,.0f} ریال"

def _display_kpi_value(key: str, kpis: Dict[str, Any]) -> str:
    if key == "کل EVA":
        return _compact_money_label(_numeric_kpi_value(kpis, key))
    if key == "هزینه سیاست":
        return _compact_money_label(float(kpis.get("_policy_cost", 0.0) or 0.0))
    return str(kpis.get(key, '—'))

def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "دستیابی به هدف": "—",
            "کل EVA": "—",
            "ROI": "—",
            "پیک LSI": "—",
            "انگیزه": "—",
            "فرسودگی": "—",
            "_achieved_pct": 0.0,
            "_total_eva": 0.0,
            "_reward_roi": 0.0,
            "_peak_lsi": 0.0,
            "_avg_motivation": 0.0,
            "_avg_burnout": 0.0,
            "_net_growth_pct": 0.0,
            "_policy_cost": 0.0,
            "_total_vol_final": 0.0,
        }
    total_eva = _safe_float(df.get("eva", pd.Series([0])).sum())
    policy_cost = _safe_float(df.get("weekly_cost", pd.Series([0])).sum())
    final_total_vol = _safe_float(df.get("total_vol", pd.Series([0])).iloc[-1])
    initial_total_vol = _safe_float(df.get("total_vol", pd.Series([0])).iloc[0], 1.0)
    net_growth_pct = ((final_total_vol - initial_total_vol) / max(abs(initial_total_vol), 1.0)) * 100.0
    peak_lsi = _safe_float(df.get("lsi", pd.Series([0])).max())
    avg_motivation = _safe_float(df.get("motivation", pd.Series([0])).mean())
    avg_burnout = _safe_float(df.get("burnout", pd.Series([0])).mean())
    reward_roi = total_eva / max(policy_cost, 1.0) if policy_cost > 0 else 0.0
    achieved_pct = 0.0
    if "achieve_ratio" in df.columns:
        achieved_pct = max(0.0, _safe_float(df["achieve_ratio"].iloc[-1]) * 100.0)
    return {
        "دستیابی به هدف": f"{achieved_pct:.1f}%",
        "کل EVA": to_rial(total_eva),
        "ROI": f"{reward_roi:.2f}x",
        "پیک LSI": f"{peak_lsi:.2f}",
        "انگیزه": f"{avg_motivation:.1f}",
        "فرسودگی": f"{avg_burnout:.1f}",
        "رشد مانده (%)": f"{net_growth_pct:.1f}%",
        "هزینه سیاست": to_rial(policy_cost),
        "_achieved_pct": achieved_pct,
        "_total_eva": total_eva,
        "_reward_roi": reward_roi,
        "_peak_lsi": peak_lsi,
        "_avg_motivation": avg_motivation,
        "_avg_burnout": avg_burnout,
        "_net_growth_pct": net_growth_pct,
        "_policy_cost": policy_cost,
        "_total_vol_final": final_total_vol,
    }

def _summary_tags(kpis: Dict[str, Any]) -> List[Tuple[str, str]]:
    peak_lsi = kpis.get("_peak_lsi", 0.0)
    motivation = kpis.get("_avg_motivation", 0.0)
    growth = kpis.get("_net_growth_pct", 0.0)
    tags = []
    tags.append(("tag-blue", "نقدینگی: متعادل" if peak_lsi < 0.40 else "نقدینگی: فشرده" if peak_lsi < 0.55 else "نقدینگی: پرریسک"))
    tags.append(("tag-teal", "رشد: سازنده" if growth > 5 else "رشد: باثبات" if growth > 0 else "رشد: ضعیف"))
    tags.append(("tag-amber", "انگیزش: مناسب" if motivation >= 50 else "انگیزش: قابل توجه" if motivation >= 35 else "انگیزش: نیازمند تقویت"))
    return tags


def _numeric_kpi_value(kpis: Dict[str, Any], key: str) -> float:
    mapping = {
        "دستیابی به هدف": "_achieved_pct",
        "کل EVA": "_total_eva",
        "ROI": "_reward_roi",
        "پیک LSI": "_peak_lsi",
        "انگیزه": "_avg_motivation",
        "فرسودگی": "_avg_burnout",
        "رشد مانده": "_net_growth_pct",
        "رشد مانده (%)": "_net_growth_pct",
    }
    return float(kpis.get(mapping.get(key, ""), 0.0) or 0.0)


def _kpi_status_payload(key: str, value: float) -> Tuple[str, str, str]:
    if key == "پیک LSI":
        if value <= 0.35:
            return "مطلوب", "badge-teal", "↓"
        if value <= CONSTS.LSI_THRESHOLD:
            return "قابل‌پایش", "badge-amber", "→"
        return "پرریسک", "badge-red", "↑"
    if key == "فرسودگی":
        if value <= 30:
            return "مطلوب", "badge-teal", "↓"
        if value <= 45:
            return "قابل‌پایش", "badge-amber", "→"
        return "فشرده", "badge-red", "↑"
    if key == "انگیزه":
        if value >= 55:
            return "مطلوب", "badge-teal", "↑"
        if value >= 40:
            return "قابل‌پایش", "badge-amber", "→"
        return "ضعیف", "badge-red", "↓"
    if key == "ROI":
        if value >= 1.0:
            return "کارا", "badge-teal", "↑"
        if value >= 0.5:
            return "میانه", "badge-amber", "→"
        return "ضعیف", "badge-red", "↓"
    if key == "کل EVA":
        if value > 0:
            return "ارزش‌زا", "badge-teal", "↑"
        if value == 0:
            return "خنثی", "badge-amber", "→"
        return "منفی", "badge-red", "↓"
    if key in {"دستیابی به هدف", "رشد مانده", "رشد مانده (%)"}:
        if value >= 100 or value >= 8:
            return "قوی", "badge-teal", "↑"
        if value >= 0:
            return "میانه", "badge-amber", "→"
        return "ضعیف", "badge-red", "↓"
    return "متعادل", "badge-blue", "→"


def _format_kpi_delta(key: str, delta: float) -> str:
    if abs(delta) < 1e-9:
        return "بدون تغییر نسبت به مبنا"
    sign = "+" if delta > 0 else ""
    if key == "کل EVA":
        return f"{sign}{_compact_money_label(delta)} نسبت به مبنا"
    if key in {"دستیابی به هدف", "رشد مانده", "رشد مانده (%)", "انگیزه", "فرسودگی"}:
        return f"{sign}{delta:.1f} واحد نسبت به مبنا"
    if key == "پیک LSI":
        return f"{sign}{delta:.2f} نسبت به مبنا"
    if key == "ROI":
        return f"{sign}{delta:.2f}x نسبت به مبنا"
    return f"{sign}{delta:.2f} نسبت به مبنا"


def _delta_class(delta: float, key: str) -> str:
    if abs(delta) < 1e-9:
        return "kpi-delta-neutral"
    if key in {"پیک LSI", "فرسودگی"}:
        return "kpi-delta-pos" if delta < 0 else "kpi-delta-neg"
    return "kpi-delta-pos" if delta > 0 else "kpi-delta-neg"


def _tone_class_from_status(status_class: str, prefix: str) -> str:
    mapping = {
        "badge-teal": f"{prefix}-good",
        "badge-amber": f"{prefix}-warn",
        "badge-red": f"{prefix}-bad",
    }
    return mapping.get(status_class, f"{prefix}-neutral")


def _executive_note(kpis: Dict[str, Any], baseline_kpis: Dict[str, Any]) -> str:
    lsi = _numeric_kpi_value(kpis, "پیک LSI")
    motivation = _numeric_kpi_value(kpis, "انگیزه")
    growth = _numeric_kpi_value(kpis, "رشد مانده")
    growth_delta = growth - _numeric_kpi_value(baseline_kpis, "رشد مانده")
    if lsi > CONSTS.LSI_THRESHOLD and motivation < 40:
        return "سناریو هم‌زمان با فشار نقدینگی و افت انرژی رفتاری مواجه است. کاهش شدت اجرا و تقویت حمایت انسانی توصیه می‌شود."
    if lsi > CONSTS.LSI_THRESHOLD:
        return "رشد برقرار است، اما فشار نقدینگی نیازمند احتیاط است. سهم CASA و دامنه پاداش باید نزدیک‌تر پایش شود."
    if growth_delta > 2 and growth > 0:
        return "سناریوی فعال نسبت به مبنا بهبود رشد نشان می‌دهد و هنوز در محدوده قابل‌کنترل قرار دارد."
    if growth > 0:
        return "روند رشد سازنده است، اما مزیت اصلی در حفظ کیفیت جریان ورودی و جلوگیری از drift عددی خواهد بود."
    return "رشد فعلی هنوز شکننده است و نیاز به بازتنظیم محرک جذب، بدون تخریب تراز نقدینگی، وجود دارد."


def render_top_strip(
    kpis: Optional[Dict[str, Any]] = None,
    scenario_label: Optional[str] = None,
    baseline_kpis: Optional[Dict[str, Any]] = None,
) -> None:
    kpis = kpis or {}
    baseline_kpis = baseline_kpis or {}
    scenario_label = scenario_label or "سناریوی فعال"
    tags_html = "".join(
        f'<span class="top-tag {cls}">{_escape_html(text)}</span>'
        for cls, text in _summary_tags(kpis)
    )
    growth = _escape_html(kpis.get("رشد مانده (%)", "—"))
    eva = _escape_html(kpis.get("کل EVA", "—"))
    achieved = _escape_html(kpis.get("دستیابی به هدف", "—"))
    note = _escape_html(_executive_note(kpis, baseline_kpis))

    pill_defs = [
        ("دستیابی به هدف", achieved),
        ("کل EVA", eva),
        ("رشد مانده", growth),
    ]
    pill_html: List[str] = []
    for key, display in pill_defs:
        current_val = _numeric_kpi_value(kpis, key)
        base_val = _numeric_kpi_value(baseline_kpis, key)
        delta = current_val - base_val
        status_text, status_class, arrow = _kpi_status_payload(key, current_val)
        delta_html = _escape_html(_format_kpi_delta(key, delta))
        tone_class = _tone_class_from_status(status_class, "summary-pill")
        pill_html.append(
            ''.join([
                f'<div class="summary-pill {tone_class}" title="{_escape_html(KPI_HELP.get(key, ""))}">',
                '<div class="kpi-top">',
                f'<div class="summary-label">{_escape_html(key)}</div>',
                f'<span class="kpi-status-chip {status_class}">{_escape_html(arrow)} {_escape_html(status_text)}</span>',
                '</div>',
                f'<div class="summary-value">{display}</div>',
                f'<div class="summary-sub {_delta_class(delta, key)}">{delta_html}</div>',
                '</div>',
            ])
        )

    _render_html(
        ''.join([
            '<div class="top-strip">',
            '<div class="top-strip-left">',
            '<div class="top-icon">🏦</div>',
            '<div>',
            '<div class="top-title">بانک ملت | آزمایشگاه سیاست‌گذاری مشوق</div>',
            f'<div class="top-sub">{_escape_html(scenario_label)}</div>',
            f'<div class="top-tags">{tags_html}</div>',
            f'<div class="executive-note">{note}</div>',
            '</div>',
            '</div>',
            f'<div class="top-strip-right">{"".join(pill_html)}</div>',
            '</div>',
        ])
    )


def render_section_header(caption: str, title: str) -> None:
    _render_html(
        f"""
        <div class="section-header">
            <div>
                <div class="section-caption">{_escape_html(caption)}</div>
                <div class="section-title">{_escape_html(title)}</div>
            </div>
        </div>
        """
    )


def format_lab_metric_value(metric: str, value: Any) -> str:
    num = _safe_float(value, default=np.nan)
    if np.isnan(num):
        return "—"
    if metric in {"total_policy_cost", "final_total_vol", "final_inflow", "final_cannibal", "final_organic", "cumulative_reward", "max_total_budget", "reward_unit_value"}:
        return f"{num / 1e9:,.1f} میلیارد"
    if metric in {"cumulative_eva"}:
        return f"{num / 1e12:,.3f} هزار میلیارد"
    if metric in {"avg_motivation", "final_motivation", "final_burnout", "avg_pressure"}:
        return f"{num:,.1f}"
    if metric in {"peak_lsi", "final_pressure", "final_effort", "avg_effort", "avg_churn", "avg_cof", "final_casa_ratio", "signal"}:
        return f"{num:,.3f}"
    if metric in {"reward_roi"}:
        return f"{num:,.1f}x"
    if metric in {"net_growth_pct", "organic_share_pct", "cannibal_share_pct"}:
        return f"{num:+,.1f}%" if metric == "net_growth_pct" else f"{num:,.1f}%"
    return f"{num:,.2f}"


def render_reward_lab_compare_cards(cards: List[Dict[str, Any]], active_level: int) -> None:
    html_chunks: List[str] = []
    for card in cards:
        level = int(card.get("level", 0))
        active = level == int(active_level)
        active_chip = "سطح فعال" if active else "نقطه مقایسه"
        metrics_html = "".join(
            f'<div class="lab-metric-block"><div class="lab-metric-label">{_escape_html(m.get("label", ""))}</div><div class="lab-metric-value">{_escape_html(m.get("value", "—"))}</div></div>'
            for m in card.get("metrics", [])
        )
        html_chunks.append(
            "".join([
                f'<div class="lab-compare-card{" active" if active else ""}">',
                '<div class="lab-card-top">',
                '<div>',
                f'<div class="lab-kicker">سطح {level}</div>',
                f'<div class="lab-card-title">{_escape_html(card.get("title", ""))}</div>',
                '</div>',
                f'<span class="lab-state-chip">{_escape_html(active_chip)}</span>',
                '</div>',
                f'<div class="lab-card-note">{_escape_html(card.get("note", ""))}</div>',
                f'<div class="lab-card-metrics">{metrics_html}</div>',
                '</div>',
            ])
        )
    _render_html(f'<div class="lab-compare-grid">{"".join(html_chunks)}</div>')


def render_single_lever_compare_cards(cards: List[Dict[str, Any]], active_level: int) -> None:
    render_reward_lab_compare_cards(cards, active_level)


def render_focus_metric_cards(cards: List[Dict[str, Any]]) -> None:
    html_chunks: List[str] = []
    for card in cards:
        html_chunks.append(
            f'<div class="focus-card"><div class="focus-card-label">{_escape_html(card.get("label", ""))}</div><div class="focus-card-value">{_escape_html(card.get("value", "—"))}</div></div>'
        )
    _render_html(f'<div class="focus-card-grid">{"".join(html_chunks)}</div>')


def render_lab_badge_row(badges: List[Dict[str, str]]) -> None:
    html_chunks: List[str] = []
    for badge in badges:
        tone = badge.get("tone", "blue")
        cls = f"lab-badge lab-badge-{tone}"
        html_chunks.append(
            f'<span class="{cls}">{_escape_html(badge.get("label", ""))}<small>{_escape_html(badge.get("value", ""))}</small></span>'
        )
    _render_html(f'<div class="lab-badge-row">{"".join(html_chunks)}</div>')


def monthly_average_motivation(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "week" not in df.columns or "motivation" not in df.columns:
        return pd.DataFrame(columns=["month", "avg_motivation"])
    tmp = df[["week", "motivation"]].copy()
    tmp["month"] = ((tmp["week"] - 1) // 4) + 1
    return tmp.groupby("month", as_index=False)["motivation"].mean().rename(columns={"motivation": "avg_motivation"})

def _hex_to_rgba(color: str, alpha: float = 0.12) -> str:
    color = str(color).strip().lstrip('#')
    if len(color) != 6:
        return f"rgba(39,93,255,{alpha})"
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _series_display_name(name: str) -> str:
    mapping = {
        "inflow_total": "ورودی",
        "outflow": "خروجی",
        "motivation": "انگیزه",
        "burnout": "فرسودگی",
        "expected_reward_signal": "پاداش انتظاری",
        "actual_reward_signal": "پاداش واقعی",
        "pressure": "فشار",
        "churn_rate": "نرخ ریزش",
    }
    return mapping.get(str(name), str(name))


def _figure_layout(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.98, xanchor="right", font=dict(size=20, color=PALETTE["text"])),
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FCFDFF",
        margin=dict(l=18, r=18, t=62, b=26),
        font=dict(family="Tahoma, sans-serif", color=PALETTE["text"], size=13),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, x=0.0, font=dict(size=12)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D9E3F2", font=dict(color=PALETTE["text"], size=12)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(size=11, color=PALETTE["muted"]))
    fig.update_yaxes(gridcolor="#E9EEF7", gridwidth=1, zeroline=False, tickfont=dict(size=11, color=PALETTE["muted"]))
    return fig

def make_metric_figure(
    df: pd.DataFrame,
    y: str,
    title: str,
    color: str,
    kind: str = "line",
    x_col: Optional[str] = None,
) -> go.Figure:
    data = df.copy() if df is not None else pd.DataFrame()
    if data.empty or y not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="داده‌ای برای این نمودار موجود نیست.", showarrow=False, font=dict(color=PALETTE["muted"]))
        return _figure_layout(fig, title, height=316)

    resolved_x_col = x_col if x_col and x_col in data.columns else ("week" if "week" in data.columns else None)
    x = data[resolved_x_col] if resolved_x_col else np.arange(1, len(data) + 1)
    x_label = "ماه" if resolved_x_col == "month" else ("هفته" if resolved_x_col == "week" else "دوره")

    fig = go.Figure()
    hover_template = f"{x_label} %{{x}}<br>%{{y:,.2f}}<extra></extra>"
    if kind == "bar":
        fig.add_trace(go.Bar(
            x=x,
            y=data[y],
            marker=dict(color=color, line=dict(width=0)),
            opacity=0.92,
            name=title,
            showlegend=False,
            hovertemplate=hover_template,
        ))
    else:
        fill_targets = {"cumulative_reward", "cumulative_eva", "resource_growth", "total_vol"}
        fig.add_trace(go.Scatter(
            x=x,
            y=data[y],
            mode="lines+markers",
            line=dict(color=color, width=3.4),
            marker=dict(size=4.8, color=color),
            fill="tozeroy" if y in fill_targets else None,
            fillcolor=_hex_to_rgba(color, 0.10) if y in fill_targets else None,
            name=title,
            showlegend=False,
            hovertemplate=hover_template,
        ))
    return _figure_layout(fig, title, height=316)

def make_compare_figure(
    df: pd.DataFrame,
    y1: str,
    y2: str,
    title: str,
    color1: str,
    color2: str,
) -> go.Figure:
    data = df.copy() if df is not None else pd.DataFrame()
    fig = go.Figure()
    if data.empty or y1 not in data.columns or y2 not in data.columns:
        fig.add_annotation(text="داده کافی برای مقایسه وجود ندارد.", showarrow=False, font=dict(color=PALETTE["muted"]))
        return _figure_layout(fig, title, height=316)
    x = data["week"] if "week" in data.columns else np.arange(1, len(data) + 1)
    fig.add_trace(go.Scatter(
        x=x, y=data[y1], mode="lines", line=dict(color=color1, width=3.2),
        name=_series_display_name(y1), hovertemplate="هفته %{x}<br>%{y:,.2f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=x, y=data[y2], mode="lines", line=dict(color=color2, width=3.2),
        name=_series_display_name(y2), hovertemplate="هفته %{x}<br>%{y:,.2f}<extra></extra>"
    ))
    return _figure_layout(fig, title, height=316)

def make_gauge_figure(
    value: float,
    title: str,
    min_val: float,
    max_val: float,
    steps: List[Tuple[float, float, str]],
    threshold: Optional[float] = None,
    suffix: str = "",
) -> go.Figure:
    normalized_steps = [{"range": [a, b], "color": c} for a, b, c in steps]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(value),
        number={"suffix": suffix, "font": {"size": 23, "color": PALETTE["text"]}, "valueformat": ",.2f" if suffix != "x" else ",.1f"},
        title={"text": title, "font": {"size": 15, "color": PALETTE["muted"]}},
        domain={"x": [0.03, 0.97], "y": [0.12, 0.98]},
        gauge={
            "shape": "angular",
            "axis": {"range": [min_val, max_val], "tickwidth": 0, "tickcolor": PALETTE["muted"], "tickfont": {"size": 11}},
            "bar": {"color": PALETTE["primary"], "thickness": 0.16, "line": {"color": PALETTE["primary_dark"], "width": 0}},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": normalized_steps,
            "threshold": {"line": {"color": PALETTE["red"], "width": 5}, "thickness": 0.78, "value": threshold} if threshold is not None else None,
        },
    ))
    fig.update_layout(
        height=278,
        margin=dict(l=18, r=18, t=34, b=18),
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(family="Vazirmatn, Tahoma, Arial", color=PALETTE["text"]),
    )
    return fig

def render_plotly_with_selection(fig: go.Figure, key: str):
    with st.container():
        _render_html('<div class="plotly-shell">')
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=key,
            config={"displayModeBar": False, "displaylogo": False, "responsive": True, "scrollZoom": False},
        )
        _render_html('</div>')
    return None

def _interpret_series(chart_title: str, series: pd.Series) -> str:
    if series is None or series.empty:
        return "داده‌ای برای تحلیل وجود ندارد."
    trend = _series_trend(series)
    start = _safe_float(series.iloc[0])
    end = _safe_float(series.iloc[-1])
    mean_val = _safe_float(series.mean())
    delta_pct = ((end - start) / max(abs(start), 1.0)) * 100.0 if abs(start) > 1e-9 else 0.0
    return f"{chart_title}: روند {trend} با تغییر {delta_pct:+.1f}% و میانگین {mean_val:,.1f} مشاهده می‌شود."

def update_chart_context(event: Any, chart_title: str, scenario_label: str, series: pd.Series) -> None:
    interpretation = _interpret_series(chart_title, pd.Series(series))
    st.session_state.chart_context[chart_title] = interpretation

def render_interpretation_panel() -> None:
    contexts = list(st.session_state.get("chart_context", {}).values())
    kpis = st.session_state.get("micro_kpis", {})
    if not contexts:
        contexts = []
    top_lsi = kpis.get("_peak_lsi", 0.0)
    motivation = kpis.get("_avg_motivation", 0.0)
    growth = kpis.get("_net_growth_pct", 0.0)
    lines = []
    if growth > 5:
        lines.append(("alert-teal", "رشد منابع در مسیر سازنده قرار دارد و ظرفیت توسعه کنترل‌شده وجود دارد."))
    elif growth > 0:
        lines.append(("alert-blue", "رشد موجود باثبات است و نیاز به حفظ کیفیت جریان ورودی دارد."))
    else:
        lines.append(("alert-red", "رشد مانده ضعیف است و باید محرک جذب بازتنظیم شود."))
    if top_lsi > 0.55:
        lines.append(("alert-red", "تنش نقدینگی بالاست و لازم است سهم CASA و شدت پاداش هم‌زمان بازبینی شود."))
    elif top_lsi > CONSTS.LSI_THRESHOLD:
        lines.append(("alert-amber", "فشار نقدینگی قابل توجه است و باید زیر نظر قرار گیرد."))
    else:
        lines.append(("alert-teal", "وضع نقدینگی در محدوده قابل کنترل قرار دارد."))
    if motivation < 35:
        lines.append(("alert-amber", "افت انگیزش در حال شکل‌گیری است و شدت سیاست نیازمند تنظیم است."))
    with st.container():
        st.markdown('<div class="interpretation-panel"><b>جمع‌بندی مدیریتی</b></div>', unsafe_allow_html=True)
        for css, text in lines:
            st.markdown(f'<div class="alert-box {css}">{text}</div>', unsafe_allow_html=True)
        if contexts:
            st.markdown(f'<div class="small-muted" style="margin-top:0.5rem;">{contexts[-1]}</div>', unsafe_allow_html=True)

def render_debug_table(df: pd.DataFrame, label: str = "جدول داده") -> None:
    with st.expander(label, expanded=False):
        st.dataframe(df, use_container_width=True, height=260)

def list_saved_scenarios() -> List[str]:
    return sorted([p.stem for p in SCENARIO_STORE.glob("*.json")])


def save_current_scenario(name: str, ss: Any) -> None:
    safe_name = sanitize_scenario_name(name)
    payload = {k: ss.get(k) for k in list(BASE_META) + list(POLICY_META) + list(OP_META) + list(QUAL_META)}
    payload.update({
        "enable_liquidity_override": bool(ss.get("enable_liquidity_override", False)),
        "use_profit_gate": bool(ss.get("use_profit_gate", True)),
        "use_growth_gate": bool(ss.get("use_growth_gate", False)),
        "use_target_gate": bool(ss.get("use_target_gate", False)),
        "monthly_weights": ss.get("monthly_weights", []),
        "scenario_label": safe_name,
        "qualitative_base_snapshot": ss.get("qualitative_base_snapshot", snapshot_numeric_state(ss)),
    })
    with open(SCENARIO_STORE / f"{safe_name}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_saved_scenario(name: str) -> Dict[str, Any]:
    safe_name = sanitize_scenario_name(name)
    path = SCENARIO_STORE / f"{safe_name}.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return coerce_scenario_payload(json.load(f))


def scenario_kpi_strip(
    kpis: Dict[str, Any],
    helper_map: Optional[Dict[str, str]] = None,
    baseline_kpis: Optional[Dict[str, Any]] = None,
) -> None:
    helper_map = helper_map or {}
    baseline_kpis = baseline_kpis or {}
    display_keys = ["دستیابی به هدف", "کل EVA", "ROI", "پیک LSI", "انگیزه", "فرسودگی"]
    cols = st.columns(len(display_keys))
    for col, key in zip(cols, display_keys):
        with col:
            helper = helper_map.get(key, "")
            tooltip = KPI_HELP.get(key, helper)
            current_val = _numeric_kpi_value(kpis, key)
            base_val = _numeric_kpi_value(baseline_kpis, key)
            delta = current_val - base_val
            status_text, status_class, arrow = _kpi_status_payload(key, current_val)
            display = _escape_html(_display_kpi_value(key, kpis))
            helper_text = _escape_html(helper or tooltip)
            delta_text = _escape_html(_format_kpi_delta(key, delta))
            tone_class = _tone_class_from_status(status_class, "kpi-card")
            _render_html(
                ''.join([
                    f'<div class="kpi-card {tone_class}" title="{_escape_html(tooltip)}">',
                    '<div class="kpi-top">',
                    f'<div class="kpi-label">{_escape_html(key)}</div>',
                    f'<span class="kpi-status-chip {status_class}">{_escape_html(arrow)} {_escape_html(status_text)}</span>',
                    '</div>',
                    f'<div class="kpi-value">{display}</div>',
                    f'<div class="kpi-delta {_delta_class(delta, key)}">{delta_text}</div>',
                    f'<div class="kpi-helper">{helper_text}</div>',
                    '</div>',
                ])
            )

def build_branch_performance_df(branch_snapshots: pd.DataFrame, branch_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if branch_snapshots is None or branch_snapshots.empty:
        return pd.DataFrame()
    df = branch_snapshots.copy()
    if "branch_id" in df.columns:
        df["branch_id"] = df["branch_id"].astype(str)
    if branch_df is not None and not branch_df.empty:
        aux = branch_df.copy()
        aux["branch_id"] = aux["Branch_ID"].astype(str)
        aux = aux.rename(columns={"Branch_Name": "branch_name_src", "Region": "region_src", "Tier": "tier_src"})
        df = df.merge(aux[["branch_id", "branch_name_src", "region_src", "tier_src"]], on="branch_id", how="left")
        df["branch_name"] = df["branch_name"].fillna(df["branch_name_src"])
        df["region"] = df["region"].fillna(df["region_src"])
        df["tier"] = df["tier"].fillna(df["tier_src"])
    df["branch_name"] = df.get("branch_name", pd.Series(["شعبه"] * len(df))).fillna("شعبه")
    df["region"] = df.get("region", pd.Series(["تهران"] * len(df))).fillna("تهران")
    df["tier"] = df.get("tier", pd.Series([2] * len(df))).fillna(2)
    df["lat"] = df["region"].map(lambda x: REGION_COORDS.get(str(x), (35.70, 51.42))[0])
    df["lon"] = df["region"].map(lambda x: REGION_COORDS.get(str(x), (35.70, 51.42))[1])
    lsi_series = df.get("avg_lsi", pd.Series([0.0] * len(df)))
    growth_series = df.get("growth_pct", pd.Series([0.0] * len(df)))
    bands = []
    performance_raw = []
    for lsi, growth in zip(lsi_series, growth_series):
        score = float(growth) - (float(lsi) * 40.0)
        performance_raw.append(score)
        if float(lsi) > 0.55 or float(growth) < -5:
            bands.append("red")
        elif float(lsi) > CONSTS.LSI_THRESHOLD or float(growth) < 2:
            bands.append("yellow")
        else:
            bands.append("green")
    df["performance_band"] = bands
    df["performance_raw"] = performance_raw
    return df

def make_iran_branch_map(
    branch_perf: pd.DataFrame,
    value_col: str = "performance_raw",
    title: str = "نقشه عملکرد شعب",
) -> go.Figure:
    fig = go.Figure()
    if branch_perf is None or branch_perf.empty:
        fig.add_annotation(text="داده شعب برای نقشه موجود نیست.", showarrow=False, font=dict(color=PALETTE["muted"]))
        return _figure_layout(fig, title, height=420)
    band_order = [
        ("green", "#1FAE8B", "مطلوب"),
        ("yellow", "#D9A11D", "نیازمند مراقبت"),
        ("red", "#D14E4E", "پرریسک"),
    ]
    for band, color, label in band_order:
        subset = branch_perf[branch_perf["performance_band"] == band]
        if subset.empty:
            continue
        fig.add_trace(go.Scattergeo(
            lat=subset["lat"],
            lon=subset["lon"],
            text=subset["branch_name"],
            customdata=np.stack([
                subset["branch_id"].astype(str),
                subset["region"].astype(str),
                subset.get("total_eva", pd.Series([0] * len(subset))).astype(float),
            ], axis=1),
            marker=dict(size=11, color=color, line=dict(width=1.5, color="#FFFFFF")),
            name=label,
            hovertemplate="<b>%{text}</b><br>کد شعبه: %{customdata[0]}<br>منطقه: %{customdata[1]}<br>EVA: %{customdata[2]:,.0f}<extra></extra>",
        ))
    fig.update_geos(
        scope="asia",
        center=dict(lat=32.5, lon=53.5),
        projection_scale=4.6,
        showcountries=True,
        countrycolor="#C6D1E0",
        showcoastlines=True,
        coastlinecolor="#C6D1E0",
        showland=True,
        landcolor="#F3F7FC",
        showocean=True,
        oceancolor="#E7F0FA",
        showlakes=True,
        lakecolor="#E7F0FA",
        bgcolor=PALETTE["panel"],
    )
    fig.update_layout(
        title=dict(text=title, x=0.98, xanchor="right"),
        height=430,
        paper_bgcolor=PALETTE["panel"],
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(orientation="v", y=0.95, x=1.02),
    )
    return fig

def update_map_context(event: Any, branch_df: pd.DataFrame) -> None:
    return None

def render_branch_detail_panel(branch_df: Optional[pd.DataFrame] = None, key: str = "branch_detail") -> None:
    df = branch_df if branch_df is not None else st.session_state.get("branch_perf_df")
    if df is None or len(df) == 0:
        st.info("برای نمایش جزئیات شعبه، داده کافی موجود نیست.")
        return
    options = df["branch_id"].astype(str).tolist()
    default_index = 0
    current_id = st.session_state.get("selected_branch_id")
    if current_id in options:
        default_index = options.index(current_id)
    selected = st.selectbox("شعبه کانونی", options, index=default_index, key=key)
    st.session_state["selected_branch_id"] = selected
    row = df[df["branch_id"].astype(str) == str(selected)].iloc[0].to_dict()
    st.session_state["selected_branch_context"] = row
    band_map = {"green": ("مطلوب", "alert-teal"), "yellow": ("نیازمند مراقبت", "alert-amber"), "red": ("بحرانی", "alert-red")}
    band_label, band_css = band_map.get(row.get("performance_band"), ("نامشخص", "alert-blue"))
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="section-caption">شعبه منتخب</div>
            <div class="section-title" style="margin-top:0.15rem;">{row.get('branch_name', 'شعبه')}</div>
            <div class="small-muted" style="margin-top:0.35rem;">{row.get('region', '—')} | سطح {row.get('tier', '—')}</div>
            <div class="alert-box {band_css}" style="margin-top:0.75rem;">{band_label}</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.7rem;margin-top:0.8rem;">
                <div><div class="kpi-label">EVA</div><div class="kpi-value">{to_rial(_safe_float(row.get('total_eva', 0)))}</div></div>
                <div><div class="kpi-label">رشد</div><div class="kpi-value">{_safe_float(row.get('growth_pct', 0)):.1f}%</div></div>
                <div><div class="kpi-label">انگیزه</div><div class="kpi-value">{_safe_float(row.get('avg_motivation', 0)):.1f}</div></div>
                <div><div class="kpi-label">LSI</div><div class="kpi-value">{_safe_float(row.get('avg_lsi', 0)):.2f}</div></div>
            </div>
            <div class="small-muted" style="margin-top:0.85rem;">در صورت بروز وضعیت پرریسک، ورود به اتاق عملیات و بازبینی محرک پاداش توصیه می‌شود.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
