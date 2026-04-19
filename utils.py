# ==============================================================================
# FILE: utils.py
# Bank Mellat Policy Lab — Utility Functions, Behavioral Dynamics & Market Math
# Stage 1 Rewrite — 1405/01/02
#
# Structure:
#   §0  System configuration & imports
#   §1  Text & formatting utilities          (LEGACY — app.py / visualization.py)
#   §2  Reward multiplier                    (UPGRADED — 4 strategies + guards)
#   §3  Endogenous behavioral dynamics       (NEW — motivation, burnout, effort)
#   §4  Financial & market physics           (NEW — blended CoF, saturation)
# ==============================================================================

import sys
import os
import io
import random
import warnings
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from IPython.display import display
except Exception:
    def display(*args, **kwargs):
        return None

try:
    from ipywidgets import HTML
except Exception:
    class HTML(str):
        pass
from typing import Any, Dict, List

from config import CONSTS

# ──────────────────────────────────────────────────────────────────────────────
# §0. SYSTEM CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
plt.style.use('seaborn-v0_8-whitegrid')

_EPS = 1e-9  # universal zero-division guard used throughout this module

# ──────────────────────────────────────────────────────────────────────────────
# §1. TEXT & FORMATTING UTILITIES  (LEGACY — do NOT modify signatures)
# ──────────────────────────────────────────────────────────────────────────────
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_RESHAPER = True
except ImportError:
    HAS_RESHAPER = False


def farsi_text(text):
    if not text: return ""
    if HAS_RESHAPER:
        try: return get_display(arabic_reshaper.reshape(str(text)))
        except: return str(text)
    return str(text)


def to_rial(value):
    if value is None: return "0"
    try: raw = float(value)
    except Exception: return str(value)

    div = float(getattr(CONSTS, "UNIT_DIVISOR", 1.0) or 1.0)
    label = str(getattr(CONSTS, "UNIT_LABEL", "ریال") or "ریال")
    v = raw / div

    if label.strip() == "همت" or (div == 1.0 and abs(raw) >= 1e13):
        return f"{raw/1e13:,.2f} همت"
    if abs(v) >= 1e9:
        return f"{v/1e9:.2f} میلیارد "
    if abs(v) >= 1e6:
        return f"{v/1e6:.2f} میلیون "
    return f"{v:,.0f} "


def _money_scale(x):
    try: return float(x) / float(getattr(CONSTS, "UNIT_DIVISOR", 1.0))
    except: return float(x)


def _money_suffix():
    return f" {getattr(CONSTS, 'UNIT_LABEL', 'ریال')}"


# --- اصلاح شده: متغیرها داخل آکولاد قرار گرفتند ---
def log_html(output_widget, message, color="#2c3e50"):
    with output_widget:
        display(HTML(f"<div style='color:{color}; direction:rtl; text-align:right; font-family:Tahoma; font-size:13px;'>{message}</div>"))


def _get_uploaded_file(upload_widget):
    v = getattr(upload_widget, "value", None)
    if not v: return None, None

    item = None
    if isinstance(v, (list, tuple)):
        item = v[0] if len(v) > 0 else None
    elif isinstance(v, dict):
        item = next(iter(v.values()), None)

    if not item: return None, None

    content = item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
    name = item.get("name") if isinstance(item, dict) else getattr(item, "name", None)

    if hasattr(content, "tobytes"):
        content = content.tobytes()

    return name, content


# ──────────────────────────────────────────────────────────────────────────────
# §2. REWARD MULTIPLIER  (UPGRADED — backward-compatible signature)
# ──────────────────────────────────────────────────────────────────────────────

def _reward_multiplier(first, second=None, third=None,
                       *, alpha=None, midpoint=None, threshold=None):
    import math

    # ── resolve arguments ──
    if isinstance(first, str):
        # legacy call: _reward_multiplier("step", 0.9, 0.8)
        mode = first.strip().lower()
        achieve_ratio = float(second) if second is not None else 1.0
        if third is not None:
            threshold = float(third)
        elif threshold is None:
            threshold = 0.8
    elif isinstance(second, str):
        # new call: _reward_multiplier(0.9, "step", alpha=5.0, midpoint=0.8)
        achieve_ratio = float(first)
        mode = second.strip().lower()
        if threshold is None:
            threshold = midpoint if midpoint is not None else 0.8
    else:
        raise TypeError(
            f"Cannot resolve _reward_multiplier signature: "
            f"first={first!r}, second={second!r}"
        )

    if alpha is None:
        alpha = 5.0
    if midpoint is None:
        midpoint = 0.8

    # ── compute scalar multiplier ──
    if mode == "step":
        result = 1.0 if achieve_ratio >= threshold else 0.0
    elif mode == "linear":
        result = max(0.0, min(1.5, achieve_ratio))
    elif mode in ("exp", "exponential"):
        exponent = alpha * (achieve_ratio - midpoint)
        exponent = max(-500.0, min(500.0, exponent))
        result = 1.0 / (1.0 + math.exp(-exponent))
    elif mode == "sigmoid":
        z = -alpha * (achieve_ratio - midpoint)
        z = max(-500.0, min(500.0, z))
        result = 1.0 / (1.0 + math.exp(z))
    elif mode == "convex":
        result = max(0.0, min(1.5, achieve_ratio ** 1.5))
    else:
        raise ValueError(f"Unknown reward mode: {mode!r}")

    return min(3.0, result)



def update_motivation(current_motivation: float,
                      expected_reward: float,
                      actual_reward: float,
                      decay_rate: float,
                      motivation_scale: float = None) -> float:
    r"""Weekly motivation update with expectation-gap feedback.

    The behavioural model follows an **adaptive expectation** framework:

    $$
    M_{t+1} \;=\; M_t \;\times\; (1 - \delta)
              \;+\; \alpha \,\cdot\, \bigl(R^{\text{actual}}_t
                                       - R^{\text{expected}}_t\bigr)
    $$

    where:
    - $M_t$ is motivation at time $t$ (dimensionless, clamped to $[0, 1]$)
    - $\delta$ is ``decay_rate`` (natural weekly erosion of engagement)
    - $\alpha$ is a sensitivity scalar derived from ``motivation_scale``
    - $R^{\text{actual}}$ and $R^{\text{expected}}$ are reward amounts

    **Intuition**: If the branch receives *more* reward than expected,
    motivation rises; if reality disappoints, motivation decays faster.

    Parameters
    ----------
    current_motivation : float
        $M_t \in [0, 1]$.
    expected_reward : float
        Branch's implicit expectation (e.g. last-period reward or target).
    actual_reward : float
        Cash + non-cash reward actually received this period.
    decay_rate : float
        $\delta$, natural weekly decay (``cfg.motivation_decay_rate``).
    motivation_scale : float, optional
        Normaliser so that raw rial-denominated reward gap maps to a
        $[0, 1]$ increment.  Defaults to ``CONSTS.MOTIVATION_SCALE``.

    Returns
    -------
    float
        $M_{t+1}$, clamped to $[0, 1]$.
    """
    if motivation_scale is None:
        motivation_scale = getattr(CONSTS, "MOTIVATION_SCALE", 1e8)

    scale = max(float(motivation_scale), _EPS)
    decay = max(0.0, min(1.0, float(decay_rate)))

    # expectation gap normalised to roughly [-1, +1]
    gap = (float(actual_reward) - float(expected_reward)) / scale

    new_m = float(current_motivation) * (1.0 - decay) + gap

    return max(0.0, min(1.0, new_m))


def update_burnout(current_burnout: float,
                   effort_level: float,
                   effort_threshold: float = 0.7,
                   burnout_rate_up: float = None,
                   burnout_rate_down: float = None) -> float:
    r"""Weekly burnout accumulator with asymmetric hysteresis.

    $$
    B_{t+1} =
    \begin{cases}
        B_t + \beta^{\uparrow}\,(e_t - \bar{e})
            & \text{if } e_t > \bar{e} \\[4pt]
        B_t - \beta^{\downarrow}\,(\bar{e} - e_t)
            & \text{otherwise}
    \end{cases}
    $$

    where:
    - $B_t \in [0, 1]$ is burnout stock
    - $e_t \in [0, 1]$ is current effort level
    - $\bar{e}$ is ``effort_threshold`` (sustainable effort ceiling)
    - $\beta^{\uparrow}$ is the *accumulation* rate (fast)
    - $\beta^{\downarrow}$ is the *recovery* rate (slow)

    **Design choice**: burnout accumulates *faster* than it recovers,
    producing realistic performance asymmetry observed in branch data.

    Parameters
    ----------
    current_burnout : float
        $B_t \in [0, 1]$.
    effort_level : float
        $e_t \in [0, 1]$, output of ``calculate_effort``.
    effort_threshold : float
        Sustainable effort ceiling $\bar{e}$.  Default 0.7.
    burnout_rate_up : float, optional
        $\beta^{\uparrow}$.  Defaults to ``CONSTS.BURNOUT_RATE_UP``.
    burnout_rate_down : float, optional
        $\beta^{\downarrow}$.  Defaults to ``CONSTS.BURNOUT_RATE_DOWN``.

    Returns
    -------
    float
        $B_{t+1}$, clamped to $[0, 1]$.
    """
    if burnout_rate_up is None:
        burnout_rate_up = getattr(CONSTS, "BURNOUT_RATE_UP", 0.05)
    if burnout_rate_down is None:
        burnout_rate_down = getattr(CONSTS, "BURNOUT_RATE_DOWN", 0.02)

    e = max(0.0, min(1.0, float(effort_level)))
    b = max(0.0, min(1.0, float(current_burnout)))
    threshold = max(0.0, min(1.0, float(effort_threshold)))

    if e > threshold:
        b += float(burnout_rate_up) * (e - threshold)
    else:
        b -= float(burnout_rate_down) * (threshold - e)

    return max(0.0, min(1.0, b))


def calculate_effort(motivation: float,
                     burnout: float) -> float:
    r"""Map motivation and burnout to an effective effort level via a
    non-linear interaction.

    $$
    e_t \;=\; M_t \;\times\; \bigl(1 - B_t^{\,2}\bigr)
    $$

    The *quadratic* burnout penalty means:
    - At low burnout ($B < 0.3$), effort tracks motivation almost linearly.
    - At high burnout ($B > 0.7$), effort collapses even if motivation is
      high — matching the empirical "hitting the wall" phenomenon.

    Parameters
    ----------
    motivation : float
        $M_t \in [0, 1]$.
    burnout : float
        $B_t \in [0, 1]$.

    Returns
    -------
    float
        $e_t \in [0, 1]$.
    """
    m = max(0.0, min(1.0, float(motivation)))
    b = max(0.0, min(1.0, float(burnout)))

    effort = m * (1.0 - b * b)

    return max(0.0, min(1.0, effort))


# ──────────────────────────────────────────────────────────────────────────────
# §4. FINANCIAL & MARKET PHYSICS  (NEW — pure functions)
# ──────────────────────────────────────────────────────────────────────────────

def calculate_blended_cof(casa_ratio: float,
                          casa_rate: float,
                          retail_share_pct: float,
                          ftp_rate: float,
                          mizan_rate: float) -> float:
    r"""Three-tier blended Cost of Funds for the branch portfolio.

    The branch liability mix is decomposed into three buckets:

    $$
    \text{CoF}_{\text{blended}} \;=\;
        w_{\text{CASA}}\,\cdot\, r_{\text{CASA}}
      \;+\; w_{\text{retail}}\,\cdot\, r_{\text{FTP}}
      \;+\; w_{\text{wholesale}}\,\cdot\, r_{\text{Mizan}}
    $$

    where the weights are derived from two observable ratios:

    | Tier | Weight $w$ | Rate | Description |
    |------|-----------|------|-------------|
    | **CASA** | ``casa_ratio`` | ``casa_rate`` | Current & savings (cheapest) |
    | **Retail term** | $(1 - \text{casa\_ratio}) \times \text{retail\_share}$ | ``ftp_rate`` | Retail deposits priced at FTP |
    | **Wholesale** | residual | ``mizan_rate`` | Interbank / Mizan (most expensive) |

    Parameters
    ----------
    casa_ratio : float
        Fraction of total deposits that are CASA ($\in [0, 1]$).
    casa_rate : float
        Annualised cost of CASA deposits (e.g. 0.10 for 10 %).
    retail_share_pct : float
        Retail's share of *non-CASA* deposits ($\in [0, 100]$).
    ftp_rate : float
        Funds-transfer-pricing rate for retail term deposits.
    mizan_rate : float
        Interbank (Mizan) rate — the marginal wholesale cost.

    Returns
    -------
    float
        Annualised blended cost of funds (e.g. 0.22 for 22 %).
    """
    # --- clamp inputs ---
    c = max(0.0, min(1.0, float(casa_ratio)))
    r_share = max(0.0, min(1.0, float(retail_share_pct) / 100.0))

    non_casa = 1.0 - c
    w_retail = non_casa * r_share
    w_wholesale = non_casa * (1.0 - r_share)

    cof = (c          * float(casa_rate)
         + w_retail   * float(ftp_rate)
         + w_wholesale * float(mizan_rate))

    return max(0.0, cof)


def logistic_market_saturation(current_share: float,
                               capacity: float,
                               steepness: float = 12.0) -> float:
    r"""Logistic dampening factor as a branch approaches its market capacity.

    Models the empirical observation that deposit attraction becomes
    *exponentially harder* as the branch's market share approaches the
    local ceiling:

    $$
    S(x) \;=\; 1 \;-\; \frac{1}{1 + e^{\,-k\,(x / C \;-\; 0.8)}}
    $$

    where:
    - $x$ = ``current_share`` (branch balance / regional total)
    - $C$ = ``capacity`` (maximum feasible share)
    - $k$ = ``steepness`` (how abruptly returns diminish)

    Behaviour:
    - At $x \ll 0.8\,C$: $S \approx 1.0$ (no dampening)
    - At $x = 0.8\,C$:  $S = 0.5$ (inflection — half capacity left)
    - At $x \to C$:      $S \to 0.0$ (ceiling hit, growth stalls)

    Parameters
    ----------
    current_share : float
        Branch's current deposit balance or market share.
    capacity : float
        Maximum feasible share / balance for this market.
    steepness : float
        Logistic steepness parameter $k$.  Default 12.0.

    Returns
    -------
    float
        Saturation factor $\in (0, 1]$.
    """
    cap = max(float(capacity), _EPS)
    ratio = float(current_share) / cap

    z = float(steepness) * (ratio - 0.8)

    # guard against overflow: if z > 500, sigmoid → 1, so S → 0
    if z > 500.0:
        return 0.0
    # if z < -500, sigmoid → 0, so S → 1
    if z < -500.0:
        return 1.0

    sigmoid = 1.0 / (1.0 + math.exp(-z))

    return max(0.0, 1.0 - sigmoid)

def to_flat_arrays(rows: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """
    Convert MicroEngine.run() output (list of weekly dicts) to
    a dict of 1-D numpy arrays keyed by field name.
    """
    if not rows:
        return {}

    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float, np.number))]

    result: Dict[str, np.ndarray] = {}
    for k in keys:
        result[k] = np.array([row.get(k, 0.0) for row in rows], dtype=float)

    return result



def safe_div(a, b, default=0.0):
    try:
        return a / b if abs(b) > _EPS else default
    except Exception:
        return default


def format_pct(value, digits=1):
    try:
        return f"{float(value):,.{digits}f}%"
    except Exception:
        return str(value)
