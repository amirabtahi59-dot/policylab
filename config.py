# config.py — پیکربندی جامع سیستم شبیه‌سازی بانک ملت

from dataclasses import dataclass, field
from typing import List, Optional


# ==============================================================================
# 1. BANKING CONSTANTS (ثوابت فیزیک بانکی)
# ==============================================================================

@dataclass
class BankingConstants:
    """ثوابت پویای سیستم بانکی."""
    
    # نسبت‌های هزینه و ریسک
    OPEX_RATIO: float = 0.025
    RISK_CHARGE: float = 0.015
    CAPITAL_RATIO: float = 0.08
    COST_OF_EQUITY: float = 0.45
    # وزن‌های استراتژیک
    CROSS_SELL_WEIGHT: float = 0.3
    
    # نرخ‌های بازار
    BASE_MARKET_RATE: float = 23.0
    COMPETITOR_REACTION: float = 0.5
    INFLATION_RATE: float = 0.40
    
    # آستانه‌های نقدینگی
    LSI_THRESHOLD: float = 0.40
    LSI_PENALTY_SLOPE: float = 2.0
    
    # دینامیک‌های رشد و انگیزش
    NATURAL_WEEKLY_GROWTH: float = 0.002
    MOTIVATION_SCALE: float = 100_000_000
    BURNOUT_RATE_UP: float = 0.05
    BURNOUT_RATE_DOWN: float = 0.02
    
    # کانیبالیزاسیون
    CANNIBAL_BASE_RATE: float = 0.01
    
    # واحد نمایش
    UNIT_LABEL: str = "ریال"
    UNIT_DIVISOR: float = 1.0


CONSTS = BankingConstants()
# ==============================================================================
# 2. UTILITY FUNCTIONS (توابع کمکی)
# ==============================================================================

def _money_scale(value: float) -> float:
    """Return scaling factor based on magnitude."""
    v = abs(value)
    if v >= 1e9: return 1e9
    if v >= 1e6: return 1e6
    if v >= 1e3: return 1e3
    return 1.0

def _money_suffix(value: float) -> str:
    """Return Persian suffix for scaled money."""
    v = abs(value)
    if v >= 1e9: return "میلیارد"
    if v >= 1e6: return "میلیون"
    if v >= 1e3: return "هزار"
    return ""


def to_rial(amount: float, precision: int = 2) -> str:
    """
    تبدیل مبلغ به فرمت خوانا با واحد ریال.
    
    Args:
        amount: مبلغ به ریال
        precision: تعداد رقم اعشار
    Returns:
        رشته فرمت شده مثل "123.45 میلیارد ریال"
    """
    scaled = amount / _money_scale(amount)
    suffix = _money_suffix(amount)
    return f"{scaled:,.{precision}f} {suffix} ریال"


def farsi_text(text: str) -> str:
    """
    پردازش متن فارسی برای نمایش صحیح.
    
    Args:
        text: متن ورودی
    
    Returns:
        متن پردازش شده
    """
    # تبدیل اعداد انگلیسی به فارسی (اختیاری)
    persian_digits = str.maketrans('0123456789', '۰۱۲۳۴۵۶۷۸۹')
    return text.translate(persian_digits)
# ==============================================================================
# 3. SIMULATION CONFIGURATION (پیکربندی شبیه‌سازی)
# ==============================================================================

@dataclass
class SimulationConfig:
    """کلاس پیکربندی جامع شبیه‌سازی."""
    
    # --- زمان و دامنه ---
    duration_months: int
    initial_balance: float
    casa_ratio: float
    initial_motivation: float
    retail_share_pct: float
    
    # --- فیزیک بازار ---
    ftp_rate: float
    mizan_rate: float
    competitor_rate: float
    market_capacity_limit: float
    base_churn_rate: float
    
    # --- اهداف و سختی ---
    total_target: float
    regional_difficulty: float
    
    # --- منطق پاداش (پارامتریک) ---
    attraction_block_size: float
    reward_unit_value: float
    max_total_budget: float
    
    # --- تنظیم منحنی S ---
    reward_alpha: float
    reward_midpoint: float
    
    # --- جریمه‌ها و دروازه‌ها ---
    enable_liquidity_override: bool
    cannibal_sensitivity: float
    concentration_penalty_thresh: float
    
    # --- Escrow و نگهداری ---
    escrow_rate: float
    retention_period_weeks: int
    
    # --- دینامیک‌های انسانی ---
    motivation_decay_rate: float
    burnout_recovery_rate: float
    
    # --- سوییچ‌های منطقی ---
    use_profit_gate: bool
    use_growth_gate: bool
    use_target_gate: bool
    
    # --- فیلدهای با مقدار پیش‌فرض (باید در انتها باشند) ---
    monthly_weights: List[float] = field(default_factory=list)
    weeks: int = field(init=False)

    exogenous_inflow_rate: float = 0.0001  # fraction of market_capacity per week
    
    def __post_init__(self):
        """محاسبه تعداد هفته‌ها و اعتبارسنجی."""
        self.weeks = int(self.duration_months * 4)
        if not self.monthly_weights:
            self.monthly_weights = [1.0] * self.duration_months
        
        # اعتبارسنجی
        assert len(self.monthly_weights) == self.duration_months, \
            "تعداد وزن‌های ماهانه باید برابر duration_months باشد"
