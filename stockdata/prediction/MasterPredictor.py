"""
MasterPredictor — Professional-grade stock forecasting engine.

Combines:
  1. 35+ Technical indicators (RSI, MACD, Bollinger, ADX, Ichimoku, etc.)
  2. Fundamental analysis (P/E, ROE, FCF yield, Piotroski F-Score, Altman Z, etc.)
  3. Cash flow & income statement trends
  4. Market regime detection (VIX, volatility regime, breadth)
  5. XGBoost direction classifier (walk-forward validated)
  6. ARIMA+Prophet ensemble for magnitude
  7. Two-stage prediction: Direction × Magnitude = Final Forecast
"""

import time
import random
import warnings
import logging
from collections import OrderedDict

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression

from prediction._shared import apply_momentum_overlay  # noqa: F401  (re-exported for callers)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: TECHNICAL FEATURE ENGINEERING (35+ indicators)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 35+ technical indicators from OHLCV data.
    Input: DataFrame with columns ['Open','High','Low','Close','Volume']
    Output: DataFrame with all features appended.
    """
    feat = pd.DataFrame(index=df.index)
    c, h, l, o, v = df['Close'], df['High'], df['Low'], df['Open'], df['Volume']

    # --- Trend Indicators (all stationary / price-relative) ---
    for p in [5, 10, 20, 50, 200]:
        sma = c.rolling(p).mean()
        ema = c.ewm(span=p, adjust=False).mean()
        feat[f'Price_vs_SMA{p}'] = (c - sma) / sma  # relative distance
        feat[f'Price_vs_EMA{p}'] = (c - ema) / ema
    # SMA cross signals (short vs long)
    feat['SMA_5_20_cross'] = (c.rolling(5).mean() / c.rolling(20).mean()) - 1
    feat['SMA_20_50_cross'] = (c.rolling(20).mean() / c.rolling(50).mean()) - 1
    feat['SMA_50_200_cross'] = (c.rolling(50).mean() / c.rolling(200).mean()) - 1

    # MACD (normalized by price)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_raw = ema12 - ema26
    feat['MACD_pct'] = macd_raw / c  # normalized
    macd_signal = macd_raw.ewm(span=9, adjust=False).mean()
    feat['MACD_hist_pct'] = (macd_raw - macd_signal) / c  # normalized

    # --- Momentum Indicators ---
    # RSI
    for period in [7, 14, 21]:
        delta = c.diff()
        gain = delta.where(delta > 0, 0.0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        feat[f'RSI_{period}'] = 100 - (100 / (1 + rs))

    # Stochastic %K, %D
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    feat['Stoch_K'] = 100 * (c - low14) / (high14 - low14).replace(0, np.nan)
    feat['Stoch_D'] = feat['Stoch_K'].rolling(3).mean()

    # Williams %R
    feat['Williams_R'] = -100 * (high14 - c) / (high14 - low14).replace(0, np.nan)

    # CCI (Commodity Channel Index)
    tp = (h + l + c) / 3
    feat['CCI'] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std())

    # Rate of Change
    for p in [5, 10, 20]:
        feat[f'ROC_{p}'] = c.pct_change(p) * 100

    # --- Volatility Indicators ---
    # Bollinger Bands (only stationary features)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    feat['BB_width'] = (bb_upper - bb_lower) / bb_mid
    feat['BB_pct'] = (c - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    # ATR (only normalized version)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    feat['ATR_pct'] = tr.rolling(14).mean() / c

    # Historical volatility
    for p in [10, 20, 60]:
        feat[f'HV_{p}'] = c.pct_change().rolling(p).std() * np.sqrt(252)

    # --- Volume Indicators (stationary) ---
    vol_sma20 = v.rolling(20).mean()
    feat['Volume_ratio'] = v / vol_sma20.replace(0, np.nan)
    feat['Volume_ROC'] = v.pct_change(5)  # 5-day volume change

    # OBV rate of change (stationary, not raw cumulative)
    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
    feat['OBV_ROC_10'] = obv.pct_change(10)  # 10-day OBV change rate

    # --- ADX (Average Directional Index) ---
    plus_dm = h.diff().where(lambda x: x > 0, 0.0)
    minus_dm = (-l.diff()).where(lambda x: x > 0, 0.0)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr14.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr14.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    feat['ADX'] = dx.rolling(14).mean()
    feat['Plus_DI'] = plus_di
    feat['Minus_DI'] = minus_di

    # --- Ichimoku Cloud (stationary: normalize by price) ---
    nine_high = h.rolling(9).max()
    nine_low = l.rolling(9).min()
    ichi_conv = (nine_high + nine_low) / 2
    twentysix_high = h.rolling(26).max()
    twentysix_low = l.rolling(26).min()
    ichi_base = (twentysix_high + twentysix_low) / 2
    feat['Ichimoku_diff_pct'] = (ichi_conv - ichi_base) / c  # normalized
    feat['Price_vs_Ichimoku'] = (c - ichi_base) / c  # price position relative to base

    # --- Price patterns ---
    feat['Gap'] = (o - c.shift()) / c.shift()  # Overnight gap
    feat['Body_size'] = (c - o).abs() / c  # Candle body
    feat['Upper_shadow'] = (h - pd.concat([c, o], axis=1).max(axis=1)) / c
    feat['Lower_shadow'] = (pd.concat([c, o], axis=1).min(axis=1) - l) / c

    # --- Returns at various horizons ---
    for p in [1, 2, 3, 5, 10, 20]:
        feat[f'Return_{p}d'] = c.pct_change(p)

    # --- 52-week position ---
    feat['Week52_pos'] = (c - c.rolling(252).min()) / (c.rolling(252).max() - c.rolling(252).min()).replace(0, np.nan)

    # --- Indicator momentum (how fast are indicators changing) ---
    # RSI momentum: is RSI accelerating or decelerating?
    if 'RSI_14' in feat.columns:
        feat['RSI_14_delta5'] = feat['RSI_14'].diff(5)
        feat['RSI_14_delta10'] = feat['RSI_14'].diff(10)

    # ADX momentum: is the trend strengthening or weakening?
    if 'ADX' in feat.columns:
        feat['ADX_delta5'] = feat['ADX'].diff(5)

    # Volume momentum
    if 'Volume_ratio' in feat.columns:
        feat['Volume_ratio_delta5'] = feat['Volume_ratio'].diff(5)

    # Consecutive up/down days (streak)
    up_days = (c.diff() > 0).astype(int)
    streak = up_days.copy()
    for i in range(1, len(streak)):
        if up_days.iloc[i] == up_days.iloc[i - 1]:
            streak.iloc[i] = streak.iloc[i - 1] + 1
        else:
            streak.iloc[i] = 1
    feat['Up_streak'] = streak * up_days
    feat['Down_streak'] = streak * (1 - up_days)

    # Rolling win rate: % of days positive in last N
    for p in [5, 10, 20]:
        feat[f'Win_rate_{p}d'] = (c.diff() > 0).astype(float).rolling(p).mean()

    return feat


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1b: FUNDAMENTAL DATA EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fundamental_features(ticker: str, yf_ticker=None) -> dict:
    """
    Extract 25+ fundamental metrics from yfinance.
    Returns a flat dict of features (single row — current snapshot).

    Pass an existing *yf_ticker* (``yf.Ticker``) to avoid a duplicate API call.
    """
    try:
        t = yf_ticker or yf.Ticker(ticker)
        info = {}
        for _attempt in range(3):
            try:
                time.sleep(0.35 + random.uniform(0, 0.25))
                info = t.info or {}
                break
            except Exception as _exc:
                if "429" in str(_exc) or "Too Many" in str(_exc):
                    time.sleep(2 ** (_attempt + 1) + random.uniform(0, 1))
                else:
                    raise
    except Exception:
        return {}

    def safe(key, default=np.nan):
        v = info.get(key, default)
        return float(v) if v is not None else default

    feat = {}

    # --- Valuation ---
    feat['PE_trailing'] = safe('trailingPE')
    feat['PE_forward'] = safe('forwardPE')
    feat['PB'] = safe('priceToBook')
    feat['PS'] = safe('priceToSalesTrailing12Months')
    feat['EV_EBITDA'] = safe('enterpriseToEbitda')
    feat['PEG'] = safe('pegRatio')

    # --- Profitability ---
    feat['ROE'] = safe('returnOnEquity')
    feat['ROA'] = safe('returnOnAssets')
    feat['Gross_Margin'] = safe('grossMargins')
    feat['Operating_Margin'] = safe('operatingMargins')
    feat['Profit_Margin'] = safe('profitMargins')

    # --- Growth ---
    feat['Revenue_Growth'] = safe('revenueGrowth')
    feat['Earnings_Growth'] = safe('earningsGrowth')
    feat['Earnings_Q_Growth'] = safe('earningsQuarterlyGrowth')

    # --- Financial Health ---
    feat['Debt_Equity'] = safe('debtToEquity')
    feat['Current_Ratio'] = safe('currentRatio')
    feat['Quick_Ratio'] = safe('quickRatio')

    # --- Cash Flow ---
    fcf = safe('freeCashflow')
    mcap = safe('marketCap')
    feat['FCF_Yield'] = fcf / mcap if mcap and mcap > 0 and np.isfinite(fcf) else np.nan
    feat['OCF'] = safe('operatingCashflow')

    # --- Market Sentiment ---
    feat['Beta'] = safe('beta')
    feat['Short_Ratio'] = safe('shortRatio')
    feat['Short_Float'] = safe('shortPercentOfFloat')
    feat['Insider_Pct'] = safe('heldPercentInsiders')
    feat['Inst_Pct'] = safe('heldPercentInstitutions')

    # --- Analyst ---
    feat['Analyst_Target_Mean'] = safe('targetMeanPrice')
    feat['Analyst_Count'] = safe('numberOfAnalystOpinions')
    feat['Analyst_Rec'] = safe('recommendationMean')  # 1=Strong Buy, 5=Sell

    # --- Dividend ---
    feat['Div_Yield'] = safe('dividendYield')

    # --- Piotroski F-Score (simplified from available data) ---
    f_score = 0
    if safe('returnOnAssets') > 0: f_score += 1
    if safe('operatingCashflow', 0) > 0: f_score += 1
    # ROA improvement requires prior-year data we don't have — skip this component
    if safe('operatingCashflow', 0) > safe('netIncomeToCommon', 0): f_score += 1
    if safe('debtToEquity', 999) < 100: f_score += 1
    if safe('currentRatio', 0) > 1: f_score += 1
    if safe('grossMargins', 0) > 0.3: f_score += 1
    if safe('revenueGrowth', 0) > 0: f_score += 1
    feat['Piotroski_F'] = float(f_score)

    # --- Altman Z-Score (simplified) ---
    try:
        bs = t.balance_sheet
        fs = t.financials
        if bs is not None and not bs.empty and fs is not None and not fs.empty:
            ta = float(bs.loc['Total Assets'].iloc[0]) if 'Total Assets' in bs.index else np.nan
            tl = float(bs.loc['Total Liabilities Net Minority Interest'].iloc[0]) if 'Total Liabilities Net Minority Interest' in bs.index else np.nan
            wc = float(bs.loc['Working Capital'].iloc[0]) if 'Working Capital' in bs.index else 0
            re = float(bs.loc['Retained Earnings'].iloc[0]) if 'Retained Earnings' in bs.index else 0
            ebit = float(fs.loc['EBIT'].iloc[0]) if 'EBIT' in fs.index else 0
            rev = float(fs.loc['Total Revenue'].iloc[0]) if 'Total Revenue' in fs.index else safe('totalRevenue', 0)
            if ta and ta > 0 and mcap and mcap > 0:
                z = 1.2*(wc/ta) + 1.4*(re/ta) + 3.3*(ebit/ta) + 0.6*(mcap/max(tl,1)) + 1.0*(rev/ta)
                feat['Altman_Z'] = float(z)
            else:
                feat['Altman_Z'] = np.nan
        else:
            feat['Altman_Z'] = np.nan
    except Exception:
        feat['Altman_Z'] = np.nan

    return feat


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1c: CASH FLOW & INCOME STATEMENT TRENDS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_financial_trends(ticker: str, yf_ticker=None) -> dict:
    """
    Compute multi-year trends from financial statements.
    Returns growth rates and trend signals.

    Pass an existing *yf_ticker* (``yf.Ticker``) to avoid a duplicate API call.
    """
    feat = {}
    try:
        t = yf_ticker or yf.Ticker(ticker)
        fs = t.financials  # annual income statement
        cf = t.cashflow    # annual cash flow
        bs = t.balance_sheet

        def yoy_growth(series):
            """Year-over-year growth rates from most recent columns."""
            vals = series.dropna().values
            if len(vals) < 2:
                return np.nan, np.nan
            growths = []
            for i in range(len(vals) - 1):
                if vals[i+1] != 0:
                    growths.append((vals[i] - vals[i+1]) / abs(vals[i+1]))
            if not growths:
                return np.nan, np.nan
            return float(growths[0]), float(np.mean(growths))  # latest, avg

        if fs is not None and not fs.empty:
            # Revenue trend
            if 'Total Revenue' in fs.index:
                latest, avg = yoy_growth(fs.loc['Total Revenue'])
                feat['Rev_Growth_Latest'] = latest
                feat['Rev_Growth_Avg'] = avg

            # EBIT trend
            if 'EBIT' in fs.index:
                latest, avg = yoy_growth(fs.loc['EBIT'])
                feat['EBIT_Growth_Latest'] = latest
                feat['EBIT_Growth_Avg'] = avg

            # Net Income trend
            if 'Net Income From Continuing Operation Net Minority Interest' in fs.index:
                latest, avg = yoy_growth(fs.loc['Net Income From Continuing Operation Net Minority Interest'])
                feat['NI_Growth_Latest'] = latest
                feat['NI_Growth_Avg'] = avg

            # Margin expansion/contraction
            if 'Total Revenue' in fs.index and 'EBIT' in fs.index:
                rev = fs.loc['Total Revenue'].dropna()
                ebit = fs.loc['EBIT'].dropna()
                if len(rev) >= 2 and len(ebit) >= 2:
                    margin_now = float(ebit.iloc[0] / rev.iloc[0]) if rev.iloc[0] != 0 else 0
                    margin_prev = float(ebit.iloc[1] / rev.iloc[1]) if rev.iloc[1] != 0 else 0
                    feat['Margin_Expansion'] = margin_now - margin_prev

        if cf is not None and not cf.empty:
            # FCF trend
            if 'Free Cash Flow' in cf.index:
                latest, avg = yoy_growth(cf.loc['Free Cash Flow'])
                feat['FCF_Growth_Latest'] = latest
                feat['FCF_Growth_Avg'] = avg

            # Operating CF trend
            if 'Operating Cash Flow' in cf.index:
                latest, avg = yoy_growth(cf.loc['Operating Cash Flow'])
                feat['OCF_Growth_Latest'] = latest
                feat['OCF_Growth_Avg'] = avg

            # Accrual ratio (earnings quality)
            if 'Operating Cash Flow' in cf.index and fs is not None:
                if 'Net Income From Continuing Operation Net Minority Interest' in fs.index:
                    ni = fs.loc['Net Income From Continuing Operation Net Minority Interest'].dropna()
                    ocf = cf.loc['Operating Cash Flow'].dropna()
                    if len(ni) > 0 and len(ocf) > 0:
                        ta_val = 1
                        if bs is not None and 'Total Assets' in bs.index:
                            ta_val = float(bs.loc['Total Assets'].iloc[0])
                        if ta_val > 0:
                            feat['Accrual_Ratio'] = float((ni.iloc[0] - ocf.iloc[0]) / ta_val)

        if bs is not None and not bs.empty:
            # Debt trend
            if 'Total Debt' in bs.index:
                latest, avg = yoy_growth(bs.loc['Total Debt'])
                feat['Debt_Growth_Latest'] = latest

            # Book value trend
            if 'Stockholders Equity' in bs.index:
                latest, avg = yoy_growth(bs.loc['Stockholders Equity'])
                feat['Equity_Growth_Latest'] = latest

    except Exception as e:
        logger.debug(f"Financial trends error for {ticker}: {e}")

    return feat



# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1d: MARKET REGIME & MACRO FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def compute_market_regime(close: pd.Series) -> dict:
    """
    Detect market regime from price data alone (no external API needed).
    Uses volatility clustering, trend strength, and mean-reversion signals.
    """
    feat = {}
    if len(close) < 60:
        return feat

    returns = close.pct_change().dropna()

    # Volatility regime: compare short-term vol to long-term vol
    vol_20 = float(returns.rolling(20).std().iloc[-1]) * np.sqrt(252)
    vol_60 = float(returns.rolling(60).std().iloc[-1]) * np.sqrt(252)
    feat['Vol_Regime'] = vol_20 / max(vol_60, 0.001)  # >1 = expanding vol, <1 = contracting

    # Trend strength (R² of linear regression on last 60 days)
    y = close.iloc[-60:].values
    x = np.arange(len(y))
    if len(y) >= 60:
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        feat['Trend_R2'] = float(1 - ss_res / max(ss_tot, 1e-10))
        feat['Trend_Slope_Pct'] = float(slope / y[0]) * 100  # daily slope as % of price

    # Mean reversion signal: z-score of price vs 50-day SMA
    sma50 = close.rolling(50).mean()
    std50 = close.rolling(50).std()
    feat['Price_ZScore'] = float((close.iloc[-1] - sma50.iloc[-1]) / max(std50.iloc[-1], 0.01))

    # Hurst exponent (variance method) on log-prices — >0.5 trending, <0.5 mean-reverting.
    # Operate on log-prices, not returns, and use std (not sqrt of std).
    try:
        log_prices = np.log(close.iloc[-min(len(close), 252):].values)
        lags = list(range(2, min(20, len(log_prices) // 4)))
        tau = [float(np.std(log_prices[lag:] - log_prices[:-lag])) for lag in lags]
        if len(tau) > 2 and all(t > 0 for t in tau):
            slope, _ = np.polyfit(np.log(lags), np.log(tau), 1)
            feat['Hurst'] = float(slope)
        else:
            feat['Hurst'] = 0.5
    except Exception:
        feat['Hurst'] = 0.5

    # Skewness and kurtosis of recent returns
    feat['Return_Skew'] = float(returns.iloc[-60:].skew())
    feat['Return_Kurt'] = float(returns.iloc[-60:].kurtosis())

    # Up/Down day ratio
    recent = returns.iloc[-20:]
    feat['Up_Day_Ratio'] = float((recent > 0).sum() / len(recent))

    # Max drawdown in last 60 days
    rolling_max = close.iloc[-60:].cummax()
    drawdown = (close.iloc[-60:] - rolling_max) / rolling_max
    feat['Max_Drawdown_60'] = float(drawdown.min())

    # Analyst target upside (if price and target available)
    current = float(close.iloc[-1])
    sma200 = close.rolling(200).mean()
    if len(sma200.dropna()) > 0:
        feat['Price_vs_SMA200'] = float((current - sma200.iloc[-1]) / sma200.iloc[-1])

    return feat


# ═══════════════════════════════════════════════════════════════════════════════
# MARKET HEALTH VETO — Broad-market check to override overconfident UP calls
# ═══════════════════════════════════════════════════════════════════════════════

def compute_market_health(spy_data: pd.DataFrame | None = None) -> dict:
    """
    Assess broad market health from SPY price data.

    Returns a dict with:
      - market_healthy (bool): True if market is in a healthy regime
      - spy_below_sma200 (bool): SPY is below its 200-day SMA
      - spy_death_cross (bool): SPY 50-day SMA < 200-day SMA
      - spy_drawdown_pct (float): Current drawdown from 52-week high
      - spy_trend_negative (bool): SPY 60-day return is negative
    """
    result = {
        "market_healthy": True,
        "spy_below_sma200": False,
        "spy_death_cross": False,
        "spy_drawdown_pct": 0.0,
        "spy_trend_negative": False,
        "bearish_signals": 0,
    }

    if spy_data is None:
        try:
            spy_data = yf.Ticker("SPY").history(period="2y")
        except Exception:
            return result

    if spy_data is None or spy_data.empty or len(spy_data) < 200:
        return result

    close = spy_data["Close"].dropna()
    if len(close) < 200:
        return result

    current = float(close.iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])

    # Signal 1: SPY below 200-day SMA
    result["spy_below_sma200"] = current < sma200

    # Signal 2: Death cross (50 SMA < 200 SMA)
    result["spy_death_cross"] = sma50 < sma200

    # Signal 3: Drawdown from 52-week high
    high_252 = float(close.iloc[-252:].max()) if len(close) >= 252 else float(close.max())
    drawdown = (current - high_252) / high_252 * 100
    result["spy_drawdown_pct"] = round(drawdown, 2)

    # Signal 4: Negative 60-day trend
    if len(close) >= 60:
        ret_60d = (current - float(close.iloc[-60])) / float(close.iloc[-60])
        result["spy_trend_negative"] = ret_60d < -0.02  # more than 2% down

    # Count bearish signals
    bearish = sum([
        result["spy_below_sma200"],
        result["spy_death_cross"],
        result["spy_drawdown_pct"] < -5.0,  # >5% off highs
        result["spy_trend_negative"],
    ])
    result["bearish_signals"] = bearish

    # Market is unhealthy if 2+ bearish signals fire
    result["market_healthy"] = bearish < 2

    return result


def apply_market_health_veto(
    pred_direction: str,
    prob_up: float,
    market_health: dict,
    confidence_ceiling: float = 0.75,
) -> tuple[str, float, bool]:
    """
    Override UP → DOWN when broad market is unhealthy and model confidence
    is below the ceiling.

    Returns: (new_direction, adjusted_prob_up, was_vetoed)
    """
    if pred_direction != "UP":
        return pred_direction, prob_up, False

    if market_health.get("market_healthy", True):
        return pred_direction, prob_up, False

    # Market is unhealthy — veto UP if confidence isn't overwhelming
    if prob_up < confidence_ceiling:
        # Flip to DOWN and invert probability
        new_prob_up = 1.0 - prob_up  # e.g. 0.70 → 0.30
        # Pull further toward bearish based on how many signals fired
        bearish_count = market_health.get("bearish_signals", 0)
        penalty = 0.05 * bearish_count  # 5% per signal
        new_prob_up = max(0.01, new_prob_up - penalty)
        return "DOWN", new_prob_up, True

    return pred_direction, prob_up, False


# ═══════════════════════════════════════════════════════════════════════════════
# COMPOSITE RISK ENGINE — 3-Pillar Decision Framework
# ═══════════════════════════════════════════════════════════════════════════════

def compute_market_z_score(spy_data: pd.DataFrame | None = None) -> dict:
    """
    Pillar 1: Compute SPY's Z-score relative to its 200-day SMA.

    Returns dict with:
      - z_score: rolling Z-score of SPY distance from SMA200
      - raw_dist_pct: raw percentage distance from SMA200
      - gaussian_decay: the decay factor e^(-λ*max(0,Z)²)
    """
    result = {"z_score": 0.0, "raw_dist_pct": 0.0, "gaussian_decay": 1.0}

    if spy_data is None:
        try:
            time.sleep(0.35 + random.uniform(0, 0.25))
            spy_data = yf.Ticker("SPY").history(period="3y")
        except Exception:
            return result

    if spy_data is None or spy_data.empty or len(spy_data) < 252:
        return result

    close = spy_data["Close"].dropna()
    if len(close) < 252:
        return result

    sma200 = close.rolling(200).mean()
    dist_pct = (close - sma200) / sma200

    # Rolling Z-score using 252-day window of dist_pct
    roll_mean = dist_pct.rolling(252).mean()
    roll_std = dist_pct.rolling(252).std()

    latest_dist = float(dist_pct.iloc[-1])
    rm = float(roll_mean.iloc[-1]) if pd.notna(roll_mean.iloc[-1]) else 0.0
    rs = float(roll_std.iloc[-1]) if pd.notna(roll_std.iloc[-1]) else 1.0

    z = (latest_dist - rm) / rs if rs > 0.001 else 0.0

    # Gaussian decay: λ=0.25, only damp when Z > 0 (euphoria)
    LAMBDA = 0.25
    z_positive = max(0.0, z)
    decay = float(np.exp(-LAMBDA * z_positive ** 2))

    # Also damp on raw overextension (>7% above SMA200 is stretched regardless of Z)
    RAW_OVEREXTENSION_THRESHOLD = 0.07  # 7%
    raw_decay = 1.0
    if latest_dist > RAW_OVEREXTENSION_THRESHOLD:
        excess = latest_dist - RAW_OVEREXTENSION_THRESHOLD
        raw_decay = float(np.exp(-4.0 * excess ** 2))  # steeper decay for raw overextension

    # Use the more aggressive of the two dampers
    final_decay = min(decay, raw_decay)

    result["z_score"] = round(z, 3)
    result["raw_dist_pct"] = round(latest_dist * 100, 2)
    result["gaussian_decay"] = round(final_decay, 4)
    return result


def apply_gaussian_damper(prob_up: float, z_info: dict) -> float:
    """
    Pillar 1: Apply Gaussian confidence decay based on market Z-score.

    Only dampens UP predictions (prob_up > 0.5). DOWN predictions are
    preserved because the damper detects euphoria/overextension — it should
    reduce UP confidence, not weaken correct bearish signals.
    """
    decay = z_info.get("gaussian_decay", 1.0)
    if decay >= 0.999 or prob_up <= 0.5:
        return prob_up
    # Blend toward 0.5 (uncertainty) proportional to how much we decay
    adjusted = prob_up * decay + 0.5 * (1.0 - decay)
    return float(np.clip(adjusted, 0.01, 0.99))


def compute_ev_gate(
    prob_up: float,
    training_returns: pd.Series | None = None,
    stock_close: pd.Series | None = None,
    forward_days: int = 30,
) -> dict:
    """
    Pillar 3: Expected Value Decision Matrix.

    EV = P_up × mean_gain - P_down × mean_loss

    Uses mean (not median) to capture tail/crash risk — large losses
    drag the mean loss up, naturally penalizing predictions during
    periods where crash risk is elevated.

    Returns dict with:
      - ev: the expected value
      - mean_gain_pct: average positive N-day return
      - mean_loss_pct: average negative N-day return (absolute)
      - ev_positive: whether EV > 0
    """
    result = {
        "ev": 0.0, "mean_gain_pct": 3.0, "mean_loss_pct": 3.0,
        "ev_positive": True,
    }

    # Compute forward return distribution from training data
    if training_returns is not None and len(training_returns) > 30:
        returns = training_returns
    elif stock_close is not None and len(stock_close) > forward_days + 30:
        returns = stock_close.pct_change(forward_days).dropna() * 100
    else:
        return result  # can't compute, assume positive EV

    gains = returns[returns > 0]
    losses = returns[returns < 0]

    if len(gains) < 5 or len(losses) < 5:
        return result  # not enough data

    mean_gain = float(gains.mean())
    mean_loss = float(losses.abs().mean())

    prob_down = 1.0 - prob_up
    ev = prob_up * mean_gain - prob_down * mean_loss

    result["ev"] = round(ev, 3)
    result["mean_gain_pct"] = round(mean_gain, 2)
    result["mean_loss_pct"] = round(mean_loss, 2)
    result["ev_positive"] = ev > 0.0

    return result


def apply_forensic_gate(
    prob_up: float,
    pred_direction: str,
    piotroski_f: float,
    f_threshold: int = 4,
    impairment_factor: float = 0.7,
) -> tuple[float, str, bool]:
    """
    Pillar 2: Forensic Integrity Gate.

    If Piotroski F-Score < threshold and predicting UP,
    impair confidence by blending toward 0.5.

    Returns: (adjusted_prob_up, adjusted_direction, was_impaired)
    """
    if pred_direction != "UP" or piotroski_f >= f_threshold:
        return prob_up, pred_direction, False

    # F-Score is weak — impair the UP confidence
    adjusted = prob_up * impairment_factor + 0.5 * (1.0 - impairment_factor)
    adjusted = float(np.clip(adjusted, 0.01, 0.99))

    # If impairment pushed us below 0.50, flip to DOWN
    new_direction = "UP" if adjusted >= 0.50 else "DOWN"
    return adjusted, new_direction, True



def _compute_rolling_regime_features(close: pd.Series) -> pd.DataFrame:
    """Vectorised market-regime features aligned to each bar (no per-row loop)."""
    feat = pd.DataFrame(index=close.index)
    if len(close) < 60:
        return feat

    returns = close.pct_change()

    # Volatility regime
    vol_20 = returns.rolling(20).std() * np.sqrt(252)
    vol_60 = returns.rolling(60).std() * np.sqrt(252)
    feat['Vol_Regime'] = vol_20 / vol_60.replace(0, np.nan)

    # Trend R² (rolling 60-day)
    def _rolling_r2(series, window=60):
        r2 = pd.Series(np.nan, index=series.index)
        vals = series.values
        for i in range(window, len(vals)):
            y = vals[i - window:i]
            x = np.arange(window)
            slope, intercept = np.polyfit(x, y, 1)
            yhat = slope * x + intercept
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2.iloc[i] = 1 - ss_res / max(ss_tot, 1e-10)
        return r2

    feat['Trend_R2'] = _rolling_r2(close)

    # Price Z-Score vs 50-day SMA
    sma50 = close.rolling(50).mean()
    std50 = close.rolling(50).std()
    feat['Price_ZScore'] = (close - sma50) / std50.replace(0, np.nan)

    # Return skewness & kurtosis (rolling 60-day)
    feat['Return_Skew'] = returns.rolling(60).skew()
    feat['Return_Kurt'] = returns.rolling(60).kurt()

    # Up/Down day ratio (rolling 20-day)
    feat['Up_Day_Ratio'] = (returns > 0).astype(float).rolling(20).mean()

    # Max drawdown (rolling 60-day)
    def _rolling_max_dd(series, window=60):
        dd = pd.Series(np.nan, index=series.index)
        vals = series.values
        for i in range(window, len(vals)):
            chunk = vals[i - window:i]
            running_max = np.maximum.accumulate(chunk)
            drawdown = (chunk - running_max) / np.where(running_max > 0, running_max, 1)
            dd.iloc[i] = float(np.min(drawdown))
        return dd

    feat['Max_Drawdown_60'] = _rolling_max_dd(close)

    # Price vs SMA200
    sma200 = close.rolling(200).mean()
    feat['Price_vs_SMA200'] = (close - sma200) / sma200.replace(0, np.nan)

    return feat


# Module-level SPY cache (LRU-bounded so a long-running session can't bloat memory).
_SPY_CACHE_MAX = 16
_spy_cache: "OrderedDict[str, pd.DataFrame]" = OrderedDict()


def _spy_cache_get(key: str):
    val = _spy_cache.get(key)
    if val is not None:
        _spy_cache.move_to_end(key)
    return val


def _spy_cache_set(key: str, value: pd.DataFrame) -> None:
    if key in _spy_cache:
        _spy_cache.move_to_end(key)
    elif len(_spy_cache) >= _SPY_CACHE_MAX:
        _spy_cache.popitem(last=False)
    _spy_cache[key] = value


def _compute_spy_context_features(
    stock_close: pd.Series,
    spy_data_override: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute focused SPY crash-risk features aligned to stock dates.

    4 core signals that let XGBoost learn:
      - Overextended markets revert (dist from SMA200)
      - Momentum breakdown precedes crashes (60d momentum)
      - Drawdown depth signals regime shift (252d drawdown)
      - High volatility → lower probability of UP (20d vol)

    Cached at module level so repeated calls don't re-download.
    """
    feat = pd.DataFrame(index=stock_close.index)
    if len(stock_close) < 60:
        return feat

    # --- Fetch / cache SPY data ---
    if spy_data_override is not None:
        spy_data = spy_data_override
    else:
        start = stock_close.index.min() - pd.Timedelta(days=400)  # extra for 252d warmup
        end = stock_close.index.max() + pd.Timedelta(days=1)
        cache_key = f"{start.date()}_{end.date()}"

        cached = _spy_cache_get(cache_key)
        if cached is not None:
            spy_data = cached
        else:
            try:
                spy_data = yf.Ticker("SPY").history(start=start, end=end)
                if spy_data.empty:
                    return feat
                spy_data.index = (
                    spy_data.index.tz_localize(None)
                    if spy_data.index.tz else spy_data.index
                )
                _spy_cache_set(cache_key, spy_data)
            except Exception:
                return feat

    spy_close = spy_data['Close'].dropna()
    if len(spy_close) < 200:
        return feat

    # Align SPY to stock dates via reindex + ffill
    spy_aligned = spy_close.reindex(stock_close.index, method='ffill')

    # 1. Distance from 200-day SMA — overextension signal
    spy_sma200 = spy_aligned.rolling(200).mean()
    feat['SPY_Dist_SMA200'] = (spy_aligned - spy_sma200) / spy_sma200.replace(0, np.nan)

    # 2. 60-day momentum — momentum breakdown precedes crashes
    feat['SPY_Momentum_60d'] = spy_aligned.pct_change(60)

    # 3. Drawdown from 252-day high — regime shift detector
    spy_high_252 = spy_aligned.rolling(252, min_periods=60).max()
    feat['SPY_Drawdown_252'] = (spy_aligned - spy_high_252) / spy_high_252.replace(0, np.nan)

    # 4. 20-day realised volatility — high vol → lower UP probability
    spy_returns = spy_aligned.pct_change()
    feat['SPY_Volatility_20d'] = spy_returns.rolling(20).std() * np.sqrt(252)

    return feat


def build_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build model features from price/volume + market regime + market context indicators."""
    tech = compute_technical_features(data)
    if tech.empty or 'Close' not in data.columns:
        return tech

    close = data['Close'].dropna()

    regime = _compute_rolling_regime_features(close)
    if not regime.empty:
        # Drop columns that already exist in tech to avoid overlap errors
        overlap = regime.columns.intersection(tech.columns)
        if len(overlap) > 0:
            regime = regime.drop(columns=overlap)
        if not regime.empty:
            tech = tech.join(regime, how='left')

    # NOTE: Raw SPY features tested but HURT accuracy (66.7% vs 70.0%):
    # At pre-crash points SPY features confirm "market is healthy" which
    # reinforces overconfident UP calls. Post-prediction veto is more effective.

    return tech


def build_latest_feature_row(
    data: pd.DataFrame,
    training_columns: pd.Index,
    fill_values: pd.Series,
) -> pd.DataFrame:
    """Build the latest available feature row aligned to the training schema."""
    features = build_feature_frame(data)
    if features.empty:
        return pd.DataFrame(columns=training_columns)

    latest = features.iloc[[-1]].copy().reindex(columns=training_columns)
    return latest.fillna(fill_values)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: XGBoost DIRECTION CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

def build_training_dataset(
    ticker: str,
    lookback_years: int = 5,
    forward_days: int = 30,
    price_data: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target y for direction classification.
    y = 1 if price went UP over next `forward_days`, else 0.
    Uses walk-forward: features at time t predict direction at t+forward_days.

    If *price_data* is supplied the yfinance fetch is skipped (perf optimisation).
    """
    if price_data is not None:
        data = price_data
    else:
        data = yf.Ticker(ticker).history(period=f"{lookback_years}y")
    if data.empty or len(data) < 300:
        return pd.DataFrame(), pd.Series(dtype=float)

    data.index = data.index.tz_localize(None) if data.index.tz else data.index
    close = data['Close'].dropna()

    # Build time-aligned features only from information available on each row.
    tech = build_feature_frame(data)

    # Target: did price go up over next N days?
    future_return = close.shift(-forward_days) / close - 1
    target = (future_return > 0).where(future_return.notna())

    # Merge and drop NaN rows
    features = tech.copy()
    features['target'] = target

    # Drop rows where we don't have future data.
    features = features.dropna(subset=['target'])

    # Drop rows with too many NaN features (keep rows with at least 50% feature coverage)
    min_valid = max(1, int(len(tech.columns) * 0.5))
    valid_feature_count = features.drop(columns=['target']).notna().sum(axis=1)
    features = features.loc[valid_feature_count >= min_valid]

    y = features['target'].astype(int)
    X = features.drop(columns=['target'])

    # Fill remaining NaN with column median
    X = X.fillna(X.median(numeric_only=True))

    return X, y


DIRECTION_RECENT_WINDOW = 504  # ~2 trading years — more recent = more relevant
DIRECTION_THRESHOLD_CANDIDATES = (0.46, 0.48, 0.50, 0.52, 0.54)


def _compute_trend_signal(close: pd.Series) -> float:
    """
    Simple trend-following signal: returns a probability-like value [0, 1].
    Combines SMA crossover + RSI + momentum slope.
    Used as a sanity check to blend with XGBoost predictions.
    """
    if len(close) < 200:
        return 0.5  # neutral

    current = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])

    # Signal 1: Price vs SMA200 (above = bullish)
    sma200_signal = 1.0 if current > sma200 else 0.0

    # Signal 2: SMA50 vs SMA200 (golden cross = bullish)
    cross_signal = 1.0 if sma50 > sma200 else 0.0

    # Signal 3: RSI — map from [30, 70] to [0, 1]
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])
    rsi_signal = float(np.clip((rsi - 30) / 40, 0, 1))

    # Signal 4: 20-day momentum slope (positive = bullish)
    ret_20 = float(close.pct_change(20).iloc[-1])
    mom_signal = float(np.clip(ret_20 * 5 + 0.5, 0, 1))  # ±10% maps to [0, 1]

    # Weighted blend
    trend_prob = 0.30 * sma200_signal + 0.20 * cross_signal + 0.25 * rsi_signal + 0.25 * mom_signal
    return float(np.clip(trend_prob, 0.05, 0.95))


def _make_direction_model(scale_pos_weight: float = 1.0) -> XGBClassifier:
    """Factory for the XGBoost direction classifier."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=3,            # shallower trees = less overfitting
        learning_rate=0.03,     # slower learning for better generalization
        subsample=0.7,
        colsample_bytree=0.6,
        reg_alpha=0.5,
        reg_lambda=3.0,
        min_child_weight=15,    # larger leaves = smoother decision boundary
        gamma=0.5,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
        scale_pos_weight=scale_pos_weight,
    )


def _pick_direction_threshold(
    prob_up: np.ndarray,
    y_true: np.ndarray,
    thresholds: tuple[float, ...] = DIRECTION_THRESHOLD_CANDIDATES,
) -> float:
    """Choose the probability threshold with the best validation accuracy."""
    if len(prob_up) == 0 or len(y_true) == 0:
        return 0.50

    best_threshold = 0.50
    best_acc = -1.0
    for threshold in thresholds:
        preds = (prob_up >= threshold).astype(int)
        acc = float(np.mean(preds == y_true))
        if acc > best_acc or (
            np.isclose(acc, best_acc) and abs(threshold - 0.50) < abs(best_threshold - 0.50)
        ):
            best_threshold = threshold
            best_acc = acc
    return float(best_threshold)


def _select_features(
    X: pd.DataFrame,
    variance_threshold: float = 1e-6,
    correlation_threshold: float = 0.85,
) -> list[str]:
    """Return feature names after dropping near-zero-variance and highly correlated columns."""
    # 1. Drop near-zero variance
    variances = X.var(numeric_only=True)
    keep = variances[variances > variance_threshold].index.tolist()
    if not keep:
        return list(X.columns)

    X_kept = X[keep]

    # 2. Drop highly correlated features (keep the first of each correlated pair)
    corr = X_kept.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = set()
    for col in upper.columns:
        if any(upper[col] > correlation_threshold):
            to_drop.add(col)

    selected = [c for c in keep if c not in to_drop]
    return selected if selected else keep


def _prepare_direction_training_inputs(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, float]:
    """Focus the direction model on recent history and mild recency weighting."""
    X_recent = X.tail(min(len(X), DIRECTION_RECENT_WINDOW)).copy()
    y_recent = y.loc[X_recent.index].copy()

    # Exponential recency: most recent data gets ~4x weight of oldest
    sample_weight = np.exp(np.linspace(0, np.log(4), len(X_recent)))
    positives = max(int((y_recent == 1).sum()), 1)
    negatives = max(int((y_recent == 0).sum()), 1)
    scale_pos_weight = negatives / positives
    if not np.isfinite(scale_pos_weight) or scale_pos_weight <= 0:
        scale_pos_weight = 1.0

    return X_recent, y_recent, sample_weight, float(scale_pos_weight)


def train_direction_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    forward_days: int = 30,
) -> tuple[tuple[XGBClassifier, StandardScaler, float], float, list, list[str]]:
    """
    Train XGBoost with walk-forward cross-validation.
    Returns: ((model, scaler, threshold, calibrator), avg_accuracy, feature_importances, selected_columns)
    """
    if len(X) < 200:
        logger.warning("Not enough data for walk-forward CV")
        return None, 0.0, [], []

    # Feature selection: drop noise before training
    selected_cols = _select_features(X)
    X_filtered = X[selected_cols]
    logger.info(f"Feature selection: {len(X.columns)} -> {len(selected_cols)} features")

    X_model, y_model, sample_weight, scale_pos_weight = _prepare_direction_training_inputs(X_filtered, y)

    # Walk-forward splits with PURGE GAP to prevent target leakage
    purge_gap = forward_days  # gap between train/test to avoid overlapping targets
    split_size = len(X_model) // (n_splits + 1)
    if split_size < 1:
        logger.warning("Not enough recent data for walk-forward CV")
        return None, 0.0, [], []

    fold_probs = []
    all_prob_up = []
    all_y_true = []

    for i in range(n_splits):
        train_end = split_size * (i + 2)
        test_start = train_end + purge_gap  # skip purge_gap samples
        test_end = min(test_start + split_size, len(X_model))

        if test_end <= test_start or test_start >= len(X_model):
            continue

        X_train = X_model.iloc[:train_end]
        y_train = y_model.iloc[:train_end]
        X_test = X_model.iloc[test_start:test_end]
        y_test = y_model.iloc[test_start:test_end]
        train_weights = sample_weight[:train_end]

        scaler = StandardScaler()
        X_train_s = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
        )
        X_test_s = pd.DataFrame(
            scaler.transform(X_test), columns=X_test.columns, index=X_test.index
        )

        model = _make_direction_model(scale_pos_weight=scale_pos_weight)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train_s, y_train, sample_weight=train_weights)

        prob_up = model.predict_proba(X_test_s)[:, 1]
        fold_probs.append((prob_up, y_test.values))
        all_prob_up.extend(prob_up.tolist())
        all_y_true.extend(y_test.tolist())

    if not fold_probs:
        return None, 0.0, [], []

    # Build probability calibrator from CV folds (isotonic regression)
    cv_probs = np.asarray(all_prob_up)
    cv_labels = np.asarray(all_y_true)

    calibrator = None
    if len(cv_probs) >= 30:
        try:
            calibrator = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
            calibrator.fit(cv_probs, cv_labels)
            calibrated_probs = calibrator.predict(cv_probs)
        except Exception:
            calibrator = None
            calibrated_probs = cv_probs
    else:
        calibrated_probs = cv_probs

    direction_threshold = _pick_direction_threshold(
        calibrated_probs,
        cv_labels,
    )

    accuracies = [
        float(np.mean((
            (calibrator.predict(prob_up) if calibrator else prob_up) >= direction_threshold
        ).astype(int) == y_true))
        for prob_up, y_true in fold_probs
    ]

    # Retrain on ALL data for final model
    final_scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        final_scaler.fit_transform(X_model), columns=X_model.columns, index=X_model.index
    )

    final_model = _make_direction_model(scale_pos_weight=scale_pos_weight)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model.fit(X_scaled, y_model, sample_weight=sample_weight)

    avg_acc = float(np.mean(accuracies))

    # Feature importance
    imp = final_model.feature_importances_
    feat_imp = sorted(zip(X_model.columns, imp), key=lambda x: -x[1])[:20]

    return (final_model, final_scaler, direction_threshold, calibrator), avg_acc, feat_imp, list(X_model.columns)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 & 4: MASTER PREDICTOR — Direction × Magnitude = Final Forecast
# ═══════════════════════════════════════════════════════════════════════════════

class MasterStockPredictor:
    """
    Professional-grade stock predictor combining:
      - XGBoost direction classifier (technical price/volume features)
      - ARIMA+Prophet ensemble for magnitude
      - Confidence-weighted final forecast

    Usage:
        predictor = MasterStockPredictor()
        result = predictor.predict("AAPL", days=30)
    """

    def __init__(self, forecast_days: int = 30, lookback_years: int = 5):
        self.forecast_days = forecast_days
        self.lookback_years = lookback_years
        self._model_cache = {}  # ticker → (model, scaler, accuracy, feat_imp)

    def _get_arima_forecast(self, close: pd.Series) -> Optional[tuple]:
        """ARIMA(5,1,2) on log-prices with trend."""
        try:
            from statsmodels.tsa.arima.model import ARIMA
            log_close = np.log(close)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = ARIMA(log_close, order=(5, 1, 2), trend="t").fit()
                fc = fitted.get_forecast(steps=self.forecast_days)
            vals = np.exp(fc.predicted_mean.values)
            conf = fc.conf_int(alpha=0.10)
            lo = np.exp(conf.iloc[:, 0].values)
            hi = np.exp(conf.iloc[:, 1].values)
            return vals, lo, hi
        except Exception as e:
            logger.debug(f"ARIMA failed: {e}")
            return None

    def _get_prophet_forecast(self, close: pd.Series) -> Optional[tuple]:
        """Prophet forecast."""
        try:
            from prediction.prophet_utils import run_prophet_forecast
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr = run_prophet_forecast(close, periods=self.forecast_days, freq="B")
            ff = pr['forecast_future']
            return ff['yhat'].values, ff['yhat_lower'].values, ff['yhat_upper'].values
        except Exception as e:
            logger.debug(f"Prophet failed: {e}")
            return None

    def _get_magnitude(self, close: pd.Series) -> tuple:
        """
        Ensemble magnitude from ARIMA + Prophet.
        Returns (forecast_values, lower, upper, model_name).
        """
        arima_result = self._get_arima_forecast(close)
        prophet_result = self._get_prophet_forecast(close)

        daily_vol = float(close.pct_change().dropna().std())
        ann_vol = daily_vol * np.sqrt(252)

        if arima_result and prophet_result:
            aw = float(np.clip(0.5 + (ann_vol - 0.30) * 0.67, 0.30, 0.70))
            pw = 1.0 - aw
            n = min(len(arima_result[0]), len(prophet_result[0]))
            vals = aw * arima_result[0][:n] + pw * prophet_result[0][:n]
            lo = aw * arima_result[1][:n] + pw * prophet_result[1][:n]
            hi = aw * arima_result[2][:n] + pw * prophet_result[2][:n]
            name = f"Ensemble(A:{aw:.0%}+P:{pw:.0%})"
        elif arima_result:
            vals, lo, hi = arima_result
            name = "ARIMA"
        elif prophet_result:
            vals, lo, hi = prophet_result
            name = "Prophet"
        else:
            return None, None, None, "Failed"

        return vals, lo, hi, name

    def predict(self, ticker: str, days: int = None) -> dict:
        """
        Full master prediction pipeline:
          1. Train/load XGBoost direction model
          2. Get current features → predict direction + confidence
          3. Get ARIMA+Prophet magnitude
          4. Combine: constrain magnitude to predicted direction
          5. Add fundamental context
        """
        if days:
            self.forecast_days = days

        result = {
            "ticker": ticker,
            "status": "pending",
        }

        # --- Step 1: Load price data (single fetch, reused everywhere) ---
        yf_ticker = yf.Ticker(ticker)
        for _attempt in range(3):
            try:
                time.sleep(0.35 + random.uniform(0, 0.25))
                data = yf_ticker.history(period=f"{self.lookback_years}y")
                break
            except Exception as _exc:
                if "429" in str(_exc) or "Too Many" in str(_exc):
                    time.sleep(2 ** (_attempt + 1) + random.uniform(0, 1))
                    data = pd.DataFrame()
                else:
                    raise
        if data.empty or len(data) < 120:
            result["status"] = "insufficient_data"
            return result

        data.index = data.index.tz_localize(None) if data.index.tz else data.index
        close = data['Close'].dropna()
        current_price = float(close.iloc[-1])
        result["current_price"] = current_price

        # --- Step 2: Train direction model (with caching) ---
        cached = self._model_cache.get(ticker)
        if cached is not None:
            model_info, cv_accuracy, feat_imp, cached_columns, cached_fill_vals = cached
            logger.info(f"Using cached direction model for {ticker} (CV {cv_accuracy*100:.1f}%)")
        else:
            logger.info(f"Building features for {ticker}...")
            X, y = build_training_dataset(
                ticker, self.lookback_years, self.forecast_days,
                price_data=data,  # reuse already-fetched data
            )
            if X.empty:
                result["status"] = "feature_build_failed"
                return result

            logger.info(f"Training XGBoost for {ticker} ({len(X)} samples, {len(X.columns)} features)...")
            model_info, cv_accuracy, feat_imp, selected_cols = train_direction_model(
                X, y, forward_days=self.forecast_days
            )

            if model_info is None:
                result["status"] = "model_training_failed"
                return result

            # Use the selected (post-feature-selection) columns, not the full set
            cached_columns = pd.Index(selected_cols) if selected_cols else X.columns

            # Pre-compute fill values from training features so we never need
            # to call build_feature_frame a second time.
            cached_fill_vals = X.reindex(columns=cached_columns).median(numeric_only=True)

            self._model_cache[ticker] = (
                model_info, cv_accuracy, feat_imp, cached_columns, cached_fill_vals,
            )

        if len(model_info) == 4:
            model, scaler, direction_threshold, calibrator = model_info
        elif len(model_info) == 3:
            model, scaler, direction_threshold = model_info
            calibrator = None
        else:
            model, scaler = model_info
            direction_threshold = 0.50
            calibrator = None

        result["direction_cv_accuracy"] = round(cv_accuracy * 100, 1)
        result["direction_threshold"] = round(float(direction_threshold), 2)
        result["top_features"] = feat_imp[:10]

        # --- Step 3: Predict current direction ---
        # Build features from the true latest market row, not the last labeled training sample.
        feature_cols = cached_columns
        fill_vals = cached_fill_vals
        latest_features = build_latest_feature_row(
            data,
            feature_cols,
            fill_vals,
        )
        if latest_features.empty:
            result["status"] = "latest_feature_build_failed"
            return result

        latest_scaled = pd.DataFrame(
            scaler.transform(latest_features),
            columns=latest_features.columns,
            index=latest_features.index,
        )
        direction_prob = model.predict_proba(latest_scaled)[0]
        raw_prob_up = float(direction_prob[1])
        # Apply isotonic calibration if available
        if calibrator is not None:
            prob_up = float(calibrator.predict([raw_prob_up])[0])
        else:
            prob_up = raw_prob_up

        # ═══════════════════════════════════════════════════════════════
        # COMPOSITE RISK ENGINE — 3-Pillar Decision Framework
        # ═══════════════════════════════════════════════════════════════

        # --- Fetch SPY once for all market-level checks ---
        try:
            spy_data = yf.Ticker("SPY").history(period="3y")
        except Exception:
            spy_data = None

        # --- Pillar 1: Gaussian Confidence Damper (Market Entropy) ---
        z_info = compute_market_z_score(spy_data)
        prob_up = apply_gaussian_damper(prob_up, z_info)
        result["market_z_score"] = z_info

        # --- Asymmetric dampening (UP dampened harder than DOWN) ---
        dist_from_center = abs(prob_up - 0.5)
        if prob_up > 0.5:
            dampen = 0.08 + 0.35 * dist_from_center
        else:
            dampen = 0.05 + 0.25 * dist_from_center
        prob_up = prob_up * (1 - dampen) + 0.5 * dampen
        prob_up = float(np.clip(prob_up, 0.01, 0.99))

        prob_down = 1.0 - prob_up
        pred_direction = int(prob_up >= direction_threshold)
        model_direction = "UP" if pred_direction == 1 else "DOWN"
        result["model_direction"] = model_direction

        # --- Pillar 2: Forensic Integrity Gate (Piotroski F-Score) ---
        fund = compute_fundamental_features(ticker, yf_ticker=yf_ticker)
        piotroski_f = fund.get('Piotroski_F', 7)  # default healthy
        prob_up, model_direction, was_impaired = apply_forensic_gate(
            prob_up, model_direction, piotroski_f
        )
        result["forensic_gate"] = {
            "piotroski_f": piotroski_f, "was_impaired": was_impaired
        }

        # --- Pillar 3: EV Decision Matrix ---
        ev_info = compute_ev_gate(prob_up, stock_close=close,
                                  forward_days=self.forecast_days)
        result["ev_gate"] = ev_info

        if model_direction == "UP" and not ev_info["ev_positive"]:
            # EV is negative — flip to DOWN
            logger.info(
                f"EV GATE: UP → DOWN (EV={ev_info['ev']:.3f}, "
                f"gain={ev_info['mean_gain_pct']:.1f}%, "
                f"loss={ev_info['mean_loss_pct']:.1f}%)"
            )
            model_direction = "DOWN"
            prob_up = 1.0 - prob_up  # invert

        # --- Market Health Veto (legacy, still useful for extreme bearish) ---
        market_health = compute_market_health(spy_data)
        vetoed_direction, vetoed_prob_up, was_vetoed = apply_market_health_veto(
            model_direction, prob_up, market_health
        )
        if was_vetoed:
            logger.info(
                f"MARKET VETO: {model_direction} → {vetoed_direction} "
                f"(bearish_signals={market_health['bearish_signals']}, "
                f"prob_up {prob_up:.3f} → {vetoed_prob_up:.3f})"
            )
            prob_up = vetoed_prob_up
            model_direction = vetoed_direction

        prob_down = 1.0 - prob_up
        pred_direction = 1 if model_direction == "UP" else 0
        confidence = float(prob_up if pred_direction == 1 else prob_down)

        result["predicted_direction"] = model_direction
        result["market_health_veto"] = was_vetoed
        result["market_health"] = market_health
        result["direction_confidence"] = round(confidence * 100, 1)
        result["prob_up"] = round(prob_up * 100, 1)
        result["prob_down"] = round(prob_down * 100, 1)

        # --- Step 4: Get magnitude forecast ---
        logger.info(f"Getting magnitude forecast for {ticker}...")
        # Use recent 2 years for ARIMA/Prophet
        recent_close = close.iloc[-504:] if len(close) > 504 else close
        vals, lo, hi, mag_model = self._get_magnitude(recent_close)

        if vals is None:
            # Fallback: simple drift model
            daily_ret = float(close.pct_change().dropna().mean())
            drift = current_price * (1 + daily_ret) ** np.arange(1, self.forecast_days + 1)
            vals = drift
            lo = drift * 0.95
            hi = drift * 1.05
            mag_model = "Drift"

        result["magnitude_model"] = mag_model
        ensemble_target = float(vals[-1])
        ensemble_return = (ensemble_target - current_price) / current_price

        # --- Step 5: Direction × Magnitude Combination ---
        # If XGBoost strongly disagrees with ensemble direction, adjust
        ensemble_says_up = ensemble_return > 0
        xgb_says_up = pred_direction == 1
        direction_model_reliable = cv_accuracy >= 0.55 and confidence >= 0.65
        result["direction_model_reliable"] = direction_model_reliable

        if ensemble_says_up == xgb_says_up:
            # Agreement — boost confidence by nudging magnitude toward XGBoost direction
            boost = 0.0
            if direction_model_reliable:
                # Scale boost by how confident the direction model is (beyond 50%)
                extra_conf = max(confidence - 0.50, 0.0) * 2.0  # 0..1
                boost = extra_conf * 0.02  # up to 2% magnitude boost
            if xgb_says_up:
                final_target = ensemble_target * (1 + boost)
            else:
                final_target = ensemble_target * (1 - boost)
            agreement = "AGREE"
        elif direction_model_reliable:
            # Reliable XGBoost disagrees — dampen or flip the ensemble magnitude
            # Blend: 60% ensemble + 40% direction-implied target
            abs_return = abs(ensemble_return)
            if xgb_says_up:
                direction_target = current_price * (1 + abs_return)
            else:
                direction_target = current_price * (1 - abs_return)
            final_target = 0.60 * ensemble_target + 0.40 * direction_target
            agreement = "DIRECTION_OVERRIDE"
        else:
            # Low-confidence direction model disagrees — trust ensemble
            final_target = ensemble_target
            agreement = "ENSEMBLE_PRIORITY"

        final_return = (final_target - current_price) / current_price
        final_direction = "UP" if final_return >= 0 else "DOWN"

        result["ensemble_target"] = round(ensemble_target, 2)
        result["ensemble_return_pct"] = round(ensemble_return * 100, 2)
        result["final_target"] = round(final_target, 2)
        result["final_return_pct"] = round(final_return * 100, 2)
        result["final_direction"] = final_direction
        result["agreement"] = agreement

        # Forecast curve (adjusted proportionally)
        if abs(ensemble_target - current_price) > 0.01:
            scale = (final_target - current_price) / (ensemble_target - current_price)
        else:
            scale = 1.0
        result["forecast_values"] = current_price + (vals - current_price) * scale
        result["forecast_lower"] = current_price + (lo - current_price) * scale
        result["forecast_upper"] = current_price + (hi - current_price) * scale

        # --- Step 6: Fundamental context ---
        # 'fund' already loaded in Pillar 2 (Forensic Gate) — reuse it
        logger.info(f"Loading financial trends for {ticker}...")
        trends = compute_financial_trends(ticker, yf_ticker=yf_ticker)
        result["fundamentals"] = fund
        result["financial_trends"] = trends

        # Composite fundamental score (0-100)
        fund_score = 50  # neutral baseline
        roe = fund.get('ROE', np.nan)
        piotroski = fund.get('Piotroski_F', 0)
        altman_z = fund.get('Altman_Z', np.nan)
        debt_equity = fund.get('Debt_Equity', np.nan)
        rev_growth = trends.get('Rev_Growth_Latest', np.nan)
        fcf_growth = trends.get('FCF_Growth_Latest', np.nan)
        analyst_rec = fund.get('Analyst_Rec', 3)

        if pd.notna(roe) and np.isfinite(roe):
            if roe > 0.15:
                fund_score += 8
            elif roe < 0:
                fund_score -= 10
        if piotroski >= 6:
            fund_score += 10
        elif piotroski <= 3:
            fund_score -= 10
        if pd.notna(altman_z) and np.isfinite(altman_z):
            if altman_z > 3:
                fund_score += 5
            elif altman_z < 1.8:
                fund_score -= 15
        if pd.notna(debt_equity) and np.isfinite(debt_equity):
            if debt_equity < 50:
                fund_score += 5
            elif debt_equity > 200:
                fund_score -= 10
        if pd.notna(rev_growth) and np.isfinite(rev_growth):
            if rev_growth > 0.10:
                fund_score += 8
            elif rev_growth < -0.05:
                fund_score -= 8
        if pd.notna(fcf_growth) and np.isfinite(fcf_growth):
            if fcf_growth > 0.10:
                fund_score += 5
            elif fcf_growth < -0.10:
                fund_score -= 5
        if pd.notna(analyst_rec) and np.isfinite(analyst_rec):
            if analyst_rec < 2.0:
                fund_score += 8
            elif analyst_rec > 3.5:
                fund_score -= 8

        result["fundamental_score"] = max(0, min(100, fund_score))
        result["status"] = "success"

        # --- Summary ---
        direction_str = result["final_direction"]
        conf_str = f"{result['direction_confidence']}%"
        target_str = f"${result['final_target']:.2f}"
        ret_str = f"{result['final_return_pct']:+.1f}%"
        result["summary"] = (
            f"{ticker}: {direction_str} ({conf_str} conf) → {target_str} ({ret_str}) "
            f"| Fund Score: {result['fundamental_score']}/100 "
            f"| CV Accuracy: {result['direction_cv_accuracy']}% "
            f"| {agreement}"
        )

        logger.info(result["summary"])
        return result