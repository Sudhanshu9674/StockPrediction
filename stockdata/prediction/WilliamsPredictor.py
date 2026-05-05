"""
WilliamsPredictor — Larry Williams-inspired trading engine.

Implements:
  1. Williams %R oscillator (overbought / oversold momentum)
  2. Williams Accumulation/Distribution line
  3. Momentum breakout detection (ATR-based)
  4. Seasonality & cycle scoring (monthly return patterns)
  5. Sentiment extremes (crowd reversal via RSI + put/call proxy)
  6. Aggressive compounding simulator ($10K → $1M projection)
  7. Composite "Williams Score" for ranking stocks

All calculations are pure numpy/pandas — no external ML dependencies.
"""

import numpy as np
import pandas as pd
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# 1. Williams %R
# ──────────────────────────────────────────────────────────────────────
def williams_pct_r(high: pd.Series, low: pd.Series, close: pd.Series,
                   period: int = 14) -> pd.Series:
    """Williams %R: ranges from -100 (oversold) to 0 (overbought)."""
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    wr = -100 * (hh - close) / (hh - ll).replace(0, np.nan)
    return wr


# ──────────────────────────────────────────────────────────────────────
# 2. Williams Accumulation/Distribution
# ──────────────────────────────────────────────────────────────────────
def williams_ad(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """
    Williams A/D — measures buying vs selling pressure.
    True Range High (TRH) = max(prev_close, today_high)
    True Range Low  (TRL) = min(prev_close, today_low)
    AD = close - TRL  if close > prev_close
         close - TRH  if close < prev_close
         0            otherwise
    Cumulative sum gives the A/D line.
    """
    prev_close = close.shift(1)
    trh = pd.concat([prev_close, high], axis=1).max(axis=1)
    trl = pd.concat([prev_close, low], axis=1).min(axis=1)

    ad_daily = pd.Series(0.0, index=close.index)
    up = close > prev_close
    dn = close < prev_close
    ad_daily[up] = (close - trl)[up]
    ad_daily[dn] = (close - trh)[dn]
    return ad_daily.cumsum()


# ──────────────────────────────────────────────────────────────────────
# 3. ATR (Average True Range) for position sizing & breakout
# ──────────────────────────────────────────────────────────────────────
def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ──────────────────────────────────────────────────────────────────────
# 4. Momentum Breakout Detection
# ──────────────────────────────────────────────────────────────────────
def detect_breakout(high: pd.Series, low: pd.Series, close: pd.Series,
                    volume: pd.Series, lookback: int = 20,
                    atr_mult: float = 1.5) -> dict:
    """
    Detects if a stock is in a momentum breakout:
    - Price breaks above the highest high of `lookback` days
    - Move > atr_mult × ATR
    - Volume surge > 1.5× average
    Returns dict with breakout flag, direction, strength.
    """
    if len(close) < lookback + 14:
        return {"breakout": False, "direction": "neutral", "strength": 0.0}

    _atr = atr(high, low, close, 14)
    current_atr = float(_atr.iloc[-1]) if not np.isnan(_atr.iloc[-1]) else 1.0

    hh = high.rolling(lookback).max()
    ll = low.rolling(lookback).min()
    avg_vol = volume.rolling(lookback).mean()

    last_close = float(close.iloc[-1])
    prev_hh = float(hh.iloc[-2]) if len(hh) > 1 else last_close
    prev_ll = float(ll.iloc[-2]) if len(ll) > 1 else last_close
    last_vol = float(volume.iloc[-1])
    avg_v = float(avg_vol.iloc[-1]) if not np.isnan(avg_vol.iloc[-1]) else last_vol

    vol_surge = last_vol / avg_v if avg_v > 0 else 1.0
    move_up = last_close - prev_hh
    move_dn = prev_ll - last_close

    if move_up > 0 and move_up > atr_mult * current_atr and vol_surge > 1.3:
        strength = min(1.0, (move_up / current_atr) / 3.0) * min(2.0, vol_surge) / 2.0
        return {"breakout": True, "direction": "bullish", "strength": round(strength, 3)}
    elif move_dn > 0 and move_dn > atr_mult * current_atr and vol_surge > 1.3:
        strength = min(1.0, (move_dn / current_atr) / 3.0) * min(2.0, vol_surge) / 2.0
        return {"breakout": True, "direction": "bearish", "strength": round(strength, 3)}

    return {"breakout": False, "direction": "neutral", "strength": 0.0}


# ──────────────────────────────────────────────────────────────────────
# 5. Seasonality & Cycle Scoring
# ──────────────────────────────────────────────────────────────────────
def seasonality_score(close: pd.Series, current_month: int = None) -> dict:
    """
    Analyse monthly return patterns over available history.
    Returns the average return for the current month and a cycle score.
    """
    if len(close) < 252:
        return {"month_avg_return": 0.0, "cycle_score": 0.0, "best_month": 0,
                "worst_month": 0, "monthly_returns": {}}

    try:
        monthly = close.resample("ME").last().pct_change().dropna()
    except ValueError:
        monthly = close.resample("M").last().pct_change().dropna()
    if monthly.empty:
        return {"month_avg_return": 0.0, "cycle_score": 0.0, "best_month": 0,
                "worst_month": 0, "monthly_returns": {}}

    monthly_means = monthly.groupby(monthly.index.month).mean()
    if current_month is None:
        current_month = pd.Timestamp.now().month

    cur_return = float(monthly_means.get(current_month, 0))
    best_m = int(monthly_means.idxmax()) if not monthly_means.empty else 0
    worst_m = int(monthly_means.idxmin()) if not monthly_means.empty else 0

    # cycle_score: how favourable is the current month vs the full range
    rng = monthly_means.max() - monthly_means.min()
    cycle_score = (cur_return - monthly_means.min()) / rng if rng > 0 else 0.5

    return {
        "month_avg_return": round(cur_return * 100, 2),
        "cycle_score": round(float(cycle_score), 3),
        "best_month": best_m,
        "worst_month": worst_m,
        "monthly_returns": {int(k): round(v * 100, 2) for k, v in monthly_means.items()},
    }


# ──────────────────────────────────────────────────────────────────────
# 6. Sentiment Extreme Detection
# ──────────────────────────────────────────────────────────────────────
def sentiment_extreme(close: pd.Series, volume: pd.Series) -> dict:
    """
    Proxy for crowd sentiment using RSI extremes + volume divergence.
    Williams used commercial hedger data (COT); we approximate with:
    - RSI < 25 → crowd is excessively bearish (contrarian buy)
    - RSI > 75 → crowd is excessively bullish (contrarian sell)
    - Volume divergence: price falling + rising volume = accumulation signal
    """
    if len(close) < 50:
        return {"rsi": 50.0, "signal": "neutral", "crowd_fear": 0.0}

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    last_rsi = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0

    # Volume divergence: 10-day correlation of price change vs volume
    price_chg = close.pct_change().tail(20)
    vol_chg = volume.pct_change().tail(20)
    corr = price_chg.corr(vol_chg) if len(price_chg.dropna()) > 5 else 0.0
    corr = corr if not np.isnan(corr) else 0.0

    # Crowd fear: 0 = neutral, positive = fearful (buy signal), negative = greedy (sell)
    if last_rsi < 25:
        signal = "extreme_fear"
        crowd_fear = (25 - last_rsi) / 25  # 0 → 1
    elif last_rsi > 75:
        signal = "extreme_greed"
        crowd_fear = -(last_rsi - 75) / 25  # 0 → -1
    elif last_rsi < 35:
        signal = "fear"
        crowd_fear = (35 - last_rsi) / 35 * 0.5
    elif last_rsi > 65:
        signal = "greed"
        crowd_fear = -(last_rsi - 65) / 35 * 0.5
    else:
        signal = "neutral"
        crowd_fear = 0.0

    # Volume accumulation bonus: negative price-volume corr suggests smart money buying
    if corr < -0.3 and last_rsi < 40:
        crowd_fear += 0.2  # enhance buy signal

    return {
        "rsi": round(last_rsi, 1),
        "signal": signal,
        "crowd_fear": round(float(crowd_fear), 3),
        "vol_price_corr": round(float(corr), 3),
    }


# ──────────────────────────────────────────────────────────────────────
# 7. Composite Williams Score
# ──────────────────────────────────────────────────────────────────────
def composite_williams_score(wr_value: float, ad_trend: float,
                             breakout: dict, seasonality: dict,
                             sentiment: dict) -> dict:
    """
    Combine all Williams signals into a single 0-100 score.

    Weights (Larry Williams style — momentum-heavy):
      - Williams %R signal:    25%
      - A/D trend:             15%
      - Breakout strength:     25%
      - Seasonality:           15%
      - Sentiment contrarian:  20%
    """
    # Williams %R: -100 to 0 → convert to 0-100 buy signal
    # Below -80 = oversold = buy signal = high score
    if wr_value <= -80:
        wr_score = 80 + ((-80 - wr_value) / 20) * 20  # 80-100
    elif wr_value <= -50:
        wr_score = 40 + ((-50 - wr_value) / 30) * 40  # 40-80
    elif wr_value >= -20:
        wr_score = max(0, 20 - (wr_value + 20) / 20 * 20)  # overbought → low
    else:
        wr_score = 30 + ((-20 - wr_value) / 30) * 10  # middle range

    # A/D trend: positive slope = accumulation
    ad_score = min(100, max(0, 50 + ad_trend * 500))  # normalise

    # Breakout
    if breakout["direction"] == "bullish":
        brk_score = 50 + breakout["strength"] * 50
    elif breakout["direction"] == "bearish":
        brk_score = max(0, 50 - breakout["strength"] * 50)
    else:
        brk_score = 30  # neutral — no breakout

    # Seasonality
    seas_score = seasonality["cycle_score"] * 100

    # Sentiment contrarian: crowd_fear > 0 means fearful → buy
    sent_score = 50 + sentiment["crowd_fear"] * 50

    # Weighted composite
    composite = (
        wr_score * 0.25 +
        ad_score * 0.15 +
        brk_score * 0.25 +
        seas_score * 0.15 +
        sent_score * 0.20
    )
    composite = round(min(100, max(0, composite)), 1)

    # Recommendation
    if composite >= 75:
        rec = "STRONG BUY"
    elif composite >= 60:
        rec = "BUY"
    elif composite >= 45:
        rec = "HOLD"
    elif composite >= 30:
        rec = "SELL"
    else:
        rec = "STRONG SELL"

    return {
        "composite": composite,
        "recommendation": rec,
        "wr_score": round(wr_score, 1),
        "ad_score": round(ad_score, 1),
        "breakout_score": round(brk_score, 1),
        "seasonality_score": round(seas_score, 1),
        "sentiment_score": round(sent_score, 1),
    }


# ──────────────────────────────────────────────────────────────────────
# 8. Compounding Simulator ($10K → $1M)
# ──────────────────────────────────────────────────────────────────────
def compound_projection(
    avg_trade_return_pct: float,
    trades_per_month: int = 8,
    win_rate: float = 0.55,
    risk_per_trade_pct: float = 5.0,
    initial_capital: float = 10_000.0,
    months: int = 12,
    target: float = 1_000_000.0,
) -> dict:
    """
    Monte Carlo-style compounding: simulates Williams-style aggressive trading.
    Returns month-by-month equity curve and whether the target is achievable.

    R-multiple model:
      - Risk per trade = ``risk_per_trade_pct`` of *current equity* (the 1R stake).
      - On a win, equity gains ``payoff_ratio × 1R``.
      - On a loss, equity loses ``1R``.
      - Payoff ratio is derived from the user's expected average win vs the
        Williams "cut losses at half the win" rule, so a 5% expected win → 2:1.
    """
    equity = initial_capital
    curve = [{"month": 0, "equity": equity}]
    avg_win = avg_trade_return_pct / 100
    avg_loss = avg_win * 0.5  # Williams "cut losses at half the win"
    # Reward-to-risk: how many R the average winner returns per 1R risked.
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 1.0

    for m in range(1, months + 1):
        for _ in range(trades_per_month):
            risk_amount = equity * (risk_per_trade_pct / 100)
            if np.random.random() < win_rate:
                equity += risk_amount * payoff_ratio
            else:
                equity -= risk_amount
            equity = max(equity, 0)
        curve.append({"month": m, "equity": round(equity, 2)})

    final = equity
    required_monthly = 0.0
    if initial_capital > 0 and target > initial_capital:
        required_monthly = ((target / initial_capital) ** (1 / months) - 1) * 100

    return {
        "final_equity": round(final, 2),
        "target_reached": final >= target,
        "total_return_pct": round((final - initial_capital) / initial_capital * 100, 1),
        "required_monthly_return_pct": round(required_monthly, 2),
        "curve": curve,
    }


def deterministic_projection(
    avg_monthly_return_pct: float,
    initial_capital: float = 10_000.0,
    months: int = 12,
    target: float = 1_000_000.0,
) -> dict:
    """Simple deterministic compounding (no randomness)."""
    equity = initial_capital
    curve = [{"month": 0, "equity": equity}]
    r = avg_monthly_return_pct / 100

    for m in range(1, months + 1):
        equity *= (1 + r)
        curve.append({"month": m, "equity": round(equity, 2)})

    required_monthly = ((target / initial_capital) ** (1 / months) - 1) * 100

    return {
        "final_equity": round(equity, 2),
        "target_reached": equity >= target,
        "total_return_pct": round((equity - initial_capital) / initial_capital * 100, 1),
        "required_monthly_return_pct": round(required_monthly, 2),
        "curve": curve,
    }


# ──────────────────────────────────────────────────────────────────────
# 9. Full Stock Analysis (main entry point)
# ──────────────────────────────────────────────────────────────────────
def analyse_stock(data: pd.DataFrame, ticker: str = "") -> Optional[dict]:
    """
    Run the complete Williams analysis on a single stock's OHLCV DataFrame.
    Returns a dict with all indicators and the composite score, or None on failure.
    """
    required = {"Open", "High", "Low", "Close", "Volume"}
    if data.empty or not required.issubset(data.columns) or len(data) < 60:
        return None

    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    volume = data["Volume"]

    # Williams %R (14-day)
    wr = williams_pct_r(high, low, close, 14)
    last_wr = float(wr.iloc[-1]) if not np.isnan(wr.iloc[-1]) else -50.0

    # Williams A/D
    ad = williams_ad(high, low, close)
    # A/D trend: slope of last 20 days (normalised by price)
    ad_recent = ad.tail(20)
    if len(ad_recent) >= 2:
        ad_slope = (float(ad_recent.iloc[-1]) - float(ad_recent.iloc[0])) / max(1, float(close.iloc[-1]))
    else:
        ad_slope = 0.0

    # ATR
    current_atr = float(atr(high, low, close, 14).iloc[-1])
    current_atr = current_atr if not np.isnan(current_atr) else 0.0

    # Breakout
    brk = detect_breakout(high, low, close, volume)

    # Seasonality
    seas = seasonality_score(close)

    # Sentiment
    sent = sentiment_extreme(close, volume)

    # Composite score
    score = composite_williams_score(last_wr, ad_slope, brk, seas, sent)

    # Historical returns for compounding estimation
    daily_ret = close.pct_change().dropna()
    try:
        monthly_ret = close.resample("ME").last().pct_change().dropna()
    except ValueError:
        monthly_ret = close.resample("M").last().pct_change().dropna()
    avg_monthly = float(monthly_ret.mean()) * 100 if len(monthly_ret) > 3 else 0.0
    volatility = float(daily_ret.std()) * np.sqrt(252) * 100  # annualised vol %

    return {
        "ticker": ticker,
        "current_price": round(float(close.iloc[-1]), 2),
        "williams_r": round(last_wr, 1),
        "williams_r_series": wr,
        "williams_ad_series": ad,
        "ad_slope": round(ad_slope, 4),
        "atr": round(current_atr, 2),
        "breakout": brk,
        "seasonality": seas,
        "sentiment": sent,
        "score": score,
        "avg_monthly_return_pct": round(avg_monthly, 2),
        "annualised_volatility_pct": round(volatility, 1),
    }



# ──────────────────────────────────────────────────────────────────────
# 10. Actionable Trade Signal Generator
# ──────────────────────────────────────────────────────────────────────
def generate_trade_signal(analysis: dict, capital: float = 10_000.0) -> dict:
    """
    Convert Williams analysis into an actionable trade signal.

    Returns:
      - action: BUY / SELL / HOLD
      - entry_price, stop_loss, take_profit_1, take_profit_2
      - position_size_shares, risk_amount
      - hold_period: estimated days to hold
      - reasoning: human-readable explanation
    """
    price = analysis["current_price"]
    atr_val = analysis["atr"]
    score = analysis["score"]["composite"]
    rec = analysis["score"]["recommendation"]
    wr = analysis["williams_r"]
    brk = analysis["breakout"]
    sent = analysis["sentiment"]
    seas = analysis["seasonality"]

    # --- Determine Action ---
    if score >= 60 and rec in ("STRONG BUY", "BUY"):
        action = "BUY"
    elif score <= 35 and rec in ("STRONG SELL", "SELL"):
        action = "SELL"
    else:
        action = "HOLD"

    # --- Entry / Stop / Targets (ATR-based, Larry Williams style) ---
    if action == "BUY":
        entry = round(price, 2)
        stop_loss = round(price - 2.0 * atr_val, 2)   # 2× ATR stop
        tp1 = round(price + 2.0 * atr_val, 2)          # 1:1 risk-reward
        tp2 = round(price + 4.0 * atr_val, 2)          # 1:2 risk-reward
        tp3 = round(price + 6.0 * atr_val, 2)          # 1:3 risk-reward
        risk_per_share = round(price - stop_loss, 2)
    elif action == "SELL":
        entry = round(price, 2)
        stop_loss = round(price + 2.0 * atr_val, 2)    # stop above
        tp1 = round(price - 2.0 * atr_val, 2)
        tp2 = round(price - 4.0 * atr_val, 2)
        tp3 = round(price - 6.0 * atr_val, 2)
        risk_per_share = round(stop_loss - price, 2)
    else:
        entry = round(price, 2)
        stop_loss = None
        tp1, tp2, tp3 = None, None, None
        risk_per_share = 0

    # --- Position Sizing (risk 2% of capital per trade — Williams-style) ---
    risk_capital = capital * 0.02
    if risk_per_share > 0:
        shares = max(1, int(risk_capital / risk_per_share))
        position_value = round(shares * price, 2)
    else:
        shares = 0
        position_value = 0

    # --- Estimated Hold Period ---
    if brk["breakout"] and brk["direction"] == "bullish" and action == "BUY":
        hold_days = "5-15 days (momentum breakout — ride the wave)"
    elif wr <= -80 and action == "BUY":
        hold_days = "10-25 days (oversold bounce — wait for mean reversion)"
    elif wr >= -20 and action == "SELL":
        hold_days = "5-10 days (overbought — expect pullback)"
    elif action != "HOLD":
        hold_days = "10-20 days (standard swing trade)"
    else:
        hold_days = "N/A — no trade"

    # --- Build Reasoning ---
    reasons = []
    if wr <= -80:
        reasons.append(f"Williams %R at {wr:.0f} — deeply OVERSOLD (contrarian buy zone)")
    elif wr <= -50:
        reasons.append(f"Williams %R at {wr:.0f} — approaching oversold territory")
    elif wr >= -20:
        reasons.append(f"Williams %R at {wr:.0f} — OVERBOUGHT (potential sell/short zone)")
    elif wr >= -50:
        reasons.append(f"Williams %R at {wr:.0f} — mid-range, no extreme signal")

    if brk["breakout"]:
        reasons.append(f"{'Bullish' if brk['direction']=='bullish' else 'Bearish'} BREAKOUT detected (strength: {brk['strength']:.0%})")
    if "extreme" in sent["signal"]:
        reasons.append(f"Crowd sentiment at EXTREME ({sent['signal'].replace('_',' ')}) — contrarian opportunity")
    if sent["vol_price_corr"] < -0.3 and sent["rsi"] < 40:
        reasons.append("Smart money accumulation detected (volume divergence)")
    if seas["cycle_score"] >= 0.7:
        reasons.append(f"Seasonality is FAVOURABLE this month (cycle score: {seas['cycle_score']:.0%})")
    elif seas["cycle_score"] <= 0.3:
        reasons.append(f"Seasonality is UNFAVOURABLE this month (cycle score: {seas['cycle_score']:.0%})")
    if analysis["ad_slope"] > 0.02:
        reasons.append("Accumulation/Distribution line trending UP — institutional buying")
    elif analysis["ad_slope"] < -0.02:
        reasons.append("Accumulation/Distribution line trending DOWN — distribution/selling")

    if not reasons:
        reasons.append("No strong signals — stay on the sidelines")

    return {
        "action": action,
        "entry_price": entry,
        "stop_loss": stop_loss,
        "take_profit_1": tp1,
        "take_profit_2": tp2,
        "take_profit_3": tp3,
        "risk_per_share": risk_per_share,
        "shares": shares,
        "position_value": position_value,
        "risk_amount": round(risk_per_share * shares, 2) if shares else 0,
        "hold_period": hold_days,
        "reasoning": reasons,
    }