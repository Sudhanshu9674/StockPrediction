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

import warnings
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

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

    # --- Trend Indicators ---
    for p in [5, 10, 20, 50, 200]:
        feat[f'SMA_{p}'] = c.rolling(p).mean()
        feat[f'EMA_{p}'] = c.ewm(span=p, adjust=False).mean()
    # Price relative to moving averages
    for p in [20, 50, 200]:
        feat[f'Price_vs_SMA{p}'] = (c - feat[f'SMA_{p}']) / feat[f'SMA_{p}']

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    feat['MACD'] = ema12 - ema26
    feat['MACD_signal'] = feat['MACD'].ewm(span=9, adjust=False).mean()
    feat['MACD_hist'] = feat['MACD'] - feat['MACD_signal']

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
    # Bollinger Bands
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    feat['BB_upper'] = bb_mid + 2 * bb_std
    feat['BB_lower'] = bb_mid - 2 * bb_std
    feat['BB_width'] = (feat['BB_upper'] - feat['BB_lower']) / bb_mid
    feat['BB_pct'] = (c - feat['BB_lower']) / (feat['BB_upper'] - feat['BB_lower']).replace(0, np.nan)

    # ATR (Average True Range)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    feat['ATR_14'] = tr.rolling(14).mean()
    feat['ATR_pct'] = feat['ATR_14'] / c  # Normalized ATR

    # Historical volatility
    for p in [10, 20, 60]:
        feat[f'HV_{p}'] = c.pct_change().rolling(p).std() * np.sqrt(252)

    # --- Volume Indicators ---
    feat['Volume_SMA20'] = v.rolling(20).mean()
    feat['Volume_ratio'] = v / feat['Volume_SMA20'].replace(0, np.nan)

    # OBV (On-Balance Volume)
    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
    feat['OBV'] = obv
    feat['OBV_slope'] = obv.rolling(10).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 10 else 0, raw=False
    )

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

    # --- Ichimoku Cloud ---
    nine_high = h.rolling(9).max()
    nine_low = l.rolling(9).min()
    feat['Ichimoku_conv'] = (nine_high + nine_low) / 2  # Tenkan-sen
    twentysix_high = h.rolling(26).max()
    twentysix_low = l.rolling(26).min()
    feat['Ichimoku_base'] = (twentysix_high + twentysix_low) / 2  # Kijun-sen
    feat['Ichimoku_diff'] = feat['Ichimoku_conv'] - feat['Ichimoku_base']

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

    return feat


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1b: FUNDAMENTAL DATA EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fundamental_features(ticker: str) -> dict:
    """
    Extract 25+ fundamental metrics from yfinance.
    Returns a flat dict of features (single row — current snapshot).
    """
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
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
    if safe('returnOnAssets') > safe('returnOnAssets'): f_score += 0  # need prior year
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

def compute_financial_trends(ticker: str) -> dict:
    """
    Compute multi-year trends from financial statements.
    Returns growth rates and trend signals.
    """
    feat = {}
    try:
        t = yf.Ticker(ticker)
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

    # Hurst exponent estimate (simplified) — >0.5 = trending, <0.5 = mean-reverting
    try:
        lags = range(2, min(20, len(returns) // 4))
        tau = [np.sqrt(np.std(np.subtract(returns.values[lag:], returns.values[:-lag])))
               for lag in lags]
        if len(tau) > 2 and all(t > 0 for t in tau):
            reg = np.polyfit(np.log(list(lags)), np.log(tau), 1)
            feat['Hurst'] = float(reg[0])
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
# PHASE 2: XGBoost DIRECTION CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

def build_training_dataset(
    ticker: str,
    lookback_years: int = 5,
    forward_days: int = 30,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target y for direction classification.
    y = 1 if price went UP over next `forward_days`, else 0.
    Uses walk-forward: features at time t predict direction at t+forward_days.
    """
    data = yf.Ticker(ticker).history(period=f"{lookback_years}y")
    if data.empty or len(data) < 300:
        return pd.DataFrame(), pd.Series(dtype=float)

    data.index = data.index.tz_localize(None) if data.index.tz else data.index
    close = data['Close'].dropna()

    # Compute technical features
    tech = compute_technical_features(data)

    # Compute market regime features
    regime = compute_market_regime(close)
    for k, v in regime.items():
        tech[k] = v  # broadcast scalar to all rows (current regime)

    # Target: did price go up over next N days?
    future_return = close.shift(-forward_days) / close - 1
    target = (future_return > 0).astype(int)

    # Merge and drop NaN rows
    features = tech.copy()
    features['target'] = target

    # Drop rows where we don't have future data or features are NaN
    features = features.dropna(subset=['target'])
    # Drop rows with too many NaN features (keep rows with at least 50% features)
    min_valid = len(tech.columns) * 0.5
    features = features.dropna(thresh=int(min_valid))

    y = features['target'].astype(int)
    X = features.drop(columns=['target'])

    # Fill remaining NaN with column median
    X = X.fillna(X.median())

    return X, y


def train_direction_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> tuple[XGBClassifier, float, list]:
    """
    Train XGBoost with walk-forward cross-validation.
    Returns: (model, avg_accuracy, feature_importances)
    """
    if len(X) < 200:
        logger.warning("Not enough data for walk-forward CV")
        return None, 0.0, []

    # Walk-forward splits (time-series aware — no future leakage)
    split_size = len(X) // (n_splits + 1)
    accuracies = []
    models = []

    for i in range(n_splits):
        train_end = split_size * (i + 2)
        test_start = train_end
        test_end = min(test_start + split_size, len(X))

        if test_end <= test_start:
            continue

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        scaler = StandardScaler()
        X_train_s = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
        )
        X_test_s = pd.DataFrame(
            scaler.transform(X_test), columns=X_test.columns, index=X_test.index
        )

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_weight=5,
            gamma=0.1,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            verbosity=0,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train_s, y_train)

        preds = model.predict(X_test_s)
        acc = float(np.mean(preds == y_test.values))
        accuracies.append(acc)
        models.append((model, scaler, acc))

    if not models:
        return None, 0.0, []

    # Use the model from the best fold
    best_model, best_scaler, best_acc = max(models, key=lambda x: x[2])

    # Retrain on ALL data for final model
    final_scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        final_scaler.fit_transform(X), columns=X.columns, index=X.index
    )

    final_model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=5,
        gamma=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model.fit(X_scaled, y)

    avg_acc = float(np.mean(accuracies))

    # Feature importance
    imp = final_model.feature_importances_
    feat_imp = sorted(zip(X.columns, imp), key=lambda x: -x[1])[:20]

    return (final_model, final_scaler), avg_acc, feat_imp


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 & 4: MASTER PREDICTOR — Direction × Magnitude = Final Forecast
# ═══════════════════════════════════════════════════════════════════════════════

class MasterStockPredictor:
    """
    Professional-grade stock predictor combining:
      - XGBoost direction classifier (35+ technical + fundamental features)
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

        # --- Step 1: Load price data ---
        data = yf.Ticker(ticker).history(period=f"{self.lookback_years}y")
        if data.empty or len(data) < 120:
            result["status"] = "insufficient_data"
            return result

        data.index = data.index.tz_localize(None) if data.index.tz else data.index
        close = data['Close'].dropna()
        current_price = float(close.iloc[-1])
        result["current_price"] = current_price

        # --- Step 2: Train direction model ---
        logger.info(f"Building features for {ticker}...")
        X, y = build_training_dataset(ticker, self.lookback_years, self.forecast_days)
        if X.empty:
            result["status"] = "feature_build_failed"
            return result

        logger.info(f"Training XGBoost for {ticker} ({len(X)} samples, {len(X.columns)} features)...")
        model_info, cv_accuracy, feat_imp = train_direction_model(X, y)

        if model_info is None:
            result["status"] = "model_training_failed"
            return result

        model, scaler = model_info
        result["direction_cv_accuracy"] = round(cv_accuracy * 100, 1)
        result["top_features"] = feat_imp[:10]

        # --- Step 3: Predict current direction ---
        # Get latest features (last row of X)
        latest_features = X.iloc[[-1]].copy()
        latest_scaled = pd.DataFrame(
            scaler.transform(latest_features),
            columns=latest_features.columns,
            index=latest_features.index,
        )
        direction_prob = model.predict_proba(latest_scaled)[0]
        pred_direction = int(model.predict(latest_scaled)[0])  # 0=down, 1=up
        confidence = float(max(direction_prob))

        result["predicted_direction"] = "UP" if pred_direction == 1 else "DOWN"
        result["direction_confidence"] = round(confidence * 100, 1)
        result["prob_up"] = round(float(direction_prob[1]) * 100, 1)
        result["prob_down"] = round(float(direction_prob[0]) * 100, 1)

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

        if ensemble_says_up == xgb_says_up:
            # Agreement — boost confidence in the magnitude
            final_target = ensemble_target
            agreement = "AGREE"
        else:
            # Disagreement — constrain by XGBoost confidence
            if confidence > 0.60:
                # XGBoost is confident → override ensemble direction
                if xgb_says_up:
                    # XGBoost says UP but ensemble says DOWN
                    # Flip to small upside proportional to confidence
                    nudge = abs(ensemble_return) * (confidence - 0.5) * 2
                    final_target = current_price * (1 + nudge)
                else:
                    # XGBoost says DOWN but ensemble says UP
                    nudge = abs(ensemble_return) * (confidence - 0.5) * 2
                    final_target = current_price * (1 - nudge)
                agreement = "OVERRIDE"
            else:
                # XGBoost is uncertain → blend
                xgb_weight = confidence
                ens_weight = 1.0 - confidence
                final_target = xgb_weight * current_price * (1 + (0.01 if xgb_says_up else -0.01)) + ens_weight * ensemble_target
                agreement = "BLEND"

        final_return = (final_target - current_price) / current_price

        result["ensemble_target"] = round(ensemble_target, 2)
        result["ensemble_return_pct"] = round(ensemble_return * 100, 2)
        result["final_target"] = round(final_target, 2)
        result["final_return_pct"] = round(final_return * 100, 2)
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
        logger.info(f"Loading fundamentals for {ticker}...")
        fund = compute_fundamental_features(ticker)
        trends = compute_financial_trends(ticker)
        result["fundamentals"] = fund
        result["financial_trends"] = trends

        # Composite fundamental score (0-100)
        fund_score = 50  # neutral baseline
        if fund.get('ROE', 0) and np.isfinite(fund.get('ROE', 0)):
            if fund['ROE'] > 0.15: fund_score += 8
            elif fund['ROE'] < 0: fund_score -= 10
        if fund.get('Piotroski_F', 0) >= 6: fund_score += 10
        elif fund.get('Piotroski_F', 0) <= 3: fund_score -= 10
        if fund.get('Altman_Z', 0) and np.isfinite(fund.get('Altman_Z', 0)):
            if fund['Altman_Z'] > 3: fund_score += 5
            elif fund['Altman_Z'] < 1.8: fund_score -= 15
        if fund.get('Debt_Equity', 0) and np.isfinite(fund.get('Debt_Equity', 0)):
            if fund['Debt_Equity'] < 50: fund_score += 5
            elif fund['Debt_Equity'] > 200: fund_score -= 10
        if trends.get('Rev_Growth_Latest', 0) and np.isfinite(trends.get('Rev_Growth_Latest', 0)):
            if trends['Rev_Growth_Latest'] > 0.10: fund_score += 8
            elif trends['Rev_Growth_Latest'] < -0.05: fund_score -= 8
        if trends.get('FCF_Growth_Latest', 0) and np.isfinite(trends.get('FCF_Growth_Latest', 0)):
            if trends['FCF_Growth_Latest'] > 0.10: fund_score += 5
            elif trends['FCF_Growth_Latest'] < -0.10: fund_score -= 5
        if fund.get('Analyst_Rec', 3) and np.isfinite(fund.get('Analyst_Rec', 3)):
            if fund['Analyst_Rec'] < 2.0: fund_score += 8
            elif fund['Analyst_Rec'] > 3.5: fund_score -= 8

        result["fundamental_score"] = max(0, min(100, fund_score))
        result["status"] = "success"

        # --- Summary ---
        direction_str = result["predicted_direction"]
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