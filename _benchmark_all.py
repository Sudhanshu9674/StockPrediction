"""Benchmark: ARIMA+Momentum vs Prophet vs Ensemble across multiple stocks & cutoffs."""
import warnings, sys, numpy as np, pandas as pd, yfinance as yf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "stockdata"))
from statsmodels.tsa.arima.model import ARIMA
from prediction.prophet_utils import run_prophet_forecast

tickers = ['AAPL', 'MSFT', 'TSLA', 'GOOGL', 'AMZN', 'NVDA', 'META', 'JPM']
cutoffs = [90, 180, 365]

def compute_momentum(close):
    if len(close) < 50:
        return 0.0
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi_val = float(rsi.iloc[-1]) if np.isfinite(rsi.iloc[-1]) else 50.0
    rsi_sig = float(np.clip((rsi_val - 50) / 20, -1, 1))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_pct = float((ema12.iloc[-1] - ema26.iloc[-1]) / close.iloc[-1])
    ema_sig = float(np.clip(macd_pct * 20, -1, 1))
    ema50 = close.ewm(span=50, adjust=False).mean()
    trend_sig = 1.0 if float(close.iloc[-1]) > float(ema50.iloc[-1]) else -1.0
    return float(np.clip(0.35 * rsi_sig + 0.35 * ema_sig + 0.30 * trend_sig, -1, 1))

def apply_momentum(pred, close, days=30):
    mom = compute_momentum(close)
    daily_vol = float(close.pct_change().dropna().std())
    ann_vol = daily_vol * np.sqrt(252)
    mom_adj = mom * 0.4 * ann_vol * np.sqrt(days / 252)
    mom_adj = float(np.clip(mom_adj, -0.10, 0.10))
    ramp = np.power(np.linspace(0, 1, len(pred)), 1.5)
    return pred * (1 + mom_adj * ramp), ann_vol, mom

def calc_metrics(pred, act):
    n = min(len(pred), len(act))
    p, a = pred[:n], act[:n]
    mae = np.mean(np.abs(p - a))
    rmse = np.sqrt(np.mean((p - a)**2))
    mape = np.mean(np.abs((p - a) / a)) * 100
    pd_ = np.sign(np.diff(p))
    ad_ = np.sign(np.diff(a))
    da = np.mean(pd_ == ad_) * 100
    pchg = (p[-1] - a[0]) / a[0] * 100
    achg = (a[-1] - a[0]) / a[0] * 100
    return mape, mae, rmse, da, pchg, achg

results = []

for sym in tickers:
    print(f"\n{'='*60}\nProcessing {sym}...")
    data = yf.Ticker(sym).history(period='3y')
    if data.empty:
        continue
    close = data['Close'].dropna()
    close.index = close.index.tz_localize(None) if close.index.tz else close.index

    for cutoff in cutoffs:
        if len(close) < cutoff + 120:
            continue
        train = close.iloc[:-cutoff]
        actual = close.iloc[-cutoff:][:30].values
        if len(actual) < 20:
            continue

        pred_arima = pred_prophet = None

        # --- ARIMA + Momentum ---
        try:
            log_train = np.log(train)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fitted = ARIMA(log_train, order=(5,1,2), trend='t').fit()
                fc = fitted.get_forecast(steps=30)
            raw_arima = np.exp(fc.predicted_mean.values)
            pred_arima, ann_vol, mom = apply_momentum(raw_arima, train)
            m = calc_metrics(pred_arima, actual)
            results.append({'Ticker': sym, 'Cutoff': cutoff, 'Model': 'ARIMA+Mom',
                'MAPE': m[0], 'MAE': m[1], 'RMSE': m[2], 'DirAcc': m[3], 'PredChg': m[4], 'ActChg': m[5]})
            print(f"  ARIMA+Mom cutoff={cutoff}: MAPE={m[0]:.1f}% DirAcc={m[3]:.0f}% mom={mom:.2f}")
        except Exception as e:
            print(f"  ARIMA+Mom cutoff={cutoff}: FAILED {e}")

        # --- Prophet ---
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pr = run_prophet_forecast(train, periods=30, freq='B')
            pred_prophet = pr['forecast_future']['yhat'].values
            m = calc_metrics(pred_prophet, actual)
            results.append({'Ticker': sym, 'Cutoff': cutoff, 'Model': 'Prophet',
                'MAPE': m[0], 'MAE': m[1], 'RMSE': m[2], 'DirAcc': m[3], 'PredChg': m[4], 'ActChg': m[5]})
            print(f"  Prophet  cutoff={cutoff}: MAPE={m[0]:.1f}% DirAcc={m[3]:.0f}%")
        except Exception as e:
            print(f"  Prophet  cutoff={cutoff}: FAILED {e}")

        # --- Ensemble (vol-weighted blend) ---
        if pred_arima is not None and pred_prophet is not None:
            try:
                daily_vol = float(train.pct_change().dropna().std())
                av = daily_vol * np.sqrt(252)
                aw = float(np.clip(0.5 + (av - 0.30) * 0.67, 0.30, 0.70))
                n = min(len(pred_arima), len(pred_prophet))
                pred_ens = aw * pred_arima[:n] + (1 - aw) * pred_prophet[:n]
                m = calc_metrics(pred_ens, actual)
                results.append({'Ticker': sym, 'Cutoff': cutoff, 'Model': f'Ensemble(A:{aw:.0%})',
                    'MAPE': m[0], 'MAE': m[1], 'RMSE': m[2], 'DirAcc': m[3], 'PredChg': m[4], 'ActChg': m[5]})
                print(f"  Ensemble cutoff={cutoff}: MAPE={m[0]:.1f}% DirAcc={m[3]:.0f}% w_arima={aw:.0%}")
            except Exception as e:
                print(f"  Ensemble cutoff={cutoff}: FAILED {e}")

df = pd.DataFrame(results)
print("\n\n" + "="*80)
print("AGGREGATE RESULTS BY MODEL")
print("="*80)
agg = df.groupby('Model').agg(
    MAPE_mean=('MAPE', 'mean'), MAPE_med=('MAPE', 'median'),
    MAE_mean=('MAE', 'mean'), RMSE_mean=('RMSE', 'mean'),
    DirAcc_mean=('DirAcc', 'mean'),
    PredChg_mean=('PredChg', 'mean'), ActChg_mean=('ActChg', 'mean'),
    N=('MAPE', 'count')
).round(2)
print(agg.to_string())

print("\n\nBY MODEL + CUTOFF")
print("="*80)
agg2 = df.groupby(['Model', 'Cutoff']).agg(
    MAPE=('MAPE', 'mean'), DirAcc=('DirAcc', 'mean'),
    RMSE=('RMSE', 'mean'), N=('MAPE', 'count')
).round(2)
print(agg2.to_string())

print("\n\nPER-STOCK BEST MODEL (lowest MAPE)")
print("="*80)
for sym in tickers:
    sub = df[df['Ticker'] == sym]
    if sub.empty:
        continue
    best = sub.loc[sub.groupby('Cutoff')['MAPE'].idxmin()]
    for _, r in best.iterrows():
        print(f"  {sym} cutoff={int(r['Cutoff'])}: {r['Model']} MAPE={r['MAPE']:.1f}% DirAcc={r['DirAcc']:.0f}%")

