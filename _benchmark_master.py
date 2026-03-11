"""
Walk-Forward Benchmark: XGBoost direction model accuracy.

For each (ticker, cutoff_days_ago):
  1. Fetch 5y of price data
  2. Slice data up to cutoff point (simulating "today" = cutoff date)
  3. Build features & train direction model on that slice
  4. Predict direction from the last row of the slice
  5. Compare vs actual 30-day outcome
"""
import warnings, sys, time, numpy as np, pandas as pd, yfinance as yf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "stockdata"))
from prediction.MasterPredictor import (
    build_feature_frame, build_latest_feature_row,
    train_direction_model,
    compute_market_health, apply_market_health_veto,
    compute_market_z_score, apply_gaussian_damper,
    compute_ev_gate,
)

warnings.filterwarnings("ignore")

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
CUTOFF_DAYS = [60, 90, 120, 180, 270, 365]
FORECAST_DAYS = 30

results = []

# Pre-fetch SPY data once for market health checks at each cutoff
print("Fetching SPY data for market health veto...")
try:
    spy_full = yf.Ticker("SPY").history(period="6y")
    spy_full.index = spy_full.index.tz_localize(None) if spy_full.index.tz else spy_full.index
except Exception:
    spy_full = None
    print("  WARNING: Could not fetch SPY data, veto disabled")

for sym in TICKERS:
    print(f"\n{'='*60}\nFetching {sym}...")
    try:
        full_data = yf.Ticker(sym).history(period="6y")
    except Exception as e:
        print(f"  SKIP: {e}")
        continue
    if full_data.empty:
        print(f"  SKIP: no data")
        continue
    full_data.index = full_data.index.tz_localize(None) if full_data.index.tz else full_data.index

    for cutoff in CUTOFF_DAYS:
        # Slice: use data up to (len - cutoff) as "training window"
        cutoff_idx = len(full_data) - cutoff
        if cutoff_idx < 500:
            print(f"  cutoff={cutoff}: not enough history ({cutoff_idx} bars)")
            continue

        train_data = full_data.iloc[:cutoff_idx].copy()
        close_train = train_data["Close"].dropna()
        current_price = float(close_train.iloc[-1])

        # Actual outcome 30 biz days later
        fwd_idx = min(cutoff_idx + FORECAST_DAYS, len(full_data) - 1)
        actual_price = float(full_data["Close"].iloc[fwd_idx])
        actual_direction = "UP" if actual_price >= current_price else "DOWN"
        actual_ret = (actual_price - current_price) / current_price * 100

        # Build features on the sliced data
        t0 = time.time()
        try:
            features = build_feature_frame(train_data)
            if features.empty or len(features) < 200:
                print(f"  cutoff={cutoff}: not enough features ({len(features)})")
                continue

            # Build target: did price go up over next FORECAST_DAYS?
            future_ret = close_train.shift(-FORECAST_DAYS) / close_train - 1
            target = (future_ret > 0).where(future_ret.notna())
            features["target"] = target
            features = features.dropna(subset=["target"])
            min_valid = max(1, int((len(features.columns) - 1) * 0.5))
            valid_ct = features.drop(columns=["target"]).notna().sum(axis=1)
            features = features.loc[valid_ct >= min_valid]

            y = features["target"].astype(int)
            X = features.drop(columns=["target"])
            X = X.fillna(X.median(numeric_only=True))

            if len(X) < 200:
                print(f"  cutoff={cutoff}: too few labeled samples ({len(X)})")
                continue

            model_info, cv_acc, feat_imp, sel_cols = train_direction_model(X, y)
            if model_info is None:
                print(f"  cutoff={cutoff}: training failed")
                continue

            if len(model_info) == 4:
                model, scaler, threshold, calibrator = model_info
            else:
                model, scaler, threshold = model_info
                calibrator = None

            # Build latest feature row from the training slice
            feature_cols = pd.Index(sel_cols) if sel_cols else X.columns
            fill_vals = X.reindex(columns=feature_cols).median(numeric_only=True)
            latest = build_latest_feature_row(train_data, feature_cols, fill_vals)
            if latest.empty:
                print(f"  cutoff={cutoff}: latest feature row empty")
                continue

            latest_scaled = pd.DataFrame(
                scaler.transform(latest), columns=latest.columns, index=latest.index
            )
            prob = model.predict_proba(latest_scaled)[0]
            raw_prob_up = float(prob[1])
            prob_up = float(calibrator.predict([raw_prob_up])[0]) if calibrator else raw_prob_up

            # ═══ COMPOSITE RISK ENGINE (same as live predictor) ═══

            # --- Pillar 1: Gaussian Confidence Damper ---
            if spy_full is not None and len(spy_full) > cutoff:
                spy_slice = spy_full.iloc[:len(spy_full) - cutoff].copy()
                z_info = compute_market_z_score(spy_slice)
                prob_up = apply_gaussian_damper(prob_up, z_info)

            # --- Asymmetric dampening ---
            dist_from_center = abs(prob_up - 0.5)
            if prob_up > 0.5:
                dampen = 0.08 + 0.35 * dist_from_center
            else:
                dampen = 0.05 + 0.25 * dist_from_center
            prob_up = prob_up * (1 - dampen) + 0.5 * dampen
            prob_up = float(np.clip(prob_up, 0.01, 0.99))

            pred_direction = "UP" if prob_up >= threshold else "DOWN"

            # --- Pillar 2: Forensic Gate skipped in benchmark ---
            # (can't get historical Piotroski from yfinance)

            # --- Pillar 3: EV Decision Matrix ---
            ev_info = compute_ev_gate(prob_up, stock_close=close_train,
                                      forward_days=FORECAST_DAYS)
            if pred_direction == "UP" and not ev_info["ev_positive"]:
                pred_direction = "DOWN"
                prob_up = 1.0 - prob_up

            confidence = prob_up if pred_direction == "UP" else (1 - prob_up)

            # --- Market Health Veto (legacy safety net) ---
            if spy_full is not None and len(spy_full) > cutoff:
                spy_slice = spy_full.iloc[:len(spy_full) - cutoff].copy()
                market_health = compute_market_health(spy_slice)
                vetoed_dir, vetoed_prob, was_vetoed = apply_market_health_veto(
                    pred_direction, prob_up, market_health
                )
                if was_vetoed:
                    pred_direction = vetoed_dir
                    prob_up = vetoed_prob
                    confidence = (1 - prob_up)  # now DOWN

        except Exception as e:
            print(f"  cutoff={cutoff}: ERROR {e}")
            continue
        elapsed = time.time() - t0

        dir_correct = 1 if pred_direction == actual_direction else 0
        row = {
            "Ticker": sym, "Cutoff": cutoff,
            "Actual_Dir": actual_direction, "Pred_Dir": pred_direction,
            "Dir_Correct": dir_correct,
            "Actual_Ret%": round(actual_ret, 2),
            "Prob_Up%": round(prob_up * 100, 1),
            "Threshold": round(threshold, 3),
            "CV_Acc%": round(cv_acc * 100, 1),
            "Confidence%": round(confidence * 100, 1),
            "Time_s": round(elapsed, 1),
        }
        results.append(row)
        # Compute debug info for stock overextension
        _sma200 = float(close_train.rolling(200).mean().iloc[-1]) if len(close_train) >= 200 else 0
        _stock_dist = (current_price - _sma200) / _sma200 * 100 if _sma200 > 0 else 0

        mark = "OK" if dir_correct else "X"
        print(f"  cutoff={cutoff}: {mark} pred={pred_direction} actual={actual_direction} "
              f"ret={actual_ret:+.1f}% prob_up={prob_up*100:.1f}% CV={cv_acc*100:.1f}% "
              f"stock_ext={_stock_dist:+.1f}% [{elapsed:.1f}s]")

df = pd.DataFrame(results)
if df.empty:
    print("\nNo results collected.")
    sys.exit(1)

print(f"\n\n{'='*80}")
print("WALK-FORWARD DIRECTION BENCHMARK")
print(f"{'='*80}")
print(df.to_string(index=False))

n = len(df)
dir_acc = df["Dir_Correct"].mean() * 100
avg_cv = df["CV_Acc%"].mean()

print(f"\n{'='*80}")
print("AGGREGATE SUMMARY")
print(f"{'='*80}")
print(f"  Cases:                {n}")
print(f"  Direction Accuracy:   {dir_acc:.1f}%")
print(f"  Avg CV Accuracy:      {avg_cv:.1f}%")
print(f"  Avg Time/prediction:  {df['Time_s'].mean():.1f}s")

print(f"\nBY TICKER:")
for t in sorted(df["Ticker"].unique()):
    sub = df[df["Ticker"] == t]
    print(f"  {t}: DirAcc={sub['Dir_Correct'].mean()*100:.1f}% CV={sub['CV_Acc%'].mean():.1f}% N={len(sub)}")

print(f"\nBY CUTOFF:")
for c in sorted(df["Cutoff"].unique()):
    sub = df[df["Cutoff"] == c]
    print(f"  {c}d ago: DirAcc={sub['Dir_Correct'].mean()*100:.1f}% N={len(sub)}")

