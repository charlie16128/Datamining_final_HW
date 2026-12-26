"""Build point-in-time features and separate, auditable three-day outcomes."""
import numpy as np
import pandas as pd

from .common import FEATURES, KEYS, file_hash
from .download import PRICES


def three_day_labels(close, future):
    # Source floats have binary rounding noise. Use a common 0.0001 TWD scale.
    reference = np.rint(np.asarray(close) * 10000).astype("int64")
    outcome = np.rint(np.asarray(future) * 10000).astype("int64")
    return np.select([100 * outcome > 105 * reference, 100 * outcome < 95 * reference], [1, -1], default=0)


def candle_features(bars):
    o, h, low, close, volume = (bars[name] for name in PRICES[:5])
    f = pd.DataFrame(index=bars.index)
    f["F1"] = (h - np.maximum(o, close)) / close * 100
    f["F2"] = (np.minimum(o, close) - low) / close * 100
    f["F3"] = (close - o) / close * 100
    f[["F4", "F5", "F6"]] = f[["F1", "F2", "F3"]].shift(1)
    f["F7"] = (o - close.shift(1)) / close * 100
    f["F8"] = (close - close.shift(1)) / close * 100
    f["F9"] = (volume - volume.rolling(5).mean()) / volume
    f["F10"] = close.shift(2) / close.shift(7) - 1
    return f


def valid_prices(bars):
    o, h, low, close, volume = (bars[name] for name in PRICES[:5])
    return (
        np.isfinite(bars[PRICES[:5]]).all(axis=1)
        & (bars[PRICES[:5]] > 0).all(axis=1)
        & (h >= np.maximum(o, close))
        & (low <= np.minimum(o, close))
        & (h >= low)
        & np.isfinite(volume)
    )


def signal_and_target(ticker, bars, settings):
    dates = bars.index.to_series()
    phase = pd.Series("warmup", index=bars.index)
    phase.loc[dates >= pd.Timestamp(settings["train_start"])] = "train"
    phase.loc[dates >= pd.Timestamp(settings["validation_start"])] = "validation"
    phase.loc[dates >= pd.Timestamp(settings["test_start"])] = "test"
    dates_available = dates.shift(7).notna()
    action = (bars[["dividend", "split"]].fillna(0) != 0).any(axis=1)
    good = valid_prices(bars)
    f = candle_features(bars)
    valid_history = (good.rolling(8).sum() == 8) & np.isfinite(f).all(axis=1)
    history_action = action.rolling(8).sum().fillna(0) > 0
    valid_future = good.rolling(3).sum().shift(-3) == 3
    future_action = action.rolling(3).sum().shift(-3).fillna(0) > 0
    same_phase = phase.shift(-3) == phase
    eligible = dates_available & valid_history & ~history_action & phase.ne("warmup")
    reason = np.select(
        [
            ~dates_available | ~same_phase,
            ~valid_history | ~valid_future,
            history_action | future_action,
        ],
        ["window_or_phase_boundary", "missing_or_invalid_quote", "corporate_action_in_window"],
        default="kept",
    )
    audit = pd.DataFrame({
        "ticker": ticker, "signal_date": bars.index, "phase": phase,
        "signal_eligible": eligible, "reason": reason,
        "t_plus_3_date": dates.shift(-3),
    }, index=bars.index)
    audit = audit[audit.phase.ne("warmup")]
    signals = audit.loc[audit.signal_eligible, KEYS + ["phase"]].join(f).reset_index(drop=True)
    kept = audit[audit.reason.eq("kept")].copy()
    close = bars.close.loc[kept.index]
    future = bars.close.shift(-3).loc[kept.index]
    kept["return_3d"] = future / close - 1
    kept["label"] = three_day_labels(close, future)
    kept["close_t_plus_3"] = future
    return signals, kept[KEYS + ["t_plus_3_date", "close_t_plus_3", "return_3d", "label"]].reset_index(drop=True), audit.reset_index(drop=True)


def build_snapshot(raw, settings):
    manifest = pd.read_csv(raw / "manifest.csv")
    expected = {"sessions.csv", *(f"{t}.csv" for t in settings["stocks"])}
    if manifest.file.duplicated().any() or set(manifest.file) != expected:
        raise ValueError("Snapshot manifest does not cover the expected inputs")
    if (manifest.requested_start != str(settings["start"])).any() or (
        manifest.requested_end != str(settings["snapshot_end"])
    ).any():
        raise ValueError("Manifest date range differs from the experiment configuration")
    for item in manifest.itertuples():
        if file_hash(raw / item.file) != item.sha256:
            raise ValueError(f"Snapshot hash mismatch: {item.file}")
    sessions = pd.DatetimeIndex(pd.read_csv(raw / "sessions.csv", parse_dates=["date"]).date, name="date")
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("TWSE session list must be unique and sorted")

    signals, targets, audits = [], [], []
    quotes = {}
    provenance = []
    for ticker in settings["stocks"]:
        original = pd.read_csv(raw / f"{ticker}.csv", parse_dates=["date"]).set_index("date")
        if not original.index.is_unique:
            raise ValueError(f"Duplicate quotes: {ticker}")
        bars = original.reindex(sessions)
        quotes[ticker] = bars
        signal, target, audit = signal_and_target(ticker, bars, settings)
        signals.append(signal)
        targets.append(target)
        audits.append(audit)
        provenance.append({
            "ticker": ticker, "source_rows": len(original),
            "dates_outside_calendar": len(original.index.difference(sessions)),
            "first_date": original.index.min().date().isoformat(),
            "last_date": original.index.max().date().isoformat(),
        })

    signals = pd.concat(signals, ignore_index=True).sort_values(KEYS, ignore_index=True)
    targets = pd.concat(targets, ignore_index=True).sort_values(KEYS, ignore_index=True)
    audit = pd.concat(audits, ignore_index=True).sort_values(KEYS, ignore_index=True)
    matched = signals.merge(targets, on=KEYS, validate="one_to_one")
    if len(matched) != len(targets) or len(audit[audit.reason.eq("kept")]) != len(targets):
        raise ValueError("Signal, target, and audit counts do not reconcile")
    for phase in ("train", "validation", "test"):
        if not set(matched.loc[matched.phase.eq(phase), "label"]) == {-1, 0, 1}:
            raise ValueError(f"Independent {phase} has insufficient coverage for the three labels")

    return sessions, quotes, signals, targets, audit, matched, manifest, pd.DataFrame(provenance)


def hand_calculation(bars, signal_date, calculated):
    idx = bars.index.get_loc(signal_date)
    o, high, low, close, volume = bars.iloc[idx][PRICES[:5]]
    prev_o, prev_h, prev_low, prev_close = bars.iloc[idx - 1][PRICES[:4]]
    check = [
        100 * (high - max(o, close)) / close,
        100 * (min(o, close) - low) / close,
        100 * (close - o) / close,
        100 * (prev_h - max(prev_o, prev_close)) / prev_close,
        100 * (min(prev_o, prev_close) - prev_low) / prev_close,
        100 * (prev_close - prev_o) / prev_close,
        100 * (o - prev_close) / close,
        100 * (close - prev_close) / close,
        (volume - sum(bars.volume.iloc[idx - i] for i in range(5)) / 5) / volume,
        (bars.close.iloc[idx - 2] - bars.close.iloc[idx - 7]) / bars.close.iloc[idx - 7],
    ]
    np.testing.assert_allclose(check, calculated[FEATURES].to_numpy(float), atol=1e-12)
    return pd.DataFrame({"feature": FEATURES, "arithmetic_check": check, "pipeline": calculated[FEATURES].to_numpy(float)})
