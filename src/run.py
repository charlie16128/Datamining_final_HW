"""Run the fixed chronological experiment on a verified market snapshot."""
from argparse import ArgumentParser
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager, pyplot as plt
import numpy as np
import pandas as pd

from .common import KEYS, LABELS, METHODS, ROOT, config, file_hash, save_csv, save_json
from .evaluate import anomaly_errors, backtest, classification
from .models import select_anomaly, select_association, select_similarity
from .prepare import build_snapshot, hand_calculation


def key_predictions(frame, model):
    return frame[KEYS].reset_index(drop=True).join(model.predict(frame))


def select_cases(comparison, anomaly):
    def first(frame, description):
        if frame.empty:
            return None
        row = frame.sort_values(["signal_date", "ticker"]).iloc[0]
        return {
            "reason": description, "ticker": row.ticker, "signal_date": row.signal_date.date().isoformat(),
            "label": int(row.label),
            "methods": {name: int(row[name]) for name in METHODS},
            "return_3d": float(row.return_3d),
        }

    cases = []
    disagreement = comparison[METHODS].nunique(axis=1).gt(1)
    for label, description in [
        (-1, "大跌樣本中三法預測分歧的第一筆"),
        (1, "大漲樣本中三法預測分歧的第一筆"),
    ]:
        case = first(comparison.loc[disagreement & comparison.label.eq(label)], description)
        if case:
            cases.append(case)
    flags = comparison[KEYS].merge(anomaly[KEYS + ["flagged"]], on=KEYS, validate="one_to_one").flagged
    for mask, description in [
        (comparison.label.ne(0) & ~flags, "D 第一階段漏掉實際大幅漲跌的第一筆"),
        (comparison.label.ne(0) & flags & comparison.anomaly.ne(comparison.label), "D 第二階段判反方向的第一筆"),
    ]:
        case = first(comparison.loc[mask], description)
        if case:
            cases.append(case)
    return cases


def nav_chart(path, navs, initial):
    font = "PMingLiU"
    try:
        font_manager.findfont(font_manager.FontProperties(family=[font]), fallback_to_default=False)
    except ValueError:
        font = "DejaVu Serif"

    labels = ["Similarity", "A  FP-Growth", "D  LOF + Logistic"]
    line_styles = ["--", ":", "-"]
    with plt.rc_context({"font.family": font}):
        fig, ax = plt.subplots(figsize=(8.1, 3.35), layout="constrained")
        ax.axhline(0, color="#B0B0B0", linewidth=0.75, zorder=1)
        for nav, style, label in zip(navs.values(), line_styles, labels, strict=True):
            ax.plot(nav.date, (nav.nav / initial - 1) * 100, label=label,
                    color="black", linestyle=style, linewidth=1.6)
        dates = next(iter(navs.values())).date
        ax.set_xlim(dates.iloc[0], dates.iloc[-1])
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.set_ylabel("Net return (%)")
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.65)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="best", frameon=False, fontsize=9)
        fig.savefig(path, dpi=170)
        plt.close(fig)


def run(settings, settings_path, raw, processed, output):
    output.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    private = output / "private"
    private.mkdir(exist_ok=True)
    started = datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
    sessions, quotes, signals, targets, audit, samples, manifest, sources = build_snapshot(raw, settings)
    for name, frame in [("signals", signals), ("targets", targets), ("audit", audit)]:
        save_csv(processed / f"{name}.csv", frame)
    save_csv(output / "source_manifest.csv", manifest)
    save_csv(output / "source_coverage.csv", sources)
    save_csv(output / "market_sessions.csv", pd.DataFrame({"date": sessions.date}))
    shutil.copyfile(settings_path, output / "experiment.toml")

    phases = {}
    for phase in ("train", "validation", "test"):
        sub = samples[samples.phase.eq(phase)]
        stats = {
            "start": sub.signal_date.min().date().isoformat(), "end": sub.signal_date.max().date().isoformat(),
            "classes": {str(i): int(sub.label.eq(i).sum()) for i in LABELS},
            "eligible": int(signals.phase.eq(phase).sum()), "evaluated": len(sub),
            "exclusions": audit.loc[audit.phase.eq(phase), "reason"].value_counts().to_dict(),
        }
        phases[phase] = stats
    audit_by_stock = audit.groupby(["ticker", "phase", "reason"]).size().rename("rows").reset_index()
    counts_by_stock = samples.groupby(["ticker", "phase", "label"]).size().rename("rows").reset_index()
    save_csv(output / "exclusions.csv", audit_by_stock)
    save_csv(output / "class_counts.csv", counts_by_stock)
    save_csv(output / "samples_by_stock.csv", audit.groupby(["ticker", "reason"]).size().unstack(fill_value=0).reset_index())
    hand_row = samples.loc[samples.ticker.eq("2330.TW") & samples.phase.eq("train")].iloc[0]
    check = hand_calculation(quotes[hand_row.ticker], hand_row.signal_date, hand_row)
    save_csv(output / "feature_check.csv", check)

    train = samples[samples.phase.eq("train")]
    validation = samples[samples.phase.eq("validation")]
    models, fixed = {}, {}
    for method, fit in zip(METHODS, [select_similarity, select_association, select_anomaly]):
        models[method], grid, fixed[method] = fit(train, validation, settings)
        save_csv(output / f"{method}_validation.csv", grid)
        print(f"Selected {method}: {fixed[method]}", flush=True)
    save_json(output / "fixed_settings.json", {
        "config_sha256": file_hash(settings_path),
        "source_manifest_sha256": file_hash(raw / "manifest.csv"),
        "selected_on_validation": fixed,
    })

    evaluated = samples[samples.phase.eq("test")].reset_index(drop=True)
    test_signals = signals[signals.phase.eq("test")].reset_index(drop=True)
    comparison = evaluated[KEYS + ["label", "return_3d"]].copy()
    metrics, navs, diagnostics = [], {}, {}
    backtests = {}
    for method in METHODS:
        raw_predictions = key_predictions(test_signals, models[method])
        diag = evaluated[KEYS + ["label"]].merge(raw_predictions, on=KEYS, how="left", validate="one_to_one")
        if not diag[KEYS].equals(evaluated[KEYS]) or diag.prediction.isna().any():
            raise ValueError(f"Inconsistent evaluation keys for {method}")
        diagnostics[method] = diag
        comparison[method] = diag.prediction
        metric, matrix, by_class = classification(diag.label, diag.prediction)
        metrics.append({"method": method, **metric})
        save_csv(output / f"{method}_confusion.csv", matrix)
        save_csv(output / f"{method}_class_metrics.csv", by_class)
        save_csv(output / f"{method}_prediction_detail.csv", diag)
        backtests[method], trades, navs[method], activity = backtest(raw_predictions, sessions, quotes, settings)
        save_csv(private / f"{method}_trades.csv", trades)
        save_csv(output / f"{method}_trade_events.csv", activity)
        save_csv(output / f"{method}_nav.csv", navs[method])

    save_csv(private / "test_predictions_with_returns.csv", comparison)
    save_csv(output / "test_predictions.csv", comparison.drop(columns="return_3d"))
    save_csv(output / "classification_comparison.csv", pd.DataFrame(metrics))
    save_csv(output / "backtest_comparison.csv", pd.DataFrame.from_dict(backtests, orient="index").rename_axis("method").reset_index())
    nav_chart(output / "nav_comparison.png", navs, settings["initial_cash"])

    rules = models["association"].evaluate_rules(evaluated, diagnostics["association"])
    save_csv(output / "association_rule_examples.csv", rules)
    save_csv(output / "association_rules.csv", pd.DataFrame(
        [rule.metadata() for rule in models["association"].rules],
        columns=["rule_id", "conditions", "label", "support", "confidence", "lift"],
    ))
    save_json(output / "association_bin_edges.json", models["association"].cuts)
    errors = anomaly_errors(diagnostics["anomaly"])
    coverage = {
        method: {
            "no_match": int(diagnostics[method].no_match.sum()),
            "no_match_rate": float(diagnostics[method].no_match.mean()),
            "no_match_actual_extreme": int((diagnostics[method].no_match & evaluated.label.ne(0)).sum()),
        }
        for method in ("baseline", "association")
    }
    coverage["association"]["actual_extreme_with_flat_rule"] = int((
        ~diagnostics["association"].no_match & diagnostics["association"].prediction.eq(0) & evaluated.label.ne(0)
    ).sum())
    evidence = select_cases(comparison, diagnostics["anomaly"])
    for case in evidence:
        for method in METHODS:
            diag = diagnostics[method]
            found = diag.loc[diag.ticker.eq(case["ticker"]) & diag.signal_date.eq(case["signal_date"])].iloc[0]
            cols = diag.columns.difference(KEYS + ["label", "prediction"])
            case[method] = {
                col: (None if pd.isna(found[col]) else found[col].item() if isinstance(found[col], np.generic) else found[col])
                for col in cols
            }
    save_json(output / "summary.json", {
        "run_id": output.name, "started_at": started, "session_end": sessions[-1].date().isoformat(),
        "package_versions": {p: version(p) for p in (
            "numpy", "pandas", "scipy", "scikit-learn", "mlxtend", "matplotlib", "yfinance", "python-docx",
        )},
        "phases": phases, "fixed": fixed, "metrics": metrics, "backtests": backtests,
        "anomaly_errors": errors, "coverage": coverage, "examples": evidence,
        "hand_sample": {"ticker": hand_row.ticker, "date": hand_row.signal_date.date().isoformat()},
    })
    for item in metrics:
        print(item, flush=True)
    print(f"Verified shared test keys: {len(comparison)}; artifacts in {output}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.toml")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(config(args.config), args.config, args.raw, args.processed, args.output)


if __name__ == "__main__":
    main()
