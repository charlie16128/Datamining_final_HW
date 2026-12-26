"""Independently reconcile published classifications, simulations and Word tables."""
from argparse import ArgumentParser
import json
from pathlib import Path

from docx import Document
import numpy as np
import pandas as pd

from .common import KEYS, LABEL_NAMES, LABELS, METHODS, file_hash


def verify(run, report=None, against=None):
    predictions = pd.read_csv(run / "test_predictions.csv", parse_dates=["signal_date"])
    summary = json.loads((run / "summary.json").read_text())
    metrics = pd.read_csv(run / "classification_comparison.csv").set_index("method")
    backtests = pd.read_csv(run / "backtest_comparison.csv").set_index("method")
    sessions = pd.DatetimeIndex(pd.read_csv(run / "market_sessions.csv", parse_dates=["date"]).date)
    assert not predictions.duplicated(KEYS).any()
    assert len(predictions) == summary["phases"]["test"]["evaluated"]
    assert set(predictions.label) == set(LABELS)
    assert predictions.signal_date.min().date().isoformat() == summary["phases"]["test"]["start"]
    assert predictions.signal_date.max().date().isoformat() == summary["phases"]["test"]["end"]
    names = [LABEL_NAMES[i] for i in LABELS]
    matrices = []
    for method in METHODS:
        details = pd.read_csv(run / f"{method}_prediction_detail.csv", parse_dates=["signal_date"])
        pd.testing.assert_frame_equal(details[KEYS + ["label"]], predictions[KEYS + ["label"]])
        np.testing.assert_array_equal(details.prediction, predictions[method])
        count = pd.crosstab(predictions.label, predictions[method]).reindex(
            index=LABELS, columns=LABELS, fill_value=0,
        ).to_numpy()
        saved = pd.read_csv(run / f"{method}_confusion.csv")
        np.testing.assert_array_equal(saved.iloc[:3, 1:4].to_numpy(), count)
        np.testing.assert_array_equal(saved.iloc[:3, 4], count.sum(axis=1))
        np.testing.assert_array_equal(saved.iloc[3, 1:4].to_numpy(dtype=int), count.sum(axis=0))
        assert int(saved.iloc[3, 4]) == len(predictions) == count.sum()
        assert count.sum(axis=1).tolist() == [summary["phases"]["test"]["classes"][str(i)] for i in LABELS]
        matrices.append(saved.astype(str).values.tolist())

        detail = pd.read_csv(run / f"{method}_class_metrics.csv")
        assert detail.label.tolist() == names
        tp = count.diagonal()
        precision = np.divide(tp, count.sum(axis=0), out=np.zeros(3), where=count.sum(axis=0) != 0)
        recall = tp / count.sum(axis=1)
        f1 = 2 * tp / (count.sum(axis=0) + count.sum(axis=1))
        np.testing.assert_allclose(detail.precision, precision)
        np.testing.assert_allclose(detail.recall, recall)
        np.testing.assert_allclose(detail.f1, f1)
        assert np.isclose(metrics.loc[method, "macro_f1"], f1.mean())
        assert np.isclose(metrics.loc[method, "accuracy"], tp.sum() / len(predictions))

        nav = pd.read_csv(run / f"{method}_nav.csv", parse_dates=["date"])
        assert nav.date.is_unique and len(nav) == len(sessions[sessions >= nav.date.iloc[0]])
        initial = backtests.loc[method, "initial_nav"]
        np.testing.assert_allclose(nav.nav, nav.cash + nav.holdings_value)
        assert np.isclose(backtests.loc[method, "net_return"], nav.nav.iloc[-1] / initial - 1)
        assert np.isclose(backtests.loc[method, "max_drawdown"], (1 - nav.nav / nav.nav.cummax().clip(lower=initial)).max())
        events = pd.read_csv(run / f"{method}_trade_events.csv")
        assert int(events.event.eq("sell_filled").sum()) == backtests.loc[method, "completed_trades"]

        private_trade = run / "private" / f"{method}_trades.csv"
        if private_trade.exists():
            trades = pd.read_csv(private_trade, parse_dates=["signal_date", "buy_date", "planned_exit", "sell_date"])
            assert len(trades) == backtests.loc[method, "completed_trades"]
            if len(trades):
                assert np.all(sessions.get_indexer(trades.buy_date) - sessions.get_indexer(trades.signal_date) == 1)
                assert np.all(sessions.get_indexer(trades.planned_exit) - sessions.get_indexer(trades.signal_date) == 3)
                assert (trades.sell_date >= trades.planned_exit).all()
                net = (
                    trades.shares * (trades.sell_price - trades.buy_price)
                    - trades.buy_fee - trades.sell_fee - trades.tax + trades.dividend
                )
                np.testing.assert_allclose(net, trades.net_profit)

    if report:
        doc = Document(report)
        doc_matrices = [
            [[cell.text for cell in row.cells] for row in table.rows[1:]]
            for table in doc.tables if table.cell(0, 0).text == "真實＼預測"
        ]
        assert len(doc_matrices) == 3 and doc_matrices == matrices, "Word confusion matrices differ from the CSV outputs"
        assert len(doc.inline_shapes) == 1, "Missing Word NAV chart"

    if against:
        compare_names = sorted(p.name for p in run.iterdir() if p.suffix in {".csv", ".toml"})
        compare_names += ["fixed_settings.json", "association_bin_edges.json", "nav_comparison.png"]
        for name in compare_names:
            assert file_hash(run / name) == file_hash(against / name), f"Re-run differs: {name}"
        print(f"Re-run reproduced {len(compare_names)} comparison artifacts byte for byte")
    print(f"Verified {len(predictions):,} unique paired predictions, 3 confusion matrices and 3 backtests")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    verify(args.run, args.report, args.against)


if __name__ == "__main__":
    main()
