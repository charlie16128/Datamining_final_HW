import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.common import FEATURES
from src.evaluate import anomaly_errors, backtest, classification
from src.models import Association, Rule, bin_values, select_similarity
from src.prepare import candle_features, signal_and_target, three_day_labels


def sample_bars():
    days = pd.bdate_range("2026-01-01", periods=18, name="date")
    return pd.DataFrame({
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "volume": 1000.0, "dividend": 0.0, "split": 0.0,
    }, index=days)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.bars = sample_bars()
        self.settings = {
            "train_start": date(2026, 1, 1), "validation_start": date(2026, 1, 20),
            "test_start": date(2026, 1, 26),
        }

    def test_label_boundaries(self):
        np.testing.assert_array_equal(three_day_labels([100] * 4, [106, 105, 95, 94]), [1, 0, 0, -1])
        np.testing.assert_array_equal(three_day_labels([12.3] * 3, [12.915, 11.685, 12.92]), [0, 0, 1])

    def test_hand_calculation(self):
        self.bars = self.bars.astype(float)
        t = self.bars.index[7]
        self.bars.loc[t, ["open", "high", "low", "close", "volume"]] = [98, 103, 97, 100, 1200]
        self.bars.iloc[6, :4] = [98.01, 99.099, 97.515, 99]
        self.bars.iloc[5, 3] = 102
        self.bars.iloc[3:7, 4] = 825
        features = candle_features(self.bars)
        np.testing.assert_allclose(features.loc[t, FEATURES], [3, 1, 2, .1, .5, 1, -1, 1, .25, .02])

    def test_future_gap_does_not_remove_signal_or_shift_target(self):
        t = self.bars.index[7]
        self.bars.loc[self.bars.index[8], "volume"] = 0
        signals, targets, audit = signal_and_target("stock", self.bars, self.settings)
        self.assertIn(t, set(signals.signal_date))
        self.assertNotIn(t, set(targets.signal_date))
        row = audit.loc[audit.signal_date.eq(t)].iloc[0]
        self.assertEqual(row.t_plus_3_date, self.bars.index[10])
        self.assertEqual(row.reason, "missing_or_invalid_quote")

    def test_boundary_does_not_remove_signal(self):
        t = self.bars.index[12]
        signals, targets, audit = signal_and_target("stock", self.bars, self.settings)
        self.assertIn(t, set(signals.signal_date))
        self.assertNotIn(t, set(targets.signal_date))
        self.assertEqual(audit.loc[audit.signal_date.eq(t), "reason"].item(), "window_or_phase_boundary")

    def test_corporate_action_used_only_after_known(self):
        t = self.bars.index[7]
        ex_date = self.bars.index[9]
        self.bars.loc[ex_date, "dividend"] = 2
        signals, targets, audit = signal_and_target("stock", self.bars, self.settings)
        self.assertIn(t, set(signals.signal_date))
        self.assertNotIn(t, set(targets.signal_date))
        self.assertNotIn(ex_date, set(signals.signal_date))
        self.assertEqual(audit.loc[audit.signal_date.eq(t), "reason"].item(), "corporate_action_in_window")


class ModelTests(unittest.TestCase):
    def test_similarity_excludes_self_while_counting_flat_neighbors(self):
        frame = pd.DataFrame(np.zeros((4, 10)), columns=FEATURES)
        frame["ticker"] = "stock"
        frame["signal_date"] = pd.bdate_range("2025-01-01", periods=4)
        frame["label"] = [1, 0, 0, 0]
        frame["return_3d"] = [0.10, 0.03, 0.03, 0.03]
        model, _, _ = select_similarity(frame, frame, {"similarity_radii": [0.5]})
        self.assertEqual(model.predict(frame).prediction.tolist(), [1] * 4)
        model, _, _ = select_similarity(frame.iloc[:3], frame, {"similarity_radii": [0.5]})
        self.assertEqual(model.predict(frame).prediction.tolist(), [0] * 4)

    def test_association_endpoint_precedence_and_fallback(self):
        values = pd.DataFrame(np.zeros((3, 10)), columns=FEATURES)
        values["F1"] = [0.0, 0.5, 1.0]
        values["F2"] = [1.0, 1.0, -1.0]
        cuts = {name: [0.0] for name in FEATURES}
        model = Association(cuts, [
            Rule("R1", ((0, 0), (1, 1)), 1, .05, .5, 4),
            Rule("R2", ((1, 1),), -1, .2, .5, 3),
        ])
        self.assertEqual(bin_values(values, cuts)[:, 0].tolist(), [0, 1, 1])
        self.assertEqual(model.predict(values).prediction.tolist(), [1, -1, 0])

    def test_confusion_rows_actual(self):
        metrics, cm, detail = classification([1, 1, 0, -1], [0, 0, 0, -1])
        self.assertEqual(cm.iloc[0].loc["盤整"], 2)
        self.assertEqual(cm.iloc[3].loc["實際總數"], 4)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(detail.iloc[0].precision, 0)
        self.assertAlmostEqual(metrics["macro_f1"], (0 + .5 + 1) / 3)

    def test_anomaly_two_stage_errors(self):
        data = pd.DataFrame({
            "label": [1, -1, 0, 1, -1], "flagged": [False, False, True, True, True],
            "prediction": [0, 0, 1, -1, -1],
        })
        self.assertEqual(anomaly_errors(data), {
            "missed_up": 1, "missed_down": 1, "false_alarm_flat": 1,
            "directional_passed": 2, "wrong_direction": 1, "wrong_direction_rate": .5,
        })


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.bars = sample_bars()
        self.settings = {
            "test_start": date(2026, 1, 1), "initial_cash": 1000,
            "commission": .001425, "sell_tax": .003,
        }
        self.signals = pd.DataFrame({
            "ticker": ["stock", "stock"], "signal_date": self.bars.index[:2],
            "prediction": [1, 1],
        })

    def simulate(self, signals=None):
        return backtest(self.signals if signals is None else signals,
                        self.bars.index, {"stock": self.bars}, self.settings)

    def test_day_zero_signal_buys_next_open_exits_third_close(self):
        self.bars.iloc[1, 0] = 90
        self.bars.iloc[3, 3] = 112
        result, trades, nav, activity = self.simulate()
        self.assertEqual(result["completed_trades"], 1)
        trade = trades.iloc[0]
        self.assertEqual(trade.buy_date, self.bars.index[1])
        self.assertEqual(trade.sell_date, self.bars.index[3])
        self.assertEqual(trade.shares, 11)
        self.assertAlmostEqual(trade.net_profit, 11 * (112 * (1 - .001425 - .003) - 90 * (1 + .001425)))
        self.assertIn("signal_ignored_open_position", set(activity.event))
        self.assertEqual(len(nav), len(self.bars))

    def test_dividend_credited_once_to_overnight_holding(self):
        self.bars.iloc[1, 5] = 5
        self.bars.iloc[2, 5] = 2
        _, trades, _, _ = self.simulate()
        self.assertEqual(trades.iloc[0].dividend, 2 * 9)

    def test_missing_exit_delayed_and_no_trade_is_valid(self):
        self.bars.iloc[3, 3] = np.nan
        result, trades, _, _ = self.simulate()
        self.assertEqual(result["delayed_exits"], 1)
        self.assertEqual(trades.iloc[0].sell_date, self.bars.index[4])
        no_signals = self.signals.assign(prediction=0)
        result, trades, _, _ = self.simulate(no_signals)
        self.assertTrue(trades.empty)
        self.assertEqual(result["net_return"], 0)

    def test_buy_with_invalid_next_open_is_cancelled(self):
        self.bars.iloc[1, 0] = np.nan
        result, trades, _, _ = self.simulate(self.signals.iloc[:1])
        self.assertEqual(result["cancelled_buys"], 1)
        self.assertTrue(trades.empty)


if __name__ == "__main__":
    unittest.main()
