"""Classification metrics and chronological, cost-aware simulated trading."""
from dataclasses import dataclass
from math import floor

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .common import KEYS, LABELS, LABEL_NAMES
from .models import macro_f1

TRADE_COLUMNS = [
    "ticker", "signal_date", "buy_date", "planned_exit", "sell_date",
    "shares", "buy_price", "sell_price", "buy_fee", "sell_fee", "tax",
    "dividend", "net_profit", "delayed_exit",
]
EVENT_COLUMNS = ["ticker", "date", "event"]


def classification(actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=LABELS)
    if matrix.sum() != len(actual):
        raise ValueError("Unexpected class in evaluation")
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, zero_division=0,
    )
    breakdown = pd.DataFrame({
        "label": [LABEL_NAMES[i] for i in LABELS], "support": support,
        "precision": precision, "recall": recall, "f1": f1,
        "predicted": matrix.sum(axis=0), "correct": matrix.diagonal(),
    })
    metric = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": macro_f1(actual, predicted),
        "up_f1": f1[0], "flat_f1": f1[1], "down_f1": f1[2],
        "test_n": len(actual),
    }
    named = [LABEL_NAMES[i] for i in LABELS]
    cm = pd.DataFrame(matrix, columns=named)
    cm.insert(0, "真實類別", named)
    cm["實際總數"] = matrix.sum(axis=1)
    cm.loc[len(cm)] = ["預測總數", *matrix.sum(axis=0), matrix.sum()]
    return metric, cm, breakdown


def anomaly_errors(diag):
    actual = diag.label
    flagged = diag.flagged
    directional = actual.ne(0) & flagged
    wrong_direction = directional & diag.prediction.ne(actual)
    return {
        "missed_up": int((actual.eq(1) & ~flagged).sum()),
        "missed_down": int((actual.eq(-1) & ~flagged).sum()),
        "false_alarm_flat": int((actual.eq(0) & flagged).sum()),
        "directional_passed": int(directional.sum()),
        "wrong_direction": int(wrong_direction.sum()),
        "wrong_direction_rate": float(wrong_direction.sum() / directional.sum()) if directional.any() else None,
    }


@dataclass
class Position:
    signal_date: pd.Timestamp
    buy_date: pd.Timestamp
    planned_exit: pd.Timestamp
    shares: int
    buy_price: float
    buy_fee: float
    dividend: float = 0.0


def executable(price, volume):
    return np.isfinite(price) and np.isfinite(volume) and price > 0 and volume > 0


def backtest(predictions, sessions, quotes, settings):
    initial = float(settings["initial_cash"])
    cash = {t: initial / len(quotes) for t in quotes}
    positions, orders = {}, {}
    mark = {}
    trades, events, daily = [], [], []
    commission, tax = settings["commission"], settings["sell_tax"]
    test_sessions = sessions[sessions >= pd.Timestamp(settings["test_start"])]
    if len(test_sessions) < 4:
        raise ValueError("At least four test sessions are required for a three-day trade")
    for ticker, bars in quotes.items():
        if bars.loc[test_sessions, "split"].fillna(0).ne(0).any():
            raise ValueError(
                f"{ticker}: split within test horizon. Validate the as-traded price/quantity convention "
                "before simulating execution on this Yahoo snapshot."
            )
    if predictions.duplicated(KEYS).any():
        raise ValueError("Duplicate decisions in backtest")
    actionable = predictions.loc[predictions.prediction.eq(1)].groupby("signal_date")["ticker"].agg(list)
    for i, day in enumerate(test_sessions):
        for ticker, bars in quotes.items():
            bar = bars.loc[day]
            position = positions.get(ticker)
            # Entitlement applies to shares carried into the ex-dividend session.
            if position and pd.notna(bar.dividend) and bar.dividend != 0:
                dividend = position.shares * float(bar.dividend)
                position.dividend += dividend
                cash[ticker] += dividend

            if ticker in orders:
                signal_date, exit_date = orders.pop(ticker)
                if not executable(bar.open, bar.volume):
                    events.append((ticker, day, "buy_cancelled_invalid_open"))
                else:
                    cost_per_share = float(bar.open) * (1 + commission)
                    shares = floor(cash[ticker] / cost_per_share)
                    if shares < 1:
                        events.append((ticker, day, "buy_cancelled_insufficient_cash"))
                    else:
                        gross = shares * float(bar.open)
                        cash[ticker] -= shares * cost_per_share
                        mark[ticker] = float(bar.open)
                        positions[ticker] = Position(signal_date, day, exit_date, shares, float(bar.open), gross * commission)
                        events.append((ticker, day, "buy_filled"))

            if executable(bar.close, bar.volume):
                mark[ticker] = float(bar.close)
            position = positions.get(ticker)
            if position and day >= position.planned_exit:
                if not executable(bar.close, bar.volume):
                    if day == position.planned_exit:
                        events.append((ticker, day, "sell_delayed_invalid_close"))
                else:
                    gross = position.shares * float(bar.close)
                    fee, levy = gross * commission, gross * tax
                    net_sale = gross - fee - levy
                    cash[ticker] += net_sale
                    profit = net_sale + position.dividend - position.shares * position.buy_price - position.buy_fee
                    trades.append((
                        ticker, position.signal_date, position.buy_date, position.planned_exit, day,
                        position.shares, position.buy_price, float(bar.close), position.buy_fee,
                        fee, levy, position.dividend, profit, day != position.planned_exit,
                    ))
                    del positions[ticker]
                    events.append((ticker, day, "sell_filled"))

        if i + 3 < len(test_sessions):
            for ticker in actionable.get(day, []):
                if ticker in positions or ticker in orders:
                    events.append((ticker, day, "signal_ignored_open_position"))
                    continue
                orders[ticker] = (day, test_sessions[i + 3])
                events.append((ticker, day, "buy_scheduled"))

        holdings = sum(mark[ticker] * pos.shares for ticker, pos in positions.items())
        daily.append((day, sum(cash.values()), holdings, sum(cash.values()) + holdings))

    nav = pd.DataFrame(daily, columns=["date", "cash", "holdings_value", "nav"])
    nav["drawdown"] = 1 - nav.nav / nav.nav.cummax().clip(lower=initial)
    transactions = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    activity = pd.DataFrame(events, columns=EVENT_COLUMNS)
    statistics = {
        "signal_rows": len(predictions),
        "up_signals": int(predictions.prediction.eq(1).sum()),
        "completed_trades": len(transactions),
        "initial_nav": initial, "final_nav": float(nav.nav.iloc[-1]),
        "net_return": float(nav.nav.iloc[-1] / initial - 1),
        "max_drawdown": float(nav.drawdown.max()),
        "open_at_end": len(positions),
        "cancelled_buys": int(activity.event.str.startswith("buy_cancelled").sum()),
        "delayed_exits": int(activity.event.eq("sell_delayed_invalid_close").sum()),
    }
    return statistics, transactions, nav, activity
