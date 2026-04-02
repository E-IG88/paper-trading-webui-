from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import yfinance as yf
import numpy as np
import json
import os
import re
import math
import uuid
from datetime import datetime
from threading import Thread, Lock
import time

INITIAL_BALANCE = 10000
SHORT_WINDOW = 10
LONG_WINDOW = 30
MAX_BACKTEST_DAYS = 365

STATE_FILE = os.environ.get("STATE_FILE", "trader_state.json")

STRATEGIES = {
    "aggressive": {
        "name": "Aggressive",
        "short_ma": 10,
        "long_ma": 20,
        "stop_loss": 0.015,
        "trail_stop": 0.02,
        "profit_target": 0.02,
        "breakout_pct": 0.015,
        "min_trades": 10,
        "description": "Short-term momentum trading with tight stops"
    },
    "balanced": {
        "name": "Balanced",
        "short_ma": 10,
        "long_ma": 30,
        "stop_loss": 0.03,
        "trail_stop": 0.03,
        "profit_target": 0.03,
        "breakout_pct": 0.02,
        "min_trades": 20,
        "description": "Standard strategy with moderate risk"
    },
    "conservative": {
        "name": "Conservative",
        "short_ma": 20,
        "long_ma": 50,
        "stop_loss": 0.05,
        "trail_stop": 0.05,
        "profit_target": 0.05,
        "breakout_pct": 0.025,
        "min_trades": 40,
        "description": "Long-term trend following with wider stops"
    }
}


class LiveTrader:
    def __init__(self, balance):
        self.initial_balance = balance
        self.balance = balance
        self.position = 0
        self.entry_price = 0
        self.peak_since_entry = 0
        self.trade_log = []
        self.price_history = []
        self.price_timestamps = []
        self.signals_history = []

    def buy(self, price, reason=""):
        if self.position == 0:
            self.position = self.balance / price
            self.entry_price = price
            self.peak_since_entry = price
            self.balance = 0
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = f"[{ts}] BUY  ${price:.2f} ({reason})"
            self.trade_log.append(entry)
            return entry
        return None

    def sell(self, price, reason=""):
        if self.position > 0:
            pnl = (price - self.entry_price) * self.position
            self.balance = self.position * price
            self.position = 0
            self.entry_price = 0
            self.peak_since_entry = 0
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = f"[{ts}] SELL ${price:.2f} ({reason}) P&L: ${pnl:+.2f}"
            self.trade_log.append(entry)
            return entry
        return None

    def value(self, price):
        return self.balance + (self.position * price)

    def to_dict(self):
        return {
            "initial_balance": self.initial_balance,
            "balance": self.balance,
            "position": self.position,
            "entry_price": self.entry_price,
            "peak_since_entry": self.peak_since_entry,
            "trade_log": self.trade_log,
            "price_history": self.price_history[-500:],
            "price_timestamps": self.price_timestamps[-500:],
            "signals_history": self.signals_history[-100:],
        }

    @classmethod
    def from_dict(cls, d):
        t = cls(d["initial_balance"])
        t.balance = d["balance"]
        t.position = d["position"]
        t.entry_price = d["entry_price"]
        t.peak_since_entry = d["peak_since_entry"]
        t.trade_log = d["trade_log"]
        t.price_history = d.get("price_history", [])
        t.price_timestamps = d.get("price_timestamps", [])
        t.signals_history = d.get("signals_history", [])
        return t


def save_state(trader):
    with open(STATE_FILE, "w") as f:
        json.dump(trader.to_dict(), f, indent=2)


def load_historical_data(trader, symbol, hours=12):
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d", interval="1m")
        if data.empty:
            data = ticker.history(period="5d", interval="5m")
        if not data.empty:
            data = data.reset_index()
            for i in range(len(data)):
                price = float(data["Close"].iloc[i])
                ts = data["Datetime"].iloc[i].to_pydatetime()
                if ts.tzinfo:
                    ts = ts.replace(tzinfo=None)
                trader.price_history.append(price)
                trader.price_timestamps.append(ts.strftime("%H:%M"))
    except Exception as e:
        print(f"Error loading historical data: {e}")


def get_live_price(symbol):
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d", interval="1m")
        if data.empty:
            data = ticker.history(period="5d", interval="1d")
            if data.empty:
                return None, False, 0
            return float(data["Close"].iloc[-1]), False, 0
        return float(data["Close"].iloc[-1]), True, 0
    except Exception as e:
        if "RateLimit" in type(e).__name__ or "Too Many Requests" in str(e):
            return None, False, 30
        return None, False, 5


def evaluate_signals_logic(prices, position, peak_since_entry, i, strategy_key="balanced"):
    signals = []
    s = STRATEGIES[strategy_key]

    min_idx = s["min_trades"]
    if i < min_idx:
        return signals, peak_since_entry

    # Stop-loss: hard stop at a fixed percentage below peak
    if i >= 5 and position > 0:
        peak_since_entry = max(peak_since_entry, prices[i])
        stop = peak_since_entry * (1 - s["stop_loss"])
        if prices[i] <= stop:
            signals.append({"action": "SELL", "reason": "Stop-loss", "strength": 3})

    # Trailing stop: tighter dynamic stop that triggers earlier than stop-loss
    trail_trigger = 1 - (s["trail_stop"] * 0.67)
    if i >= 5 and position > 0:
        trail_level = peak_since_entry * trail_trigger
        if prices[i] <= trail_level and prices[i] > peak_since_entry * (1 - s["stop_loss"]):
            signals.append({"action": "SELL", "reason": "Trailing stop", "strength": 2})

    # Profit target
    avg_period = s["short_ma"]
    if i >= avg_period and position > 0:
        avg = np.mean(prices[i-avg_period:i])
        if prices[i] > avg * (1 + s["profit_target"]):
            signals.append({"action": "SELL", "reason": "Profit target", "strength": 2})

    # Uptrend breakout
    long_ma = s["long_ma"]
    if i >= long_ma and position == 0:
        sma_short = np.mean(prices[i-s["short_ma"]:i])
        sma_long = np.mean(prices[i-long_ma:i])
        if prices[i] > sma_short * (1 + s["breakout_pct"]) and prices[i] > sma_long:
            signals.append({"action": "BUY", "reason": "Uptrend breakout", "strength": 2})

    # Golden cross: short MA crosses above long MA
    if i >= long_ma + 1 and position == 0:
        sma_short = np.mean(prices[i-s["short_ma"]:i])
        sma_long = np.mean(prices[i-long_ma:i])
        prev_sma_short = np.mean(prices[i-s["short_ma"]-1:i-1])
        prev_sma_long = np.mean(prices[i-long_ma-1:i-1])
        if sma_short > sma_long and prev_sma_short <= prev_sma_long and prices[i] > prices[i-1]:
            signals.append({"action": "BUY", "reason": "Golden cross", "strength": 3})

    # Death cross: short MA crosses below long MA
    if i >= long_ma + 1 and position > 0:
        sma_short = np.mean(prices[i-s["short_ma"]:i])
        sma_long = np.mean(prices[i-long_ma:i])
        prev_sma_short = np.mean(prices[i-s["short_ma"]-1:i-1])
        prev_sma_long = np.mean(prices[i-long_ma-1:i-1])
        if sma_short < sma_long and prev_sma_short >= prev_sma_long:
            signals.append({"action": "SELL", "reason": "Death cross", "strength": 3})

    return signals, peak_since_entry


def backtest_strategy(prices, strategy_key):
    s = STRATEGIES[strategy_key]
    balance = INITIAL_BALANCE
    position = 0
    peak_since_entry = 0
    entry_price = 0
    wins = 0
    losses = 0
    total_pnl = 0
    trades = []

    for i in range(s["min_trades"], len(prices)):
        signals, peak_since_entry = evaluate_signals_logic(prices, position, peak_since_entry, i, strategy_key)

        if len(signals) == 0:
            continue

        strongest = max(signals, key=lambda sig: sig["strength"])

        if strongest["action"] == "BUY" and position == 0:
            position = balance / prices[i]
            entry_price = prices[i]
            peak_since_entry = prices[i]
            balance = 0
            trades.append({
                "bar": i, "action": "BUY", "price": round(prices[i], 2),
                "pnl": 0, "reason": strongest["reason"]
            })

        elif strongest["action"] == "SELL" and position > 0:
            pnl = (prices[i] - entry_price) * position
            balance = position * prices[i]
            if pnl > 0:
                wins += 1
            else:
                losses += 1
            total_pnl += pnl
            trades.append({
                "bar": i, "action": "SELL", "price": round(prices[i], 2),
                "pnl": round(pnl, 2), "reason": strongest["reason"]
            })
            position = 0
            entry_price = 0

    final_value = balance + (position * prices[-1]) if position > 0 else balance
    total_return = ((final_value / INITIAL_BALANCE) - 1) * 100
    total_trades = wins + losses
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    return {
        "strategy_key": strategy_key,
        "name": s["name"],
        "description": s["description"],
        "initial_balance": INITIAL_BALANCE,
        "final_value": round(final_value, 2),
        "total_pnl": round(total_pnl, 2),
        "total_return_pct": round(total_return, 2),
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "trades": trades[-100:],
    }


def evaluate_signals(trader, price, strategy_key="balanced"):
    """Evaluate signals for live trading using the unified signal logic."""
    prices = trader.price_history
    s = STRATEGIES[strategy_key]

    if len(prices) < s["long_ma"] + 1:
        return []

    # Build a price array ending with current price for evaluation.
    # Use the history up to (not including) the last appended price,
    # then append the current price so crossover comparisons work correctly.
    eval_prices = list(prices[:-1]) + [price] if len(prices) > 0 else [price]
    i = len(eval_prices) - 1

    signals, new_peak = evaluate_signals_logic(
        eval_prices, trader.position, trader.peak_since_entry, i, strategy_key
    )
    trader.peak_since_entry = new_peak
    return signals


def evaluate_custom_signals(trader, price, algorithm):
    """Evaluate signals for live trading using a custom algorithm."""
    prices = trader.price_history
    if len(prices) < 2:
        return []

    eval_prices = list(prices[:-1]) + [price] if len(prices) > 0 else [price]
    i = len(eval_prices) - 1

    position = trader.position
    entry_price = trader.entry_price
    peak = max(trader.peak_since_entry, price) if position > 0 else 0

    # Trough: track lowest price when not in position
    trough = min(eval_prices[-min(50, len(eval_prices)):]) if position == 0 else 0

    # Approximate bars_held from price history length since entry
    bars_held = 0
    if position > 0 and entry_price > 0:
        for j in range(len(eval_prices) - 1, -1, -1):
            if eval_prices[j] == entry_price:
                bars_held = i - j
                break

    conditions = algorithm.get("conditions", [])
    signals = []
    for c in conditions:
        sig = evaluate_custom_condition(
            c["type"], c.get("params", {}),
            eval_prices, i, position, entry_price, peak, trough, bars_held
        )
        if sig:
            sig["strength"] = 3
            signals.append(sig)

    if position > 0:
        trader.peak_since_entry = peak

    return signals


def _validate_symbol(symbol):
    """Basic validation: alphanumeric, dots, hyphens, equals, carets. Max 20 chars."""
    if not symbol or len(symbol) > 20:
        return False
    return bool(re.match(r'^[A-Z0-9.\-=^]+$', symbol))


# ---------------------------------------------------------------------------
# Custom Algorithm Engine
# ---------------------------------------------------------------------------

ALGORITHMS_FILE = os.environ.get("ALGORITHMS_FILE", "algorithms.json")

CONDITION_TYPES = {
    "trail_rise_sell": {
        "name": "Trail Rise & Sell at Top",
        "side": "exit",
        "description": "Tracks the highest price since entry. When the price drops a configured percentage from that peak, it signals a sell -- the idea being that the peak was the top and the drop confirms it.",
        "params": {
            "drop_pct": {"label": "Drop from peak %", "default": 3.0, "min": 0.5, "max": 20.0, "step": 0.5}
        }
    },
    "trail_fall_buy": {
        "name": "Trail Fall & Buy at Bottom",
        "side": "entry",
        "description": "Tracks the lowest price since the last sell (or since monitoring began). When price rises a configured percentage from that trough, it signals a buy -- the idea being that the trough was the bottom and the rise confirms it.",
        "params": {
            "rise_pct": {"label": "Rise from trough %", "default": 3.0, "min": 0.5, "max": 20.0, "step": 0.5}
        }
    },
    "ma_crossover": {
        "name": "Moving Average Crossover",
        "side": "both",
        "description": "Uses two moving averages (short and long period). When the short MA crosses above the long MA (golden cross), it signals a buy. When it crosses below (death cross), it signals a sell. Larger period gaps produce fewer but higher-conviction signals.",
        "params": {
            "short_period": {"label": "Short MA period", "default": 10, "min": 2, "max": 50, "step": 1},
            "long_period": {"label": "Long MA period", "default": 30, "min": 5, "max": 200, "step": 1}
        }
    },
    "rsi": {
        "name": "RSI (Relative Strength Index)",
        "side": "both",
        "description": "RSI measures the speed and magnitude of recent price changes on a 0-100 scale. Values below the oversold threshold suggest the asset is undervalued (buy signal). Values above the overbought threshold suggest it is overvalued (sell signal).",
        "params": {
            "period": {"label": "RSI period", "default": 14, "min": 2, "max": 50, "step": 1},
            "oversold": {"label": "Oversold threshold", "default": 30, "min": 5, "max": 45, "step": 1},
            "overbought": {"label": "Overbought threshold", "default": 70, "min": 55, "max": 95, "step": 1}
        }
    },
    "stop_loss": {
        "name": "Stop Loss",
        "side": "exit",
        "description": "A hard exit that triggers when the price drops a fixed percentage below the entry price. This limits the maximum loss on any single trade regardless of other conditions.",
        "params": {
            "loss_pct": {"label": "Max loss %", "default": 5.0, "min": 0.5, "max": 30.0, "step": 0.5}
        }
    },
    "profit_target": {
        "name": "Profit Target",
        "side": "exit",
        "description": "Signals a sell when price rises a fixed percentage above the entry price. Locks in gains at a predetermined level rather than waiting for a reversal signal.",
        "params": {
            "gain_pct": {"label": "Target gain %", "default": 5.0, "min": 0.5, "max": 50.0, "step": 0.5}
        }
    },
    "time_exit": {
        "name": "Time-Based Exit",
        "side": "exit",
        "description": "Signals a sell after holding a position for a fixed number of bars (price data points). Useful for strategies that expect moves to play out within a known time window.",
        "params": {
            "bars": {"label": "Hold period (bars)", "default": 20, "min": 1, "max": 200, "step": 1}
        }
    },
    "breakout": {
        "name": "Breakout",
        "side": "entry",
        "description": "Signals a buy when the price breaks above the highest high of the last N bars by a configured margin. Captures the start of strong upward moves.",
        "params": {
            "lookback": {"label": "Lookback bars", "default": 20, "min": 2, "max": 100, "step": 1},
            "margin_pct": {"label": "Breakout margin %", "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.5}
        }
    },
}


def compute_rsi(prices, period):
    """Compute RSI for a price array. Returns array of same length (NaN for insufficient data)."""
    if len(prices) < period + 1:
        return [float('nan')] * len(prices)

    deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    rsi_values = [float('nan')] * (period)

    gains = [max(d, 0) for d in deltas[:period]]
    losses = [abs(min(d, 0)) for d in deltas[:period]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:
        rsi_values.append(100.0)
    else:
        rs = avg_gain / avg_loss
        rsi_values.append(100.0 - (100.0 / (1.0 + rs)))

    for j in range(period, len(deltas)):
        d = deltas[j]
        gain = max(d, 0)
        loss = abs(min(d, 0))
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            rsi_values.append(100.0)
        else:
            rs = avg_gain / avg_loss
            rsi_values.append(100.0 - (100.0 / (1.0 + rs)))

    return rsi_values


def evaluate_custom_condition(ctype, params, prices, i, position, entry_price, peak, trough, bars_held):
    """Evaluate a single condition at index i. Returns a signal dict or None."""
    price = prices[i]

    if ctype == "trail_rise_sell":
        if position > 0:
            drop_pct = params.get("drop_pct", 3.0) / 100.0
            if peak > 0 and price <= peak * (1 - drop_pct):
                return {"action": "SELL", "reason": f"Trail sell: {params['drop_pct']}% drop from peak ${peak:.2f}"}
        return None

    elif ctype == "trail_fall_buy":
        if position == 0:
            rise_pct = params.get("rise_pct", 3.0) / 100.0
            if trough > 0 and price >= trough * (1 + rise_pct):
                return {"action": "BUY", "reason": f"Trail buy: {params['rise_pct']}% rise from trough ${trough:.2f}"}
        return None

    elif ctype == "ma_crossover":
        short_p = int(params.get("short_period", 10))
        long_p = int(params.get("long_period", 30))
        if i < long_p + 1:
            return None
        sma_short = np.mean(prices[i-short_p:i])
        sma_long = np.mean(prices[i-long_p:i])
        prev_sma_short = np.mean(prices[i-short_p-1:i-1])
        prev_sma_long = np.mean(prices[i-long_p-1:i-1])
        if position == 0 and sma_short > sma_long and prev_sma_short <= prev_sma_long:
            return {"action": "BUY", "reason": f"MA crossover: {short_p} crossed above {long_p}"}
        elif position > 0 and sma_short < sma_long and prev_sma_short >= prev_sma_long:
            return {"action": "SELL", "reason": f"MA crossover: {short_p} crossed below {long_p}"}
        return None

    elif ctype == "rsi":
        period = int(params.get("period", 14))
        oversold = params.get("oversold", 30)
        overbought = params.get("overbought", 70)
        if i < period + 1:
            return None
        rsi_vals = compute_rsi(prices[:i+1], period)
        rsi = rsi_vals[-1]
        if math.isnan(rsi):
            return None
        if position == 0 and rsi < oversold:
            return {"action": "BUY", "reason": f"RSI oversold: {rsi:.1f} < {oversold}"}
        elif position > 0 and rsi > overbought:
            return {"action": "SELL", "reason": f"RSI overbought: {rsi:.1f} > {overbought}"}
        return None

    elif ctype == "stop_loss":
        if position > 0 and entry_price > 0:
            loss_pct = params.get("loss_pct", 5.0) / 100.0
            if price <= entry_price * (1 - loss_pct):
                return {"action": "SELL", "reason": f"Stop loss: {params['loss_pct']}% below entry ${entry_price:.2f}"}
        return None

    elif ctype == "profit_target":
        if position > 0 and entry_price > 0:
            gain_pct = params.get("gain_pct", 5.0) / 100.0
            if price >= entry_price * (1 + gain_pct):
                return {"action": "SELL", "reason": f"Profit target: {params['gain_pct']}% above entry ${entry_price:.2f}"}
        return None

    elif ctype == "time_exit":
        if position > 0:
            max_bars = int(params.get("bars", 20))
            if bars_held >= max_bars:
                return {"action": "SELL", "reason": f"Time exit: held {bars_held} bars"}
        return None

    elif ctype == "breakout":
        if position == 0:
            lookback = int(params.get("lookback", 20))
            margin_pct = params.get("margin_pct", 1.0) / 100.0
            if i < lookback:
                return None
            recent_high = max(prices[i-lookback:i])
            if price > recent_high * (1 + margin_pct):
                return {"action": "BUY", "reason": f"Breakout above {lookback}-bar high ${recent_high:.2f}"}
        return None

    return None


def backtest_custom_algorithm(prices, algorithm):
    """Run a custom algorithm against a price array and return performance metrics."""
    conditions = algorithm.get("conditions", [])
    if not conditions:
        return {
            "name": algorithm.get("name", "Custom"),
            "initial_balance": INITIAL_BALANCE,
            "final_value": INITIAL_BALANCE,
            "total_pnl": 0,
            "total_return_pct": 0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "trades": [],
        }

    balance = INITIAL_BALANCE
    position = 0
    entry_price = 0
    peak = 0
    trough = prices[0] if prices else 0
    bars_held = 0
    entry_bar = 0
    wins = 0
    losses = 0
    total_pnl = 0
    trades = []

    # Determine minimum lookback from conditions
    min_start = 2
    for c in conditions:
        ct = c.get("type", "")
        p = c.get("params", {})
        if ct == "ma_crossover":
            min_start = max(min_start, int(p.get("long_period", 30)) + 1)
        elif ct == "rsi":
            min_start = max(min_start, int(p.get("period", 14)) + 1)
        elif ct == "breakout":
            min_start = max(min_start, int(p.get("lookback", 20)))

    for i in range(min_start, len(prices)):
        price = prices[i]

        # Track trough when not in position
        if position == 0:
            trough = min(trough, price)
        else:
            peak = max(peak, price)
            bars_held = i - entry_bar

        # Evaluate all conditions
        signals = []
        for c in conditions:
            sig = evaluate_custom_condition(
                c["type"], c.get("params", {}),
                prices, i, position, entry_price, peak, trough, bars_held
            )
            if sig:
                signals.append(sig)

        if not signals:
            continue

        # Prioritize: if we have both BUY and SELL, SELL wins (risk management)
        sell_signals = [s for s in signals if s["action"] == "SELL"]
        buy_signals = [s for s in signals if s["action"] == "BUY"]

        if sell_signals and position > 0:
            pnl = (price - entry_price) * position
            balance = position * price
            if pnl > 0:
                wins += 1
            else:
                losses += 1
            total_pnl += pnl
            trades.append({
                "bar": i, "action": "SELL", "price": round(price, 2),
                "pnl": round(pnl, 2), "reason": sell_signals[0]["reason"]
            })
            position = 0
            entry_price = 0
            peak = 0
            trough = price
            bars_held = 0

        elif buy_signals and position == 0:
            position = balance / price
            entry_price = price
            peak = price
            entry_bar = i
            balance = 0
            trough = 0
            trades.append({
                "bar": i, "action": "BUY", "price": round(price, 2),
                "pnl": 0, "reason": buy_signals[0]["reason"]
            })

    final_value = balance + (position * prices[-1]) if position > 0 else balance
    total_return = ((final_value / INITIAL_BALANCE) - 1) * 100
    total_trades = wins + losses
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    return {
        "name": algorithm.get("name", "Custom"),
        "initial_balance": INITIAL_BALANCE,
        "final_value": round(final_value, 2),
        "total_pnl": round(total_pnl, 2),
        "total_return_pct": round(total_return, 2),
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "trades": trades[-50:],
    }


EXAMPLE_ALGORITHMS = [
    {
        "id": "example1",
        "name": "Trail Top/Bottom",
        "conditions": [
            {"type": "trail_fall_buy", "params": {"rise_pct": 3.0}},
            {"type": "trail_rise_sell", "params": {"drop_pct": 2.5}},
            {"type": "stop_loss", "params": {"loss_pct": 5.0}},
        ]
    },
]


def load_algorithms():
    """Load saved algorithms from disk. Seeds example on first run."""
    if os.path.exists(ALGORITHMS_FILE):
        with open(ALGORITHMS_FILE, "r") as f:
            return json.load(f)
    # First run: seed with examples
    save_algorithms(EXAMPLE_ALGORITHMS)
    return list(EXAMPLE_ALGORITHMS)


def save_algorithms(algorithms):
    """Save algorithms to disk."""
    with open(ALGORITHMS_FILE, "w") as f:
        json.dump(algorithms, f, indent=2)


def validate_algorithm(algo):
    """Validate an algorithm definition. Returns (is_valid, error_message)."""
    name = algo.get("name", "").strip()
    if not name or len(name) > 50:
        return False, "Name is required (max 50 characters)"

    conditions = algo.get("conditions", [])
    if not conditions:
        return False, "At least one condition is required"
    if len(conditions) > 10:
        return False, "Maximum 10 conditions per algorithm"

    for c in conditions:
        ctype = c.get("type", "")
        if ctype not in CONDITION_TYPES:
            return False, f"Unknown condition type: {ctype}"
        spec = CONDITION_TYPES[ctype]
        params = c.get("params", {})
        for pname, pspec in spec["params"].items():
            val = params.get(pname)
            if val is None:
                continue
            if not isinstance(val, (int, float)):
                return False, f"Parameter {pname} must be a number"
            if val < pspec["min"] or val > pspec["max"]:
                return False, f"Parameter {pname} must be between {pspec['min']} and {pspec['max']}"

    return True, ""


def create_app(start_background=True):
    """Factory function to create the Flask app. Set start_background=False for testing."""
    app = Flask(__name__)
    CORS(app, origins=["http://localhost:*", "http://127.0.0.1:*"])

    state = {
        "trader": None,
        "current_price": None,
        "current_symbol": "CL=F",
        "market_open": False,
        "last_action": "",
        "auto_trade_enabled": True,
        "last_auto_trade_time": 0,
        "last_signal_record_time": 0,
        "start_time": time.time(),
        "running": True,
        "active_strategy": "balanced",  # built-in key OR "custom:<id>"
    }
    lock = Lock()

    def _get_active_signals(trader, price):
        """Dispatch signal evaluation based on active strategy type."""
        key = state["active_strategy"]
        if key.startswith("custom:"):
            algo_id = key[7:]
            algorithms = load_algorithms()
            algo = next((a for a in algorithms if a["id"] == algo_id), None)
            if algo:
                return evaluate_custom_signals(trader, price, algo)
            return []
        else:
            if key in STRATEGIES:
                return evaluate_signals(trader, price, key)
            return []

    def _get_active_label():
        """Return a display name for the active strategy."""
        key = state["active_strategy"]
        if key.startswith("custom:"):
            algo_id = key[7:]
            algorithms = load_algorithms()
            algo = next((a for a in algorithms if a["id"] == algo_id), None)
            return algo["name"] if algo else "Unknown"
        return STRATEGIES.get(key, {}).get("name", key)

    AUTO_TRADE_COOLDOWN = 60
    SIGNAL_RECORD_COOLDOWN = 60

    def _init_trader():
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r") as f:
                state["trader"] = LiveTrader.from_dict(json.load(f))
        else:
            state["trader"] = LiveTrader(INITIAL_BALANCE)
            load_historical_data(state["trader"], state["current_symbol"], hours=12)

    def record_signals(signals, price):
        now = time.time()
        if len(signals) > 0 and (now - state["last_signal_record_time"]) >= SIGNAL_RECORD_COOLDOWN:
            strongest = max(signals, key=lambda s: s["strength"])
            entry = {
                "time": datetime.now().strftime("%H:%M:%S"),
                "price": price,
                "action": strongest["action"],
                "reason": strongest["reason"],
                "strength": strongest["strength"]
            }
            state["trader"].signals_history.append(entry)
            if len(state["trader"].signals_history) > 100:
                state["trader"].signals_history = state["trader"].signals_history[-100:]
            state["last_signal_record_time"] = now

    def auto_trade(signals, price):
        record_signals(signals, price)

        if not state["auto_trade_enabled"]:
            return

        if time.time() - state["last_auto_trade_time"] < AUTO_TRADE_COOLDOWN:
            return

        if len(signals) == 0:
            return

        strongest = max(signals, key=lambda s: s["strength"])
        trader = state["trader"]

        if strongest["action"] == "BUY" and trader.position == 0:
            result = trader.buy(price, f"AUTO: {strongest['reason']}")
            if result:
                state["last_action"] = result
                state["last_auto_trade_time"] = time.time()
                save_state(trader)

        elif strongest["action"] == "SELL" and trader.position > 0:
            result = trader.sell(price, f"AUTO: {strongest['reason']}")
            if result:
                state["last_action"] = result
                state["last_auto_trade_time"] = time.time()
                save_state(trader)

    def price_update_loop():
        last_price = None

        while state["running"]:
            with lock:
                symbol = state["current_symbol"]

            price, market_open_flag, backoff = get_live_price(symbol)

            if price is None:
                time.sleep(backoff if backoff > 0 else 5)
                continue

            with lock:
                trader = state["trader"]
                if price != last_price:
                    trader.price_history.append(price)
                    trader.price_timestamps.append(datetime.now().strftime("%H:%M"))
                    last_price = price

                if trader.position > 0:
                    trader.peak_since_entry = max(trader.peak_since_entry, price)

                state["current_price"] = price
                state["market_open"] = market_open_flag

                signals = _get_active_signals(trader, price)
                auto_trade(signals, price)

                save_state(trader)

            time.sleep(5)

    _init_trader()

    if start_background:
        update_thread = Thread(target=price_update_loop, daemon=True)
        update_thread.start()

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/backtest")
    def backtest_page():
        return render_template("backtest.html")

    @app.route("/algorithms")
    def algorithms_page():
        return render_template("algorithms.html")

    @app.route("/api/status")
    def status():
        with lock:
            current_price = state["current_price"]
            if current_price is None:
                return jsonify({"error": "Price not available yet"}), 503

            trader = state["trader"]
            signals = _get_active_signals(trader, current_price)

            # Build list of all selectable algorithms
            algorithms = load_algorithms()
            available = []
            for key, s in STRATEGIES.items():
                available.append({"id": key, "name": s["name"], "type": "builtin"})
            for a in algorithms:
                available.append({"id": f"custom:{a['id']}", "name": a["name"], "type": "custom"})

            return jsonify({
                "price": current_price,
                "symbol": state["current_symbol"],
                "market_open": state["market_open"],
                "auto_trade_enabled": state["auto_trade_enabled"],
                "active_strategy": state["active_strategy"],
                "active_strategy_name": _get_active_label(),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "uptime": int(time.time() - state["start_time"]),
                "trader": {
                    "initial_balance": trader.initial_balance,
                    "balance": trader.balance,
                    "position": trader.position,
                    "entry_price": trader.entry_price,
                    "peak_since_entry": trader.peak_since_entry,
                    "value": trader.value(current_price),
                    "pnl": trader.value(current_price) - trader.initial_balance,
                    "pnl_pct": ((trader.value(current_price) / trader.initial_balance) - 1) * 100,
                },
                "signals": signals,
                "signals_history": trader.signals_history,
                "trade_log": trader.trade_log[-10:],
                "price_history": trader.price_history[-2000:],
                "price_timestamps": trader.price_timestamps[-2000:],
                "last_action": state["last_action"],
                "strategies": STRATEGIES,
                "available_algorithms": available,
            })

    @app.route("/api/buy", methods=["POST"])
    def buy():
        with lock:
            current_price = state["current_price"]
            if current_price is None:
                return jsonify({"error": "Price not available"}), 503

            trader = state["trader"]
            result = trader.buy(current_price, "MANUAL")
            if result:
                state["last_action"] = result
                save_state(trader)
                return jsonify({"success": True, "message": result})
            else:
                state["last_action"] = "Already holding stock -- sell first"
                return jsonify({"success": False, "message": state["last_action"]})

    @app.route("/api/sell", methods=["POST"])
    def sell():
        with lock:
            current_price = state["current_price"]
            if current_price is None:
                return jsonify({"error": "Price not available"}), 503

            trader = state["trader"]
            result = trader.sell(current_price, "MANUAL")
            if result:
                state["last_action"] = result
                save_state(trader)
                return jsonify({"success": True, "message": result})
            else:
                state["last_action"] = "No position to sell -- buy first"
                return jsonify({"success": False, "message": state["last_action"]})

    @app.route("/api/reset", methods=["POST"])
    def reset():
        with lock:
            state["trader"] = LiveTrader(INITIAL_BALANCE)
            state["current_price"] = None
            state["last_action"] = ""
            save_state(state["trader"])
            return jsonify({"success": True, "message": "State reset"})

    @app.route("/api/symbol", methods=["POST"])
    def change_symbol():
        data = request.get_json() or {}
        new_symbol = data.get("symbol", "").strip().upper()

        if not _validate_symbol(new_symbol):
            return jsonify({"success": False, "error": "Invalid symbol"}), 400

        with lock:
            if new_symbol == state["current_symbol"]:
                return jsonify({"success": True, "symbol": state["current_symbol"], "message": "Same symbol"})

            state["current_symbol"] = new_symbol
            state["trader"] = LiveTrader(INITIAL_BALANCE)
            state["current_price"] = None
            state["last_action"] = ""
            state["last_auto_trade_time"] = 0
            state["last_signal_record_time"] = 0
            load_historical_data(state["trader"], state["current_symbol"], hours=12)

            # Fetch first price immediately so the UI doesn't show a blank
            price, mkt, _ = get_live_price(state["current_symbol"])
            if price is not None:
                state["current_price"] = price
                state["market_open"] = mkt
                if state["trader"].price_history and state["trader"].price_history[-1] != price:
                    state["trader"].price_history.append(price)
                    state["trader"].price_timestamps.append(datetime.now().strftime("%H:%M"))

            save_state(state["trader"])

            return jsonify({"success": True, "symbol": state["current_symbol"], "message": f"Switched to {state['current_symbol']}"})

    @app.route("/api/price-history")
    def price_history():
        with lock:
            return jsonify({"history": state["trader"].price_history[-500:]})

    @app.route("/api/auto-trade", methods=["POST"])
    def toggle_auto_trade():
        data = request.get_json() or {}
        with lock:
            state["auto_trade_enabled"] = data.get("enabled", not state["auto_trade_enabled"])
            return jsonify({"success": True, "auto_trade_enabled": state["auto_trade_enabled"]})

    @app.route("/api/strategy", methods=["POST"])
    def change_strategy():
        data = request.get_json() or {}
        strategy_key = data.get("strategy", "").strip()

        # Validate: must be a built-in key or custom:<id>
        if strategy_key in STRATEGIES:
            pass  # valid built-in
        elif strategy_key.startswith("custom:"):
            algo_id = strategy_key[7:]
            algorithms = load_algorithms()
            if not any(a["id"] == algo_id for a in algorithms):
                return jsonify({"success": False, "error": "Algorithm not found"}), 404
        else:
            return jsonify({"success": False, "error": "Invalid strategy"}), 400

        with lock:
            state["active_strategy"] = strategy_key
            return jsonify({"success": True, "active_strategy": strategy_key, "active_strategy_name": _get_active_label()})

    @app.route("/api/backtest", methods=["GET"])
    def backtest():
        # Support both period-based and date-range-based queries
        start_date = request.args.get('start')
        end_date = request.args.get('end')
        days = request.args.get('days', default=30, type=int)
        days = max(1, min(days, MAX_BACKTEST_DAYS))
        interval = request.args.get('interval', default='1h')
        if interval not in ('1m', '5m', '15m', '30m', '1h', '1d'):
            interval = '1h'
        algo_ids = request.args.getlist('algo')  # specific algorithm IDs to test

        with lock:
            symbol_param = request.args.get('symbol')
            symbol = symbol_param.strip().upper() if symbol_param else state["current_symbol"]
            active_key = state["active_strategy"]

        try:
            ticker = yf.Ticker(symbol)
            if start_date:
                hist_data = ticker.history(start=start_date, end=end_date, interval=interval)
            else:
                hist_data = ticker.history(period=f"{days}d", interval=interval)
            if hist_data.empty:
                return jsonify({"error": "No data available for this range"}), 404

            prices = hist_data["Close"].tolist()
            timestamps = []
            hist_data_reset = hist_data.reset_index()
            date_col = "Datetime" if "Datetime" in hist_data_reset.columns else "Date"
            for i in range(len(hist_data_reset)):
                ts = hist_data_reset[date_col].iloc[i]
                if hasattr(ts, 'strftime'):
                    timestamps.append(ts.strftime("%Y-%m-%d %H:%M"))
                else:
                    timestamps.append(str(ts))

            results = {
                "aggressive": backtest_strategy(prices, "aggressive"),
                "balanced": backtest_strategy(prices, "balanced"),
                "conservative": backtest_strategy(prices, "conservative"),
            }
            results["days"] = days
            results["start"] = start_date or ""
            results["end"] = end_date or ""
            results["interval"] = interval
            results["symbol"] = symbol
            results["data_points"] = len(prices)
            results["price_range"] = f"${min(prices):.2f} - ${max(prices):.2f}"
            results["prices"] = prices[-2000:]
            results["timestamps"] = timestamps[-2000:]
            results["active_strategy"] = active_key

            # If active is a custom algorithm, include its backtest
            if active_key.startswith("custom:"):
                algo_id = active_key[7:]
                algorithms = load_algorithms()
                algo = next((a for a in algorithms if a["id"] == algo_id), None)
                if algo:
                    results["active_custom"] = backtest_custom_algorithm(prices, algo)

            # Run specific requested algorithms
            if algo_ids:
                algorithms = load_algorithms()
                results["custom_results"] = {}
                for aid in algo_ids:
                    algo = next((a for a in algorithms if a["id"] == aid), None)
                    if algo:
                        results["custom_results"][aid] = backtest_custom_algorithm(prices, algo)

            return jsonify(results)
        except Exception:
            return jsonify({"error": "Failed to run backtest"}), 500

    @app.route("/api/strategies", methods=["GET"])
    def get_strategies():
        return jsonify(STRATEGIES)

    @app.route("/api/search-symbol", methods=["GET"])
    def search_symbol():
        query = request.args.get("q", "").strip()
        if not query or len(query) > 30:
            return jsonify([])
        try:
            results = yf.Search(query, max_results=8)
            quotes = []
            for q in getattr(results, 'quotes', []):
                quotes.append({
                    "symbol": q.get("symbol", ""),
                    "name": q.get("shortname") or q.get("longname", ""),
                    "exchange": q.get("exchange", ""),
                    "type": q.get("quoteType", ""),
                })
            return jsonify(quotes)
        except Exception:
            return jsonify([])

    # -- Custom Algorithm Routes --

    @app.route("/api/condition-types", methods=["GET"])
    def get_condition_types():
        return jsonify(CONDITION_TYPES)

    @app.route("/api/algorithms", methods=["GET"])
    def list_algorithms():
        algorithms = load_algorithms()
        return jsonify(algorithms)

    @app.route("/api/algorithms", methods=["POST"])
    def create_algorithm():
        data = request.get_json() or {}
        valid, err = validate_algorithm(data)
        if not valid:
            return jsonify({"success": False, "error": err}), 400

        algo = {
            "id": str(uuid.uuid4())[:8],
            "name": data["name"].strip(),
            "conditions": data["conditions"],
        }

        algorithms = load_algorithms()
        if len(algorithms) >= 20:
            return jsonify({"success": False, "error": "Maximum 20 algorithms"}), 400
        algorithms.append(algo)
        save_algorithms(algorithms)
        return jsonify({"success": True, "algorithm": algo})

    @app.route("/api/algorithms/<algo_id>", methods=["PUT"])
    def update_algorithm(algo_id):
        data = request.get_json() or {}
        valid, err = validate_algorithm(data)
        if not valid:
            return jsonify({"success": False, "error": err}), 400

        algorithms = load_algorithms()
        for i, a in enumerate(algorithms):
            if a["id"] == algo_id:
                algorithms[i]["name"] = data["name"].strip()
                algorithms[i]["conditions"] = data["conditions"]
                save_algorithms(algorithms)
                return jsonify({"success": True, "algorithm": algorithms[i]})
        return jsonify({"success": False, "error": "Algorithm not found"}), 404

    @app.route("/api/algorithms/<algo_id>", methods=["DELETE"])
    def delete_algorithm(algo_id):
        algorithms = load_algorithms()
        algorithms = [a for a in algorithms if a["id"] != algo_id]
        save_algorithms(algorithms)
        return jsonify({"success": True})

    @app.route("/api/algorithms/backtest", methods=["POST"])
    def backtest_algorithm():
        data = request.get_json() or {}
        algo = data.get("algorithm")
        days = data.get("days", 30)
        days = max(1, min(days, MAX_BACKTEST_DAYS))

        if algo:
            valid, err = validate_algorithm(algo)
            if not valid:
                return jsonify({"error": err}), 400

        algo_id = data.get("algorithm_id")
        if not algo and algo_id:
            algorithms = load_algorithms()
            algo = next((a for a in algorithms if a["id"] == algo_id), None)
            if not algo:
                return jsonify({"error": "Algorithm not found"}), 404

        if not algo:
            return jsonify({"error": "No algorithm provided"}), 400

        with lock:
            symbol = state["current_symbol"]

        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=f"{days}d", interval="1h")
            if hist.empty:
                return jsonify({"error": "No data available"}), 404

            prices = hist["Close"].tolist()
            result = backtest_custom_algorithm(prices, algo)
            result["days"] = days
            result["price_range"] = f"${min(prices):.2f} - ${max(prices):.2f}"

            # Also run built-in strategies for comparison
            comparison = {}
            for key in STRATEGIES:
                comparison[key] = backtest_strategy(prices, key)
            result["comparison"] = comparison

            return jsonify(result)
        except Exception:
            return jsonify({"error": "Failed to run backtest"}), 500

    return app


app = create_app(start_background=False)

if __name__ == "__main__":
    app = create_app(start_background=True)
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
