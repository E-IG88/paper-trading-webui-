from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import yfinance as yf
import numpy as np
import json
import os
from datetime import datetime
from threading import Thread
import time

app = Flask(__name__)
CORS(app)

current_symbol = "CL=F"
INITIAL_BALANCE = 10000
SHORT_WINDOW = 10
LONG_WINDOW = 30

STATE_FILE = "trader_state.json"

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


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return LiveTrader.from_dict(json.load(f))
    trader = LiveTrader(INITIAL_BALANCE)
    load_historical_data(trader, current_symbol, hours=12)
    return trader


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

    trail_pct = s["trail_stop"]
    trail_trigger = 1 - (trail_pct * 0.67)
    
    if i >= 5 and position > 0:
        peak_since_entry = max(peak_since_entry, prices[i])
        stop = peak_since_entry * (1 - s["stop_loss"])
        if prices[i] <= stop:
            signals.append({"action": "SELL", "reason": "Stop-loss", "strength": 3})
        elif prices[i] <= peak_since_entry * trail_trigger:
            signals.append({"action": "SELL", "reason": "Trailing stop", "strength": 3})

    avg_period = s["short_ma"]
    if i >= avg_period and position > 0:
        avg = np.mean(prices[i-avg_period:i])
        if prices[i] > avg * (1 + s["profit_target"]):
            signals.append({"action": "SELL", "reason": "Profit target", "strength": 3})

    long_ma = s["long_ma"]
    if i >= long_ma and position == 0:
        sma_short = np.mean(prices[i-s["short_ma"]:i])
        sma_long = np.mean(prices[i-long_ma:i])
        if prices[i] > sma_short * (1 + s["breakout_pct"]) and prices[i] > sma_long:
            signals.append({"action": "BUY", "reason": "Uptrend breakout", "strength": 3})

    if i >= long_ma and position == 0:
        sma_short = np.mean(prices[i-s["short_ma"]:i])
        sma_long = np.mean(prices[i-long_ma:i])
        prev_sma_short = np.mean(prices[i-s["short_ma"]-1:i-1])
        prev_sma_long = np.mean(prices[i-long_ma-1:i-1])
        if sma_short > sma_long and prev_sma_short <= prev_sma_long and prices[i] > prices[i-1]:
            signals.append({"action": "BUY", "reason": "Golden cross", "strength": 3})

    if i >= long_ma and position > 0:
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
        
        elif strongest["action"] == "SELL" and position > 0:
            pnl = (prices[i] - entry_price) * position
            balance = position * prices[i]
            if pnl > 0:
                wins += 1
            else:
                losses += 1
            total_pnl += pnl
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
    }


def evaluate_signals(trader, price):
    signals = []
    prices = trader.price_history

    if len(prices) < 30:
        return signals

    trail_pct = 0.03
    if len(prices) >= 5 and trader.position > 0:
        trader.peak_since_entry = max(trader.peak_since_entry, price)
        stop = trader.peak_since_entry * (1 - trail_pct)
        if price <= stop:
            signals.append({"action": "SELL", "reason": f"Stop-loss (${trader.peak_since_entry:.2f})", "strength": 3})
        elif price <= trader.peak_since_entry * 0.97:
            signals.append({"action": "SELL", "reason": f"Trailing stop", "strength": 3})

    if len(prices) >= 10 and trader.position > 0:
        avg = np.mean(prices[-10:])
        if price > avg * 1.03:
            signals.append({"action": "SELL", "reason": "Profit target hit", "strength": 3})

    if len(prices) >= 20 and trader.position == 0:
        sma_20 = np.mean(prices[-20:])
        if price > sma_20 * 1.02:
            sma_50 = np.mean(prices[-50:]) if len(prices) >= 50 else sma_20
            if price > sma_50:
                signals.append({"action": "BUY", "reason": "Uptrend breakout", "strength": 3})

    if len(prices) >= LONG_WINDOW and trader.position == 0:
        sma_10 = np.mean(prices[-10:])
        sma_30 = np.mean(prices[-30:])
        prev_sma_10 = np.mean(prices[-11:-1])
        prev_sma_30 = np.mean(prices[-31:-1])
        if sma_10 > sma_30 and prev_sma_10 <= prev_sma_30 and price > prices[-1]:
            signals.append({"action": "BUY", "reason": "Golden cross", "strength": 3})

    if len(prices) >= LONG_WINDOW and trader.position > 0:
        sma_10 = np.mean(prices[-10:])
        sma_30 = np.mean(prices[-30:])
        prev_sma_10 = np.mean(prices[-11:-1])
        prev_sma_30 = np.mean(prices[-31:-1])
        if sma_10 < sma_30 and prev_sma_10 >= prev_sma_30:
            signals.append({"action": "SELL", "reason": "Death cross", "strength": 3})

    return signals


trader = load_state()
current_price = None
market_open = False
last_action = ""
_running = True
auto_trade_enabled = True
last_auto_trade_time = 0
AUTO_TRADE_COOLDOWN = 60
last_signal_record_time = 0
SIGNAL_RECORD_COOLDOWN = 60
start_time = time.time()


def record_signals(signals, price):
    global trader, last_signal_record_time
    if len(signals) > 0 and (time.time() - last_signal_record_time) >= SIGNAL_RECORD_COOLDOWN:
        strongest = max(signals, key=lambda s: s["strength"])
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "price": price,
            "action": strongest["action"],
            "reason": strongest["reason"],
            "strength": strongest["strength"]
        }
        trader.signals_history.append(entry)
        if len(trader.signals_history) > 100:
            trader.signals_history = trader.signals_history[-100:]
        last_signal_record_time = time.time()


def auto_trade(signals, price):
    global last_action, last_auto_trade_time, trader
    
    record_signals(signals, price)
    
    if not auto_trade_enabled:
        return
    
    if time.time() - last_auto_trade_time < AUTO_TRADE_COOLDOWN:
        return
    
    if len(signals) == 0:
        return
    
    strongest = max(signals, key=lambda s: s["strength"])
    
    if strongest["action"] == "BUY" and trader.position == 0:
        result = trader.buy(price, f"AUTO: {strongest['reason']}")
        if result:
            last_action = result
            last_auto_trade_time = time.time()
            save_state(trader)
    
    elif strongest["action"] == "SELL" and trader.position > 0:
        result = trader.sell(price, f"AUTO: {strongest['reason']}")
        if result:
            last_action = result
            last_auto_trade_time = time.time()
            save_state(trader)


def price_update_loop():
    global current_price, market_open, last_action, trader, _running, current_symbol
    last_price = None
    
    while _running:
        price, market_open, backoff = get_live_price(current_symbol)

        if price is None:
            time.sleep(backoff if backoff > 0 else 5)
            continue

        if price != last_price:
            trader.price_history.append(price)
            trader.price_timestamps.append(datetime.now().strftime("%H:%M"))
            last_price = price

        if trader.position > 0:
            trader.peak_since_entry = max(trader.peak_since_entry, price)

        current_price = price
        
        signals = evaluate_signals(trader, current_price)
        auto_trade(signals, current_price)
        
        save_state(trader)
        time.sleep(5)


update_thread = Thread(target=price_update_loop, daemon=True)
update_thread.start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    global current_price, market_open, last_action, trader, current_symbol
    
    if current_price is None:
        return jsonify({"error": "Price not available yet"}), 503
    
    signals = evaluate_signals(trader, current_price)
    
    return jsonify({
        "price": current_price,
        "symbol": current_symbol,
        "market_open": market_open,
        "auto_trade_enabled": auto_trade_enabled,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "uptime": int(time.time() - start_time),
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
        "last_action": last_action,
    })


@app.route("/api/buy", methods=["POST"])
def buy():
    global current_price, last_action, trader
    
    if current_price is None:
        return jsonify({"error": "Price not available"}), 503
    
    result = trader.buy(current_price, "MANUAL")
    if result:
        last_action = result
        save_state(trader)
        return jsonify({"success": True, "message": result})
    else:
        last_action = "Already holding stock -- sell first"
        return jsonify({"success": False, "message": last_action})


@app.route("/api/sell", methods=["POST"])
def sell():
    global current_price, last_action, trader
    
    if current_price is None:
        return jsonify({"error": "Price not available"}), 503
    
    result = trader.sell(current_price, "MANUAL")
    if result:
        last_action = result
        save_state(trader)
        return jsonify({"success": True, "message": result})
    else:
        last_action = "No position to sell -- buy first"
        return jsonify({"success": False, "message": last_action})


@app.route("/api/reset", methods=["POST"])
def reset():
    global trader, current_price, last_action
    
    trader = LiveTrader(INITIAL_BALANCE)
    current_price = None
    last_action = ""
    save_state(trader)
    return jsonify({"success": True, "message": "State reset"})


@app.route("/api/symbol", methods=["POST"])
def change_symbol():
    global trader, current_price, last_action, current_symbol, last_auto_trade_time, last_signal_record_time
    
    data = request.get_json() or {}
    new_symbol = data.get("symbol", "").strip().upper()
    
    if not new_symbol:
        return jsonify({"success": False, "error": "Symbol cannot be empty"}), 400
    
    if new_symbol == current_symbol:
        return jsonify({"success": True, "symbol": current_symbol, "message": "Same symbol"})

    current_symbol = new_symbol
    trader = LiveTrader(INITIAL_BALANCE)
    current_price = None
    last_action = ""
    last_auto_trade_time = 0
    last_signal_record_time = 0
    load_historical_data(trader, current_symbol, hours=12)
    save_state(trader)
    
    return jsonify({"success": True, "symbol": current_symbol, "message": f"Switched to {current_symbol}"})


@app.route("/api/price-history")
def price_history():
    global trader
    return jsonify({"history": trader.price_history[-500:]})


@app.route("/api/auto-trade", methods=["POST"])
def toggle_auto_trade():
    global auto_trade_enabled
    data = request.get_json() or {}
    auto_trade_enabled = data.get("enabled", not auto_trade_enabled)
    return jsonify({"success": True, "auto_trade_enabled": auto_trade_enabled})


@app.route("/api/backtest", methods=["GET"])
def backtest():
    days = request.args.get('days', default=30, type=int)
    strategy_key = request.args.get('strategy', default='all')
    try:
        ticker = yf.Ticker(current_symbol)
        data = ticker.history(period=f"{days}d", interval="1h")
        if data.empty:
            return jsonify({"error": "No data available"}), 404
        
        prices = data["Close"].tolist()
        
        if strategy_key == 'all':
            results = {
                "aggressive": backtest_strategy(prices, "aggressive"),
                "balanced": backtest_strategy(prices, "balanced"),
                "conservative": backtest_strategy(prices, "conservative"),
            }
            results["days"] = days
            results["price_range"] = f"${min(prices):.2f} - ${max(prices):.2f}"
            return jsonify(results)
        elif strategy_key in STRATEGIES:
            result = backtest_strategy(prices, strategy_key)
            result["days"] = days
            result["price_range"] = f"${min(prices):.2f} - ${max(prices):.2f}"
            return jsonify(result)
        else:
            return jsonify({"error": "Invalid strategy"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/strategies", methods=["GET"])
def get_strategies():
    return jsonify(STRATEGIES)


if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
