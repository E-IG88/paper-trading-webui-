import yfinance as yf
import pandas as pd
import numpy as np
import time
import sys
import json
import os
import threading
import termios
import tty
from datetime import datetime

# SETTINGS
SYMBOL = "CL=F"  # Crude Oil Futures (WTI)
INITIAL_BALANCE = 10000
SHORT_WINDOW = 10
LONG_WINDOW = 30


class PaperTrader:
    def __init__(self, balance):
        self.initial_balance = balance
        self.balance = balance
        self.position = 0
        self.trade_log = []

    def buy(self, price, day, reason=""):
        if self.position == 0:
            self.position = self.balance / price
            self.balance = 0
            tag = f" ({reason})" if reason else ""
            self.trade_log.append(f"  Day {day:3d}: BUY  at ${price:7.2f}{tag}")

    def sell(self, price, day, reason=""):
        if self.position > 0:
            self.balance = self.position * price
            self.position = 0
            tag = f" ({reason})" if reason else ""
            self.trade_log.append(f"  Day {day:3d}: SELL at ${price:7.2f}{tag}")

    def value(self, price):
        return self.balance + (self.position * price)

    def pnl(self, price):
        return self.value(price) - self.initial_balance

    def pnl_pct(self, price):
        return (self.pnl(price) / self.initial_balance) * 100


# ---------------------------------------------------------------------------
# LIVE DATA (existing SMA crossover backtest)
# ---------------------------------------------------------------------------

def fetch_data(symbol):
    data = yf.download(symbol, period="6mo", interval="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def apply_strategy(data):
    data["SMA_short"] = data["Close"].rolling(window=SHORT_WINDOW).mean()
    data["SMA_long"] = data["Close"].rolling(window=LONG_WINDOW).mean()
    return data


def run_backtest(data):
    trader = PaperTrader(INITIAL_BALANCE)
    for i in range(1, len(data)):
        row = data.iloc[i]
        prev_row = data.iloc[i - 1]
        if pd.isna(row["SMA_short"]) or pd.isna(row["SMA_long"]):
            continue
        if (row["SMA_short"] > row["SMA_long"] and
                prev_row["SMA_short"] <= prev_row["SMA_long"]):
            trader.buy(row["Close"], i)
        elif (row["SMA_short"] < row["SMA_long"] and
              prev_row["SMA_short"] >= prev_row["SMA_long"]):
            trader.sell(row["Close"], i)
    return trader, trader.value(data.iloc[-1]["Close"])


# ---------------------------------------------------------------------------
# SIMULATED CONFLICT SCENARIOS
# ---------------------------------------------------------------------------

def generate_scenario_prices(base_price, scenario):
    """Generate 90 trading days of synthetic prices for a conflict scenario."""
    np.random.seed(42)
    prices = [base_price]
    noise = lambda scale=0.8: np.random.normal(0, scale)

    if scenario == "hormuz_blockade":
        # Strait of Hormuz threat: sharp spike over ~10 days, partial pullback,
        # then second spike when talks fail, eventual plateau at elevated level.
        for day in range(1, 90):
            if day < 5:
                # Pre-event calm
                change = noise(0.3)
            elif day < 15:
                # Blockade threat -- panic buying, +2-5% daily
                change = prices[-1] * np.random.uniform(0.02, 0.05) + noise(0.5)
            elif day < 25:
                # Diplomacy attempts -- partial retrace, -0.5 to -2% daily
                change = prices[-1] * np.random.uniform(-0.02, -0.005) + noise(0.4)
            elif day < 35:
                # Talks collapse -- second spike, +1-3% daily
                change = prices[-1] * np.random.uniform(0.01, 0.03) + noise(0.5)
            elif day < 50:
                # Stalemate -- high volatility sideways
                change = noise(1.5)
            else:
                # Gradual normalization
                target = base_price * 1.15
                change = (target - prices[-1]) * 0.05 + noise(0.6)
            prices.append(max(prices[-1] + change, base_price * 0.7))

    elif scenario == "sanctions_escalation":
        # Progressive sanctions tighten Iranian supply. Slow grind higher
        # with periodic sharp moves on news announcements.
        news_days = {10, 25, 45, 60}  # Days when new sanctions announced
        for day in range(1, 90):
            if day in news_days:
                # Sanction announcement -- +3-6% jump
                change = prices[-1] * np.random.uniform(0.03, 0.06)
            else:
                # Underlying uptrend as supply tightens, ~+0.15% drift
                change = prices[-1] * 0.0015 + noise(0.4)
            prices.append(prices[-1] + change)

    elif scenario == "strike_then_deescalation":
        # Military strike causes overnight gap up, then slow fade over weeks
        # as both sides step back and oil routes remain open.
        for day in range(1, 90):
            if day == 1:
                # Strike overnight -- gap up 12-18%
                change = prices[-1] * np.random.uniform(0.12, 0.18)
            elif day < 5:
                # Continued panic -- +1-3%
                change = prices[-1] * np.random.uniform(0.01, 0.03) + noise(0.5)
            elif day < 10:
                # Peak fear, choppy
                change = noise(2.0)
            elif day < 40:
                # De-escalation confirmed -- slow bleed, -0.5 to -1.5% daily
                change = prices[-1] * np.random.uniform(-0.015, -0.005) + noise(0.5)
            elif day < 60:
                # Stabilization near slightly elevated level
                target = base_price * 1.08
                change = (target - prices[-1]) * 0.08 + noise(0.5)
            else:
                # Normal trading
                change = noise(0.5)
            prices.append(max(prices[-1] + change, base_price * 0.7))

    return prices


# ---------------------------------------------------------------------------
# CONFLICT TRADING STRATEGIES
# ---------------------------------------------------------------------------

def strategy_breakout_momentum(prices):
    """Buy when price breaks above 5-day high with a trailing stop at 5%.
    Good for catching the initial spike in escalation scenarios."""
    trader = PaperTrader(INITIAL_BALANCE)
    lookback = 5
    trail_pct = 0.05
    peak = 0

    for i in range(lookback, len(prices)):
        price = prices[i]
        recent_high = max(prices[i - lookback:i])

        if trader.position > 0:
            peak = max(peak, price)
            stop = peak * (1 - trail_pct)
            if price <= stop:
                trader.sell(price, i, "trailing stop hit")
                peak = 0
        else:
            if price > recent_high * 1.02:
                trader.buy(price, i, "breakout above 5-day high")
                peak = price

    return trader


def strategy_spike_fade(prices):
    """Sell (or avoid buying) after extreme moves, buy the dip on pullbacks.
    Profits from the overreaction and mean-reversion after initial panic."""
    trader = PaperTrader(INITIAL_BALANCE)
    lookback = 10

    for i in range(lookback, len(prices)):
        price = prices[i]
        avg = np.mean(prices[i - lookback:i])
        pct_from_avg = (price - avg) / avg

        if trader.position > 0:
            # Sell if price spikes >8% above recent average (overextended)
            if pct_from_avg > 0.08:
                trader.sell(price, i, "spike fade -- overextended")
        else:
            # Buy when price pulls back to within 2% of average after a spike
            if -0.02 <= pct_from_avg <= 0.02:
                recent_max = max(prices[max(0, i - 20):i])
                if recent_max > avg * 1.05:
                    trader.buy(price, i, "buying dip after spike")

    return trader


def strategy_volatility_regime(prices):
    """Detect when volatility regime shifts (conflict starts), go long early.
    Exit when volatility contracts (conflict calming down)."""
    trader = PaperTrader(INITIAL_BALANCE)
    short_vol_window = 5
    long_vol_window = 20

    for i in range(long_vol_window, len(prices)):
        price = prices[i]
        recent = prices[i - short_vol_window:i]
        baseline = prices[i - long_vol_window:i]
        short_vol = np.std(recent) / np.mean(recent)
        long_vol = np.std(baseline) / np.mean(baseline)

        if trader.position > 0:
            # Exit when short-term vol drops below long-term (calming down)
            if short_vol < long_vol * 0.6:
                trader.sell(price, i, "volatility contracting")
        else:
            # Enter when short-term vol spikes above long-term (conflict event)
            if short_vol > long_vol * 1.8 and price > prices[i - 1]:
                trader.buy(price, i, "volatility spike + uptrend")

    return trader


# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------

def print_scenario_results(name, description, prices, strategies):
    print(f"\n{'=' * 70}")
    print(f"SCENARIO: {name}")
    print(f"{'=' * 70}")
    print(f"{description}\n")
    print(f"  Start price: ${prices[0]:.2f}")
    print(f"  Peak price:  ${max(prices):.2f} (+{((max(prices)/prices[0])-1)*100:.1f}%)")
    print(f"  End price:   ${prices[-1]:.2f} ({((prices[-1]/prices[0])-1)*100:+.1f}%)")
    print(f"  Max drawdown from peak: {((min(prices[prices.index(max(prices)):])/max(prices))-1)*100:.1f}%")

    print(f"\n  {'Strategy':<28} {'Final Value':>12} {'P&L':>10} {'Return':>8} {'Trades':>7}")
    print(f"  {'-'*28} {'-'*12} {'-'*10} {'-'*8} {'-'*7}")

    for strat_name, strat_fn in strategies:
        trader = strat_fn(prices)
        final = trader.value(prices[-1])
        pnl = trader.pnl(prices[-1])
        pct = trader.pnl_pct(prices[-1])
        n_trades = len(trader.trade_log)
        print(f"  {strat_name:<28} ${final:>10,.2f} ${pnl:>8,.2f} {pct:>7.1f}% {n_trades:>6}")

    # Show detailed trade log for best strategy
    best_name, best_fn = max(strategies, key=lambda s: s[1](prices).value(prices[-1]))
    best_trader = best_fn(prices)
    print(f"\n  Best strategy: {best_name}")
    print(f"  Trade log:")
    for t in best_trader.trade_log:
        print(t)


# ---------------------------------------------------------------------------
# LIVE CONTINUOUS TRACKER
# ---------------------------------------------------------------------------

STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trader_state.json")


class KeyReader:
    """Non-blocking keyboard reader using a background thread."""

    def __init__(self):
        self._key = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._old_settings = None

    def start(self):
        if not sys.stdin.isatty():
            self._running = False
            return
        self._old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        self._thread.start()

    def stop(self):
        self._running = False
        if self._old_settings:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)

    def _read_loop(self):
        while self._running:
            try:
                ch = sys.stdin.read(1)
                if ch:
                    with self._lock:
                        self._key = ch.lower()
            except Exception:
                break

    def get_key(self):
        with self._lock:
            k = self._key
            self._key = None
            return k
POLL_INTERVAL = 0  # no delay -- poll as fast as yfinance responds


class LiveTrader:
    """Persistent paper trader that runs all three strategies simultaneously
    against live CL=F data and recommends actions."""

    def __init__(self, balance):
        self.initial_balance = balance
        self.balance = balance
        self.position = 0
        self.entry_price = 0
        self.peak_since_entry = 0
        self.trade_log = []
        self.price_history = []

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
        }

    @classmethod
    def from_dict(cls, d):
        t = cls(d["initial_balance"])
        t.balance = d["balance"]
        t.position = d["position"]
        t.entry_price = d["entry_price"]
        t.peak_since_entry = d["peak_since_entry"]
        t.trade_log = d["trade_log"]
        t.price_history = d["price_history"]
        return t


def save_state(trader):
    with open(STATE_FILE, "w") as f:
        json.dump(trader.to_dict(), f, indent=2)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return LiveTrader.from_dict(json.load(f))
    return LiveTrader(INITIAL_BALANCE)


def get_live_price(symbol):
    """Fetch the current price from yfinance. Backs off on rate limits."""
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
            return None, False, 30  # backoff 30 seconds
        return None, False, 5  # other errors, short retry


def evaluate_signals(trader, price):
    """Run all three strategy logics against current state and return signals."""
    signals = []
    prices = trader.price_history

    if len(prices) < 20:
        return signals

    # --- Signal 1: Breakout + Trailing Stop ---
    lookback = 5
    trail_pct = 0.05
    if len(prices) >= lookback:
        recent_high = max(prices[-lookback:])
        if trader.position > 0:
            trader.peak_since_entry = max(trader.peak_since_entry, price)
            stop = trader.peak_since_entry * (1 - trail_pct)
            if price <= stop:
                signals.append(("SELL", "Trailing stop hit (5% from peak "
                                f"${trader.peak_since_entry:.2f})", 3))
        else:
            if price > recent_high * 1.02:
                signals.append(("BUY", f"Breakout above 5-period high "
                                f"${recent_high:.2f}", 2))

    # --- Signal 2: Spike Fade (Mean Reversion) ---
    lookback_mr = 10
    if len(prices) >= lookback_mr:
        avg = np.mean(prices[-lookback_mr:])
        pct_from_avg = (price - avg) / avg
        if trader.position > 0:
            if pct_from_avg > 0.08:
                signals.append(("SELL", f"Overextended +{pct_from_avg*100:.1f}% "
                                f"above 10-period avg ${avg:.2f}", 3))
        else:
            if -0.02 <= pct_from_avg <= 0.02:
                recent_max = max(prices[-20:]) if len(prices) >= 20 else max(prices)
                if recent_max > avg * 1.05:
                    signals.append(("BUY", f"Dip buy: price near avg ${avg:.2f} "
                                    f"after spike to ${recent_max:.2f}", 2))

    # --- Signal 3: Volatility Regime ---
    if len(prices) >= 20:
        short_prices = prices[-5:]
        long_prices = prices[-20:]
        short_vol = np.std(short_prices) / np.mean(short_prices)
        long_vol = np.std(long_prices) / np.mean(long_prices)
        if trader.position > 0:
            if short_vol < long_vol * 0.6:
                signals.append(("SELL", "Volatility contracting -- "
                                "conflict calming", 2))
        else:
            if short_vol > long_vol * 1.8 and price > prices[-1]:
                signals.append(("BUY", "Volatility spike + uptrend -- "
                                "possible escalation", 2))

    # --- Signal 4: SMA Crossover (existing strategy, slower) ---
    if len(prices) >= LONG_WINDOW:
        sma_short = np.mean(prices[-SHORT_WINDOW:])
        sma_long = np.mean(prices[-LONG_WINDOW:])
        prev_prices = prices[:-1]
        if len(prev_prices) >= LONG_WINDOW:
            prev_sma_short = np.mean(prev_prices[-SHORT_WINDOW:])
            prev_sma_long = np.mean(prev_prices[-LONG_WINDOW:])
            if trader.position == 0:
                if sma_short > sma_long and prev_sma_short <= prev_sma_long:
                    signals.append(("BUY", f"SMA crossover: {SHORT_WINDOW}-period "
                                    f"(${sma_short:.2f}) crossed above "
                                    f"{LONG_WINDOW}-period (${sma_long:.2f})", 1))
            else:
                if sma_short < sma_long and prev_sma_short >= prev_sma_long:
                    signals.append(("SELL", f"SMA crossover: {SHORT_WINDOW}-period "
                                    f"(${sma_short:.2f}) crossed below "
                                    f"{LONG_WINDOW}-period (${sma_long:.2f})", 1))

    return signals


def print_dashboard(trader, price, market_open, signals, last_action=""):
    """Print a clean status dashboard."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = "OPEN" if market_open else "CLOSED"
    in_stock = trader.position > 0

    os.system("clear" if os.name != "nt" else "cls")

    print("=" * 62)
    print(f"  OIL PAPER TRADER -- CL=F (WTI Crude Futures)")
    print(f"  {now}  |  Market: {status}  |  Poll: {POLL_INTERVAL}s")
    print("=" * 62)

    # Holding status -- large and clear
    if in_stock:
        print(f"\n  >>> HOLDING: STOCK <<<")
        print(f"  {trader.position:.4f} contracts @ ${trader.entry_price:.2f}")
    else:
        print(f"\n  >>> HOLDING: CASH <<<")
        print(f"  ${trader.balance:,.2f} ready to deploy")

    # Price info
    print(f"\n  Current Price:   ${price:.2f}")
    if len(trader.price_history) >= 2:
        prev = trader.price_history[-2]
        chg = price - prev
        chg_pct = (chg / prev) * 100
        arrow = "+" if chg >= 0 else ""
        print(f"  Last Change:     {arrow}${chg:.2f} ({arrow}{chg_pct:.2f}%)")
    if len(trader.price_history) >= 20:
        h = trader.price_history[-20:]
        print(f"  20-period Range: ${min(h):.2f} -- ${max(h):.2f}")
        vol = np.std(h) / np.mean(h) * 100
        print(f"  Volatility:      {vol:.2f}%")

    # Portfolio
    print(f"\n  {'- Portfolio -':^40}")
    print(f"  Cash:            ${trader.balance:,.2f}")
    if in_stock:
        unrealized = (price - trader.entry_price) * trader.position
        pct = ((price / trader.entry_price) - 1) * 100
        print(f"  Stock Value:     ${trader.position * price:,.2f}")
        print(f"  Unrealized P&L:  ${unrealized:+,.2f} ({pct:+.1f}%)")
        stop = trader.peak_since_entry * 0.95
        print(f"  Trailing Stop:   ${stop:.2f} (peak: ${trader.peak_since_entry:.2f})")
    total = trader.value(price)
    total_pnl = total - trader.initial_balance
    total_pct = (total_pnl / trader.initial_balance) * 100
    print(f"  Total Value:     ${total:,.2f}")
    print(f"  Total P&L:       ${total_pnl:+,.2f} ({total_pct:+.1f}%)")

    # Signals
    print(f"\n  {'- Signals -':^40}")
    if signals:
        for action, reason, strength in signals:
            bar = "*" * strength
            print(f"  [{bar:<3}] {action}: {reason}")
    else:
        print(f"  No signals. Watching...")

    # Last manual action feedback
    if last_action:
        print(f"\n  >> {last_action}")

    # Recent trades
    if trader.trade_log:
        print(f"\n  {'- Recent Trades -':^40}")
        for t in trader.trade_log[-5:]:
            print(f"  {t}")

    # Price sparkline (last 30 data points)
    if len(trader.price_history) >= 5:
        spark_data = trader.price_history[-30:]
        lo, hi = min(spark_data), max(spark_data)
        if hi > lo:
            blocks = " _.,:-=!#"
            spark = ""
            for p in spark_data:
                idx = int((p - lo) / (hi - lo) * (len(blocks) - 1))
                spark += blocks[idx]
            print(f"\n  Price trend: [{spark}]")
            print(f"               ${lo:.2f}{' ' * (len(spark) - 12)}${hi:.2f}")

    print(f"\n  Data points: {len(trader.price_history)}")
    print(f"  State: {os.path.basename(STATE_FILE)}")
    print(f"\n  [B] Buy  [S] Sell  [Q] Quit")


def run_live(symbol):
    """Continuously track CL=F and paper trade."""
    trader = load_state()
    keys = KeyReader()
    keys.start()

    print(f"Starting live tracker for {symbol}...")
    if trader.trade_log:
        print(f"Resuming with {len(trader.trade_log)} previous trades, "
              f"{len(trader.price_history)} data points.")
    print(f"Polling every {POLL_INTERVAL}s. Press [B]uy [S]ell [Q]uit\n")

    last_price = None
    last_action = ""

    try:
        while True:
            price, market_open, backoff = get_live_price(symbol)

            if price is None:
                if backoff > 0:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                          f"Rate limited. Waiting {backoff}s...")
                    time.sleep(backoff)
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                          f"Could not fetch price. Retrying...")
                    time.sleep(POLL_INTERVAL or 1)
                continue

            # Only record if price actually changed
            if price != last_price:
                trader.price_history.append(price)
                last_price = price

            # Update peak for trailing stop
            if trader.position > 0:
                trader.peak_since_entry = max(trader.peak_since_entry, price)

            # Check for manual key input
            key = keys.get_key()
            last_action = ""
            manual_trade = False
            if key == "b":
                result = trader.buy(price, "MANUAL")
                if result:
                    last_action = result
                    manual_trade = True
                else:
                    last_action = "Already holding stock -- sell first"
            elif key == "s":
                result = trader.sell(price, "MANUAL")
                if result:
                    last_action = result
                    manual_trade = True
                else:
                    last_action = "No position to sell -- buy first"
            elif key == "q":
                break

            # Evaluate strategy signals
            signals = evaluate_signals(trader, price)

            # Auto-execute trades when signals agree
            # Skip auto-trade if a manual trade happened this tick
            if not manual_trade:
                buy_signals = [s for s in signals if s[0] == "BUY"]
                sell_signals = [s for s in signals if s[0] == "SELL"]

                total_buy_strength = sum(s[2] for s in buy_signals)
                total_sell_strength = sum(s[2] for s in sell_signals)

                if sell_signals and total_sell_strength >= 2:
                    reasons = " + ".join(s[1].split("--")[0].strip() for s in sell_signals)
                    trader.sell(price, reasons)
                elif buy_signals and total_buy_strength >= 2 and not sell_signals:
                    reasons = " + ".join(s[1].split("--")[0].strip() for s in buy_signals)
                    trader.buy(price, reasons)

            # Display
            print_dashboard(trader, price, market_open, signals, last_action)

            # Save state after each tick
            save_state(trader)

            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        pass
    finally:
        keys.stop()
        print(f"\n\nStopping tracker.")
        save_state(trader)
        final = trader.value(last_price) if last_price else trader.balance
        print(f"Final value: ${final:,.2f}  "
              f"P&L: ${final - trader.initial_balance:+,.2f}")
        print(f"State saved. Run again to resume.\n")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main_backtest():
    """Run the backtest + conflict simulations (original behavior)."""
    print("=" * 70)
    print("LIVE BACKTEST: SMA Crossover on Real WTI Data (6 months)")
    print("=" * 70)

    data = fetch_data(SYMBOL)
    data = apply_strategy(data)
    trader, final_value = run_backtest(data)

    print(f"\n  Period: {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    print(f"  Start: ${data.iloc[0]['Close']:.2f}  End: ${data.iloc[-1]['Close']:.2f}")
    print(f"\n  Trade Log:")
    for trade in trader.trade_log:
        print(trade)
    print(f"\n  Final Portfolio Value: ${final_value:,.2f}")
    print(f"  P&L: ${final_value - INITIAL_BALANCE:,.2f} ({((final_value/INITIAL_BALANCE)-1)*100:.1f}%)")

    base_price = float(data.iloc[-1]["Close"])

    scenarios = [
        (
            "Strait of Hormuz Blockade Threat",
            "Iran threatens to close the Strait of Hormuz. Initial panic spike,\n"
            "  partial retrace on diplomacy, second spike when talks collapse,\n"
            "  then gradual normalization. ~20% of global oil transits the strait.",
            "hormuz_blockade",
        ),
        (
            "Sanctions Escalation",
            "US progressively tightens sanctions on Iranian oil exports.\n"
            "  Slow grind higher with sharp jumps on each announcement.\n"
            "  Supply gradually leaves the market over weeks.",
            "sanctions_escalation",
        ),
        (
            "Military Strike then De-escalation",
            "Targeted military strike causes overnight gap up of 12-18%.\n"
            "  Continued panic for a few days, then both sides step back.\n"
            "  Prices slowly retrace as supply routes remain open.",
            "strike_then_deescalation",
        ),
    ]

    strategies = [
        ("Breakout + Trailing Stop", strategy_breakout_momentum),
        ("Spike Fade (Mean Revert)", strategy_spike_fade),
        ("Volatility Regime Switch", strategy_volatility_regime),
    ]

    print(f"\n\nSimulations use today's WTI close (${base_price:.2f}) as starting price.")
    print("Each scenario runs 90 trading days forward.")

    for name, desc, key in scenarios:
        prices = generate_scenario_prices(base_price, key)
        print_scenario_results(name, desc, prices, strategies)

    print(f"\n\n{'=' * 70}")
    print("STRATEGY GUIDE")
    print("=" * 70)
    print("""
  Hormuz / supply shock:
    -> Breakout + Trailing Stop works best. Catches the initial spike
       and the trailing stop locks in gains before the retrace.

  Sanctions (slow grind):
    -> Volatility Regime Switch or simple trend-following. The gradual
       move rewards being in the market early and staying in.

  Strike then de-escalation:
    -> Spike Fade profits from the overreaction. Buy the initial panic,
       sell the overextension, then buy the dip on the retrace.

  General rules for conflict-driven oil trading:
    1. Move fast -- the biggest gains happen in the first 48-72 hours
    2. Use trailing stops -- conflict prices are inherently unstable
    3. Watch for mean reversion -- most geopolitical spikes retrace 40-60%
    4. Size positions smaller -- volatility is 2-3x normal
    5. Monitor Strait of Hormuz tanker traffic as a leading indicator
""")


def parse_interval(s):
    """Parse interval string like '5s', '500ms', '2m' into seconds."""
    s = s.strip().lower()
    if s.endswith("ms"):
        return float(s[:-2]) / 1000
    elif s.endswith("s"):
        return float(s[:-1])
    elif s.endswith("m"):
        return float(s[:-1]) * 60
    else:
        return float(s)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Oil Paper Trader (CL=F)")
    parser.add_argument("--backtest", action="store_true",
                        help="Run backtest + conflict simulations")
    parser.add_argument("--reset", action="store_true",
                        help="Clear saved state")
    parser.add_argument("--interval", type=str, default="0",
                        help="Poll interval (e.g. 10s, 500ms, 2m, 0 for max speed)")
    args = parser.parse_args()

    if args.backtest:
        main_backtest()
    elif args.reset:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
            print("State reset. Starting fresh on next run.")
        else:
            print("No state file found.")
    else:
        global POLL_INTERVAL
        POLL_INTERVAL = parse_interval(args.interval)
        run_live(SYMBOL)


if __name__ == "__main__":
    main()
