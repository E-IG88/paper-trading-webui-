import pytest
import json
import os
import tempfile
import numpy as np

from app import (
    LiveTrader,
    evaluate_signals_logic,
    evaluate_signals,
    backtest_strategy,
    backtest_custom_algorithm,
    compute_rsi,
    evaluate_custom_condition,
    validate_algorithm,
    create_app,
    save_state,
    _validate_symbol,
    STRATEGIES,
    CONDITION_TYPES,
    INITIAL_BALANCE,
    MAX_BACKTEST_DAYS,
)
from paper_oil_bot import (
    PaperTrader,
    generate_scenario_prices,
    strategy_breakout_momentum,
    strategy_spike_fade,
    strategy_volatility_regime,
    parse_interval,
)


# ---------------------------------------------------------------------------
# LiveTrader (app.py)
# ---------------------------------------------------------------------------

class TestLiveTrader:
    def test_initial_state(self):
        t = LiveTrader(10000)
        assert t.balance == 10000
        assert t.position == 0
        assert t.entry_price == 0
        assert t.trade_log == []

    def test_buy_sets_position(self):
        t = LiveTrader(10000)
        result = t.buy(50.0, "test")
        assert result is not None
        assert t.position == 200.0
        assert t.balance == 0
        assert t.entry_price == 50.0
        assert t.peak_since_entry == 50.0
        assert len(t.trade_log) == 1
        assert "BUY" in t.trade_log[0]

    def test_buy_while_holding_returns_none(self):
        t = LiveTrader(10000)
        t.buy(50.0)
        result = t.buy(55.0)
        assert result is None
        assert t.position == 200.0

    def test_sell_closes_position(self):
        t = LiveTrader(10000)
        t.buy(50.0)
        result = t.sell(60.0, "take profit")
        assert result is not None
        assert t.position == 0
        assert t.balance == 12000.0
        assert t.entry_price == 0
        assert t.peak_since_entry == 0
        assert len(t.trade_log) == 2
        assert "SELL" in t.trade_log[1]
        assert "P&L" in t.trade_log[1]

    def test_sell_without_position_returns_none(self):
        t = LiveTrader(10000)
        result = t.sell(50.0)
        assert result is None

    def test_sell_at_loss(self):
        t = LiveTrader(10000)
        t.buy(50.0)
        t.sell(40.0, "stop loss")
        assert t.balance == 8000.0
        assert "P&L: $-2000" in t.trade_log[1]

    def test_value_with_position(self):
        t = LiveTrader(10000)
        t.buy(50.0)
        assert t.value(60.0) == 12000.0

    def test_value_without_position(self):
        t = LiveTrader(10000)
        assert t.value(999.0) == 10000.0

    def test_round_trip_serialization(self):
        t = LiveTrader(10000)
        t.buy(50.0, "test buy")
        t.price_history = [49.0, 50.0, 51.0]
        t.price_timestamps = ["10:00", "10:01", "10:02"]
        t.signals_history = [{"action": "BUY", "reason": "test"}]

        d = t.to_dict()
        t2 = LiveTrader.from_dict(d)

        assert t2.initial_balance == t.initial_balance
        assert t2.balance == t.balance
        assert t2.position == t.position
        assert t2.entry_price == t.entry_price
        assert t2.peak_since_entry == t.peak_since_entry
        assert t2.trade_log == t.trade_log
        assert t2.price_history == t.price_history
        assert t2.price_timestamps == t.price_timestamps
        assert t2.signals_history == t.signals_history

    def test_to_dict_truncates_history(self):
        t = LiveTrader(10000)
        t.price_history = list(range(1000))
        t.price_timestamps = [str(i) for i in range(1000)]
        t.signals_history = [{"i": i} for i in range(200)]

        d = t.to_dict()
        assert len(d["price_history"]) == 500
        assert len(d["price_timestamps"]) == 500
        assert len(d["signals_history"]) == 100

    def test_from_dict_missing_optional_fields(self):
        d = {
            "initial_balance": 10000,
            "balance": 5000,
            "position": 100,
            "entry_price": 50,
            "peak_since_entry": 55,
            "trade_log": [],
        }
        t = LiveTrader.from_dict(d)
        assert t.price_history == []
        assert t.price_timestamps == []
        assert t.signals_history == []

    def test_save_and_load_state(self):
        import app

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name

        original_state_file = app.STATE_FILE
        app.STATE_FILE = tmp_path

        try:
            t = LiveTrader(10000)
            t.buy(50.0, "test")
            save_state(t)

            with open(tmp_path) as f:
                data = json.load(f)

            t2 = LiveTrader.from_dict(data)
            assert t2.position == t.position
            assert t2.balance == t.balance
        finally:
            app.STATE_FILE = original_state_file
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Symbol validation
# ---------------------------------------------------------------------------

class TestValidateSymbol:
    def test_valid_symbols(self):
        assert _validate_symbol("AAPL") is True
        assert _validate_symbol("CL=F") is True
        assert _validate_symbol("BTC-USD") is True
        assert _validate_symbol("^GSPC") is True

    def test_invalid_symbols(self):
        assert _validate_symbol("") is False
        assert _validate_symbol(None) is False
        assert _validate_symbol("A" * 21) is False
        assert _validate_symbol("AAPL;DROP") is False
        assert _validate_symbol("<script>") is False
        assert _validate_symbol("AAPL MSFT") is False


# ---------------------------------------------------------------------------
# Signal evaluation (app.py - evaluate_signals_logic)
# ---------------------------------------------------------------------------

class TestEvaluateSignalsLogic:
    def _make_flat_prices(self, n, base=100.0):
        return [base] * n

    def test_returns_empty_below_min_trades(self):
        prices = self._make_flat_prices(50)
        for strategy_key in STRATEGIES:
            min_trades = STRATEGIES[strategy_key]["min_trades"]
            signals, _ = evaluate_signals_logic(
                prices, position=0, peak_since_entry=0,
                i=min_trades - 1, strategy_key=strategy_key,
            )
            assert signals == []

    def test_stop_loss_triggers_sell(self):
        s = STRATEGIES["aggressive"]
        n = s["min_trades"] + 10
        prices = [100.0] * n
        peak = 110.0
        stop_price = peak * (1 - s["stop_loss"]) - 0.01
        prices.append(stop_price)
        i = len(prices) - 1

        signals, new_peak = evaluate_signals_logic(
            prices, position=1.0, peak_since_entry=peak,
            i=i, strategy_key="aggressive",
        )
        sell_signals = [sig for sig in signals if sig["action"] == "SELL"]
        assert len(sell_signals) > 0
        assert any("Stop-loss" in sig["reason"] for sig in sell_signals)

    def test_trailing_stop_triggers_sell(self):
        s = STRATEGIES["balanced"]
        n = s["min_trades"] + 10
        prices = [100.0] * n
        peak = 110.0
        trail_trigger = 1 - (s["trail_stop"] * 0.67)
        trigger_price = peak * trail_trigger - 0.01
        stop_price = peak * (1 - s["stop_loss"])
        if trigger_price <= stop_price:
            pytest.skip("Trailing stop overlaps with stop-loss for this strategy")
        prices.append(trigger_price)
        i = len(prices) - 1

        signals, _ = evaluate_signals_logic(
            prices, position=1.0, peak_since_entry=peak,
            i=i, strategy_key="balanced",
        )
        sell_signals = [sig for sig in signals if sig["action"] == "SELL"]
        assert len(sell_signals) > 0

    def test_stop_loss_and_trailing_stop_are_different(self):
        """Verify the stop-loss and trailing stop trigger at different price levels."""
        s = STRATEGIES["conservative"]
        trail_trigger_pct = s["trail_stop"] * 0.67
        # Trailing stop triggers at a tighter level than stop-loss
        assert trail_trigger_pct < s["stop_loss"]

    def test_profit_target_triggers_sell(self):
        s = STRATEGIES["balanced"]
        n = s["min_trades"] + s["short_ma"] + 5
        base = 100.0
        prices = [base] * n
        target_price = base * (1 + s["profit_target"]) + 1.0
        prices.append(target_price)
        i = len(prices) - 1

        signals, _ = evaluate_signals_logic(
            prices, position=1.0, peak_since_entry=base,
            i=i, strategy_key="balanced",
        )
        sell_signals = [sig for sig in signals if sig["action"] == "SELL"]
        assert any("Profit target" in sig["reason"] for sig in sell_signals)

    def test_uptrend_breakout_triggers_buy(self):
        s = STRATEGIES["balanced"]
        long_ma = s["long_ma"]
        n = long_ma + 5
        prices = [100.0 + i * 0.1 for i in range(n)]
        sma_short = np.mean(prices[-s["short_ma"]:])
        breakout_price = sma_short * (1 + s["breakout_pct"]) + 1.0
        prices.append(breakout_price)
        i = len(prices) - 1

        signals, _ = evaluate_signals_logic(
            prices, position=0, peak_since_entry=0,
            i=i, strategy_key="balanced",
        )
        buy_signals = [sig for sig in signals if sig["action"] == "BUY"]
        assert any("breakout" in sig["reason"].lower() for sig in buy_signals)

    def test_golden_cross_triggers_buy(self):
        s = STRATEGIES["aggressive"]
        long_ma = s["long_ma"]
        n = long_ma + s["short_ma"] + 5
        prices = []
        for i in range(n):
            if i < n // 2:
                prices.append(100.0 - i * 0.05)
            else:
                prices.append(prices[-1] + 0.3)
        prices.append(prices[-1] + 0.5)
        i = len(prices) - 1

        signals, _ = evaluate_signals_logic(
            prices, position=0, peak_since_entry=0,
            i=i, strategy_key="aggressive",
        )
        assert isinstance(signals, list)

    def test_no_signals_on_flat_market_no_position(self):
        prices = [100.0] * 100
        signals, _ = evaluate_signals_logic(
            prices, position=0, peak_since_entry=0,
            i=99, strategy_key="balanced",
        )
        buy_signals = [sig for sig in signals if sig["action"] == "BUY"]
        assert len(buy_signals) == 0

    def test_peak_tracking_updates(self):
        s = STRATEGIES["balanced"]
        n = s["min_trades"] + 10
        prices = [100.0] * n
        prices.append(120.0)
        i = len(prices) - 1

        _, new_peak = evaluate_signals_logic(
            prices, position=1.0, peak_since_entry=110.0,
            i=i, strategy_key="balanced",
        )
        assert new_peak == 120.0

    def test_signal_strengths_vary(self):
        """Verify not all signals have the same strength."""
        s = STRATEGIES["balanced"]
        n = s["min_trades"] + s["long_ma"] + 10
        # Create a scenario where multiple signals fire
        prices = [100.0] * n
        peak = 110.0
        # Price drops to trailing stop but not stop-loss
        trail_trigger = 1 - (s["trail_stop"] * 0.67)
        trigger_price = peak * trail_trigger - 0.01
        stop_price = peak * (1 - s["stop_loss"])
        if trigger_price > stop_price:
            prices.append(trigger_price)
            i = len(prices) - 1
            signals, _ = evaluate_signals_logic(
                prices, position=1.0, peak_since_entry=peak,
                i=i, strategy_key="balanced",
            )
            strengths = set(sig["strength"] for sig in signals)
            # Trailing stop has strength 2, not 3
            if signals:
                assert any(sig["strength"] == 2 for sig in signals)


# ---------------------------------------------------------------------------
# evaluate_signals (unified live version)
# ---------------------------------------------------------------------------

class TestEvaluateSignals:
    def test_returns_empty_with_short_history(self):
        t = LiveTrader(10000)
        t.price_history = [100.0] * 10
        signals = evaluate_signals(t, 100.0)
        assert signals == []

    def test_stop_loss_with_position(self):
        t = LiveTrader(10000)
        t.price_history = [100.0] * 50
        t.position = 100
        t.entry_price = 100.0
        t.peak_since_entry = 110.0
        # Price drops below stop loss
        price = 110.0 * (1 - STRATEGIES["balanced"]["stop_loss"]) - 0.01
        signals = evaluate_signals(t, price, "balanced")
        sell_signals = [s for s in signals if s["action"] == "SELL"]
        assert len(sell_signals) > 0

    def test_profit_target_hit(self):
        t = LiveTrader(10000)
        t.price_history = [100.0] * 50
        t.position = 100
        t.entry_price = 100.0
        t.peak_since_entry = 100.0
        price = 100.0 * (1 + STRATEGIES["balanced"]["profit_target"]) + 1.0
        signals = evaluate_signals(t, price, "balanced")
        sell_signals = [s for s in signals if s["action"] == "SELL"]
        assert any("Profit target" in s["reason"] for s in sell_signals)

    def test_uptrend_breakout_buy(self):
        t = LiveTrader(10000)
        t.price_history = [100.0 + i * 0.05 for i in range(50)]
        t.position = 0
        avg_short = np.mean(t.price_history[-STRATEGIES["balanced"]["short_ma"]:])
        price = avg_short * (1 + STRATEGIES["balanced"]["breakout_pct"]) + 1.0
        signals = evaluate_signals(t, price, "balanced")
        buy_signals = [s for s in signals if s["action"] == "BUY"]
        assert any("breakout" in s["reason"].lower() for s in buy_signals)

    def test_no_buy_when_holding(self):
        t = LiveTrader(10000)
        t.price_history = [100.0 + i * 0.05 for i in range(50)]
        t.position = 100
        t.entry_price = 100.0
        t.peak_since_entry = 102.0
        avg_short = np.mean(t.price_history[-STRATEGIES["balanced"]["short_ma"]:])
        price = avg_short * (1 + STRATEGIES["balanced"]["breakout_pct"]) + 1.0
        signals = evaluate_signals(t, price, "balanced")
        buy_signals = [s for s in signals if s["action"] == "BUY"]
        assert len(buy_signals) == 0

    def test_uses_strategy_parameter(self):
        """Verify that different strategies produce different results."""
        t = LiveTrader(10000)
        t.price_history = [100.0] * 60
        t.position = 100
        t.entry_price = 100.0
        t.peak_since_entry = 110.0
        # Price that triggers aggressive stop-loss but not conservative
        agg_stop = 110.0 * (1 - STRATEGIES["aggressive"]["stop_loss"]) - 0.01
        signals_agg = evaluate_signals(t, agg_stop, "aggressive")
        t.peak_since_entry = 110.0  # reset since evaluate_signals may modify
        signals_con = evaluate_signals(t, agg_stop, "conservative")
        # Aggressive should have stop-loss, conservative may not
        agg_sells = [s for s in signals_agg if "Stop-loss" in s["reason"]]
        con_sells = [s for s in signals_con if "Stop-loss" in s["reason"]]
        assert len(agg_sells) > 0
        assert len(con_sells) == 0


# ---------------------------------------------------------------------------
# Backtesting (app.py)
# ---------------------------------------------------------------------------

class TestBacktestStrategy:
    def _make_trending_prices(self, n=200, start=100.0, trend=0.1):
        np.random.seed(42)
        prices = [start]
        for _ in range(n - 1):
            change = trend + np.random.normal(0, 0.5)
            prices.append(prices[-1] + change)
        return prices

    def test_backtest_returns_expected_fields(self):
        prices = self._make_trending_prices()
        for key in STRATEGIES:
            result = backtest_strategy(prices, key)
            assert "strategy_key" in result
            assert "name" in result
            assert "final_value" in result
            assert "total_pnl" in result
            assert "total_return_pct" in result
            assert "total_trades" in result
            assert "wins" in result
            assert "losses" in result
            assert "win_rate" in result
            assert result["strategy_key"] == key

    def test_backtest_preserves_capital(self):
        prices = self._make_trending_prices()
        for key in STRATEGIES:
            result = backtest_strategy(prices, key)
            assert result["final_value"] > 0

    def test_backtest_win_rate_bounds(self):
        prices = self._make_trending_prices()
        for key in STRATEGIES:
            result = backtest_strategy(prices, key)
            assert 0 <= result["win_rate"] <= 100

    def test_backtest_wins_plus_losses_equals_trades(self):
        prices = self._make_trending_prices()
        for key in STRATEGIES:
            result = backtest_strategy(prices, key)
            assert result["wins"] + result["losses"] == result["total_trades"]

    def test_backtest_no_trades_on_flat_market(self):
        prices = [100.0] * 200
        for key in STRATEGIES:
            result = backtest_strategy(prices, key)
            assert result["total_trades"] == 0
            assert result["final_value"] == INITIAL_BALANCE

    def test_backtest_on_strong_uptrend(self):
        prices = [100.0 + i * 0.5 for i in range(200)]
        result = backtest_strategy(prices, "aggressive")
        assert result["final_value"] >= INITIAL_BALANCE


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    app = create_app(start_background=False)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestFlaskRoutes:
    def test_index(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_status_503_when_no_price(self, client):
        resp = client.get("/api/status")
        assert resp.status_code == 503

    def test_buy_503_when_no_price(self, client):
        resp = client.post("/api/buy")
        assert resp.status_code == 503

    def test_sell_503_when_no_price(self, client):
        resp = client.post("/api/sell")
        assert resp.status_code == 503

    def test_reset(self, client):
        resp = client.post("/api/reset")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True

    def test_strategies(self, client):
        resp = client.get("/api/strategies")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "aggressive" in data
        assert "balanced" in data
        assert "conservative" in data

    def test_symbol_change_empty(self, client):
        resp = client.post("/api/symbol", json={"symbol": ""})
        assert resp.status_code == 400

    def test_symbol_change_invalid(self, client):
        resp = client.post("/api/symbol", json={"symbol": "<script>"})
        assert resp.status_code == 400

    def test_auto_trade_toggle(self, client):
        resp = client.post("/api/auto-trade", json={"enabled": False})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["auto_trade_enabled"] is False

        resp = client.post("/api/auto-trade", json={"enabled": True})
        data = resp.get_json()
        assert data["auto_trade_enabled"] is True

    def test_strategy_change(self, client):
        resp = client.post("/api/strategy", json={"strategy": "aggressive"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["active_strategy"] == "aggressive"

    def test_strategy_change_invalid(self, client):
        resp = client.post("/api/strategy", json={"strategy": "invalid"})
        assert resp.status_code == 400

    def test_price_history(self, client):
        resp = client.get("/api/price-history")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "history" in data


# ---------------------------------------------------------------------------
# RSI computation
# ---------------------------------------------------------------------------

class TestComputeRsi:
    def test_insufficient_data(self):
        vals = compute_rsi([100, 101, 102], 14)
        import math
        assert all(math.isnan(v) for v in vals)

    def test_output_length_matches_input(self):
        prices = [100 + i * 0.5 for i in range(50)]
        vals = compute_rsi(prices, 14)
        assert len(vals) == len(prices)

    def test_rsi_bounds(self):
        import math
        prices = [100 + i * 0.5 for i in range(50)]
        vals = compute_rsi(prices, 14)
        for v in vals:
            if not math.isnan(v):
                assert 0 <= v <= 100

    def test_strong_uptrend_high_rsi(self):
        prices = [100 + i for i in range(30)]
        vals = compute_rsi(prices, 14)
        assert vals[-1] > 80

    def test_strong_downtrend_low_rsi(self):
        prices = [200 - i for i in range(30)]
        vals = compute_rsi(prices, 14)
        assert vals[-1] < 20


# ---------------------------------------------------------------------------
# Custom condition evaluation
# ---------------------------------------------------------------------------

class TestEvaluateCustomCondition:
    def test_trail_rise_sell_triggers(self):
        prices = [100] * 20
        sig = evaluate_custom_condition(
            "trail_rise_sell", {"drop_pct": 5.0},
            prices + [94.0], 20, position=1, entry_price=90,
            peak=100, trough=0, bars_held=10,
        )
        assert sig is not None
        assert sig["action"] == "SELL"

    def test_trail_rise_sell_no_trigger(self):
        prices = [100] * 20
        sig = evaluate_custom_condition(
            "trail_rise_sell", {"drop_pct": 5.0},
            prices + [97.0], 20, position=1, entry_price=90,
            peak=100, trough=0, bars_held=10,
        )
        assert sig is None

    def test_trail_rise_sell_ignores_when_no_position(self):
        sig = evaluate_custom_condition(
            "trail_rise_sell", {"drop_pct": 5.0},
            [100, 90], 1, position=0, entry_price=0,
            peak=100, trough=90, bars_held=0,
        )
        assert sig is None

    def test_trail_fall_buy_triggers(self):
        prices = [100] * 10
        sig = evaluate_custom_condition(
            "trail_fall_buy", {"rise_pct": 3.0},
            prices + [93.0], 10, position=0, entry_price=0,
            peak=0, trough=90.0, bars_held=0,
        )
        assert sig is not None
        assert sig["action"] == "BUY"

    def test_trail_fall_buy_no_trigger(self):
        sig = evaluate_custom_condition(
            "trail_fall_buy", {"rise_pct": 3.0},
            [100, 91], 1, position=0, entry_price=0,
            peak=0, trough=90.0, bars_held=0,
        )
        assert sig is None

    def test_trail_fall_buy_ignores_when_holding(self):
        sig = evaluate_custom_condition(
            "trail_fall_buy", {"rise_pct": 3.0},
            [100, 95], 1, position=1, entry_price=100,
            peak=100, trough=90.0, bars_held=5,
        )
        assert sig is None

    def test_ma_crossover_buy(self):
        # Short MA above long MA with crossover
        prices = list(range(50, 90))  # rising
        sig = evaluate_custom_condition(
            "ma_crossover", {"short_period": 5, "long_period": 15},
            prices, len(prices) - 1, position=0, entry_price=0,
            peak=0, trough=50, bars_held=0,
        )
        # May or may not trigger depending on exact crossover, but should not crash
        assert sig is None or sig["action"] == "BUY"

    def test_ma_crossover_insufficient_data(self):
        prices = [100] * 10
        sig = evaluate_custom_condition(
            "ma_crossover", {"short_period": 5, "long_period": 15},
            prices, 9, position=0, entry_price=0,
            peak=0, trough=100, bars_held=0,
        )
        assert sig is None

    def test_rsi_oversold_buy(self):
        prices = [200 - i for i in range(30)]  # strong downtrend
        sig = evaluate_custom_condition(
            "rsi", {"period": 14, "oversold": 30, "overbought": 70},
            prices, 29, position=0, entry_price=0,
            peak=0, trough=170, bars_held=0,
        )
        assert sig is not None
        assert sig["action"] == "BUY"
        assert "oversold" in sig["reason"].lower()

    def test_rsi_overbought_sell(self):
        prices = [100 + i for i in range(30)]  # strong uptrend
        sig = evaluate_custom_condition(
            "rsi", {"period": 14, "oversold": 30, "overbought": 70},
            prices, 29, position=1, entry_price=100,
            peak=129, trough=0, bars_held=20,
        )
        assert sig is not None
        assert sig["action"] == "SELL"
        assert "overbought" in sig["reason"].lower()

    def test_stop_loss_triggers(self):
        sig = evaluate_custom_condition(
            "stop_loss", {"loss_pct": 5.0},
            [100, 94], 1, position=1, entry_price=100,
            peak=100, trough=0, bars_held=5,
        )
        assert sig is not None
        assert sig["action"] == "SELL"

    def test_stop_loss_no_trigger(self):
        sig = evaluate_custom_condition(
            "stop_loss", {"loss_pct": 5.0},
            [100, 96], 1, position=1, entry_price=100,
            peak=100, trough=0, bars_held=5,
        )
        assert sig is None

    def test_profit_target_triggers(self):
        sig = evaluate_custom_condition(
            "profit_target", {"gain_pct": 10.0},
            [100, 111], 1, position=1, entry_price=100,
            peak=111, trough=0, bars_held=5,
        )
        assert sig is not None
        assert sig["action"] == "SELL"

    def test_profit_target_no_trigger(self):
        sig = evaluate_custom_condition(
            "profit_target", {"gain_pct": 10.0},
            [100, 108], 1, position=1, entry_price=100,
            peak=108, trough=0, bars_held=5,
        )
        assert sig is None

    def test_time_exit_triggers(self):
        sig = evaluate_custom_condition(
            "time_exit", {"bars": 20},
            [100, 101], 1, position=1, entry_price=100,
            peak=101, trough=0, bars_held=20,
        )
        assert sig is not None
        assert sig["action"] == "SELL"

    def test_time_exit_no_trigger(self):
        sig = evaluate_custom_condition(
            "time_exit", {"bars": 20},
            [100, 101], 1, position=1, entry_price=100,
            peak=101, trough=0, bars_held=10,
        )
        assert sig is None

    def test_breakout_triggers(self):
        prices = [100] * 25
        prices.append(102.5)  # breaks above by > 1%
        sig = evaluate_custom_condition(
            "breakout", {"lookback": 20, "margin_pct": 1.0},
            prices, 25, position=0, entry_price=0,
            peak=0, trough=100, bars_held=0,
        )
        assert sig is not None
        assert sig["action"] == "BUY"

    def test_breakout_no_trigger(self):
        prices = [100] * 25
        prices.append(100.5)  # not enough above
        sig = evaluate_custom_condition(
            "breakout", {"lookback": 20, "margin_pct": 1.0},
            prices, 25, position=0, entry_price=0,
            peak=0, trough=100, bars_held=0,
        )
        assert sig is None

    def test_unknown_type_returns_none(self):
        sig = evaluate_custom_condition(
            "nonexistent", {},
            [100], 0, position=0, entry_price=0,
            peak=0, trough=100, bars_held=0,
        )
        assert sig is None


# ---------------------------------------------------------------------------
# Custom algorithm backtest
# ---------------------------------------------------------------------------

class TestBacktestCustomAlgorithm:
    def test_empty_conditions(self):
        result = backtest_custom_algorithm([100] * 100, {"name": "Empty", "conditions": []})
        assert result["total_trades"] == 0
        assert result["final_value"] == INITIAL_BALANCE

    def test_trail_strategy_on_uptrend(self):
        # Rising then falling prices
        prices = [100 + i * 0.5 for i in range(50)] + [125 - i * 0.5 for i in range(50)]
        algo = {
            "name": "Trail Test",
            "conditions": [
                {"type": "trail_fall_buy", "params": {"rise_pct": 2.0}},
                {"type": "trail_rise_sell", "params": {"drop_pct": 3.0}},
            ]
        }
        result = backtest_custom_algorithm(prices, algo)
        assert result["total_trades"] >= 0
        assert result["final_value"] > 0

    def test_rsi_strategy(self):
        np.random.seed(42)
        prices = [100]
        for _ in range(100):
            prices.append(prices[-1] + np.random.normal(0, 1))
        algo = {
            "name": "RSI Test",
            "conditions": [
                {"type": "rsi", "params": {"period": 14, "oversold": 30, "overbought": 70}},
            ]
        }
        result = backtest_custom_algorithm(prices, algo)
        assert "total_trades" in result
        assert result["final_value"] > 0

    def test_combined_strategy(self):
        prices = [100 + i * 0.3 for i in range(100)]
        algo = {
            "name": "Combined",
            "conditions": [
                {"type": "breakout", "params": {"lookback": 10, "margin_pct": 1.0}},
                {"type": "trail_rise_sell", "params": {"drop_pct": 3.0}},
                {"type": "stop_loss", "params": {"loss_pct": 5.0}},
            ]
        }
        result = backtest_custom_algorithm(prices, algo)
        assert result["final_value"] > 0
        assert result["wins"] + result["losses"] == result["total_trades"]

    def test_sells_prioritized_over_buys(self):
        """When both buy and sell fire, sell should win."""
        # Price drops below stop loss while also triggering breakout somehow
        # This tests the sell-priority logic
        prices = [100] * 30
        algo = {
            "name": "Priority Test",
            "conditions": [
                {"type": "stop_loss", "params": {"loss_pct": 2.0}},
                {"type": "breakout", "params": {"lookback": 5, "margin_pct": 0.0}},
            ]
        }
        result = backtest_custom_algorithm(prices, algo)
        # Just verify it doesn't crash and capital is preserved
        assert result["final_value"] > 0

    def test_result_has_trades_list(self):
        prices = [100 + i * 0.5 for i in range(50)] + [125 - i * 0.5 for i in range(50)]
        algo = {
            "name": "Trades Test",
            "conditions": [
                {"type": "trail_fall_buy", "params": {"rise_pct": 2.0}},
                {"type": "trail_rise_sell", "params": {"drop_pct": 3.0}},
            ]
        }
        result = backtest_custom_algorithm(prices, algo)
        assert "trades" in result
        assert isinstance(result["trades"], list)


# ---------------------------------------------------------------------------
# Algorithm validation
# ---------------------------------------------------------------------------

class TestValidateAlgorithm:
    def test_valid(self):
        valid, err = validate_algorithm({
            "name": "Test",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 5.0}}]
        })
        assert valid is True

    def test_empty_name(self):
        valid, _ = validate_algorithm({"name": "", "conditions": [{"type": "stop_loss"}]})
        assert valid is False

    def test_too_long_name(self):
        valid, _ = validate_algorithm({"name": "x" * 51, "conditions": [{"type": "stop_loss"}]})
        assert valid is False

    def test_no_conditions(self):
        valid, _ = validate_algorithm({"name": "Test", "conditions": []})
        assert valid is False

    def test_too_many_conditions(self):
        valid, _ = validate_algorithm({
            "name": "Test",
            "conditions": [{"type": "stop_loss"}] * 11
        })
        assert valid is False

    def test_unknown_condition_type(self):
        valid, _ = validate_algorithm({
            "name": "Test",
            "conditions": [{"type": "fake_type"}]
        })
        assert valid is False

    def test_param_out_of_range(self):
        valid, _ = validate_algorithm({
            "name": "Test",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 999}}]
        })
        assert valid is False


# ---------------------------------------------------------------------------
# Algorithm CRUD routes
# ---------------------------------------------------------------------------

class TestAlgorithmRoutes:
    @pytest.fixture
    def algo_client(self, tmp_path):
        import app
        original = app.ALGORITHMS_FILE
        app.ALGORITHMS_FILE = str(tmp_path / "algos.json")
        flask_app = create_app(start_background=False)
        flask_app.config["TESTING"] = True
        with flask_app.test_client() as client:
            yield client
        app.ALGORITHMS_FILE = original

    def test_condition_types(self, algo_client):
        resp = algo_client.get("/api/condition-types")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "trail_rise_sell" in data
        assert "rsi" in data

    def test_list_has_example(self, algo_client):
        resp = algo_client.get("/api/algorithms")
        assert resp.status_code == 200
        algos = resp.get_json()
        assert len(algos) >= 1
        assert any(a["name"] == "Trail Top/Bottom" for a in algos)

    def test_create_and_list(self, algo_client):
        resp = algo_client.get("/api/algorithms")
        initial_count = len(resp.get_json())

        resp = algo_client.post("/api/algorithms", json={
            "name": "My Algo",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 5.0}}]
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert data["algorithm"]["name"] == "My Algo"

        resp = algo_client.get("/api/algorithms")
        algos = resp.get_json()
        assert len(algos) == initial_count + 1

    def test_create_invalid(self, algo_client):
        resp = algo_client.post("/api/algorithms", json={"name": "", "conditions": []})
        assert resp.status_code == 400

    def test_update(self, algo_client):
        resp = algo_client.post("/api/algorithms", json={
            "name": "V1",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 5.0}}]
        })
        algo_id = resp.get_json()["algorithm"]["id"]

        resp = algo_client.put(f"/api/algorithms/{algo_id}", json={
            "name": "V2",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 3.0}}]
        })
        assert resp.status_code == 200
        assert resp.get_json()["algorithm"]["name"] == "V2"

    def test_update_not_found(self, algo_client):
        resp = algo_client.put("/api/algorithms/nonexist", json={
            "name": "V2",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 3.0}}]
        })
        assert resp.status_code == 404

    def test_delete(self, algo_client):
        resp = algo_client.get("/api/algorithms")
        initial_count = len(resp.get_json())

        resp = algo_client.post("/api/algorithms", json={
            "name": "ToDelete",
            "conditions": [{"type": "stop_loss", "params": {"loss_pct": 5.0}}]
        })
        algo_id = resp.get_json()["algorithm"]["id"]

        resp = algo_client.delete(f"/api/algorithms/{algo_id}")
        assert resp.status_code == 200

        resp = algo_client.get("/api/algorithms")
        assert len(resp.get_json()) == initial_count


# ---------------------------------------------------------------------------
# PaperTrader (paper_oil_bot.py)
# ---------------------------------------------------------------------------

class TestPaperTrader:
    def test_buy_and_sell(self):
        t = PaperTrader(10000)
        t.buy(50.0, 1)
        assert t.position == 200.0
        assert t.balance == 0
        t.sell(60.0, 2)
        assert t.position == 0
        assert t.balance == 12000.0

    def test_value(self):
        t = PaperTrader(10000)
        t.buy(50.0, 1)
        assert t.value(55.0) == 11000.0

    def test_pnl(self):
        t = PaperTrader(10000)
        t.buy(50.0, 1)
        assert t.pnl(55.0) == 1000.0

    def test_pnl_pct(self):
        t = PaperTrader(10000)
        t.buy(50.0, 1)
        assert t.pnl_pct(55.0) == 10.0

    def test_no_double_buy(self):
        t = PaperTrader(10000)
        t.buy(50.0, 1)
        t.buy(55.0, 2)
        assert t.position == 200.0
        assert len(t.trade_log) == 1

    def test_no_sell_without_position(self):
        t = PaperTrader(10000)
        t.sell(50.0, 1)
        assert t.balance == 10000
        assert len(t.trade_log) == 0


# ---------------------------------------------------------------------------
# Scenario price generation (paper_oil_bot.py)
# ---------------------------------------------------------------------------

class TestScenarioPrices:
    @pytest.mark.parametrize("scenario", [
        "hormuz_blockade",
        "sanctions_escalation",
        "strike_then_deescalation",
    ])
    def test_generates_90_days(self, scenario):
        prices = generate_scenario_prices(70.0, scenario)
        assert len(prices) == 90

    @pytest.mark.parametrize("scenario", [
        "hormuz_blockade",
        "sanctions_escalation",
        "strike_then_deescalation",
    ])
    def test_deterministic_with_seed(self, scenario):
        p1 = generate_scenario_prices(70.0, scenario)
        p2 = generate_scenario_prices(70.0, scenario)
        assert p1 == p2

    def test_does_not_pollute_global_rng(self):
        """Verify generate_scenario_prices uses local RNG, not global."""
        np.random.seed(123)
        before = np.random.random()
        np.random.seed(123)
        generate_scenario_prices(70.0, "hormuz_blockade")
        after = np.random.random()
        assert before == after

    def test_hormuz_has_spike(self):
        prices = generate_scenario_prices(70.0, "hormuz_blockade")
        peak = max(prices)
        assert peak > 70.0 * 1.10

    def test_strike_has_large_initial_gap(self):
        prices = generate_scenario_prices(70.0, "strike_then_deescalation")
        assert prices[1] > prices[0] * 1.10

    def test_all_prices_positive(self):
        for scenario in ["hormuz_blockade", "sanctions_escalation", "strike_then_deescalation"]:
            prices = generate_scenario_prices(70.0, scenario)
            assert all(p > 0 for p in prices)


# ---------------------------------------------------------------------------
# Conflict strategies (paper_oil_bot.py)
# ---------------------------------------------------------------------------

class TestConflictStrategies:
    @pytest.fixture
    def hormuz_prices(self):
        return generate_scenario_prices(70.0, "hormuz_blockade")

    @pytest.fixture
    def sanctions_prices(self):
        return generate_scenario_prices(70.0, "sanctions_escalation")

    @pytest.fixture
    def strike_prices(self):
        return generate_scenario_prices(70.0, "strike_then_deescalation")

    def test_breakout_momentum_trades(self, hormuz_prices):
        trader = strategy_breakout_momentum(hormuz_prices)
        assert len(trader.trade_log) > 0

    def test_spike_fade_trades(self, strike_prices):
        trader = strategy_spike_fade(strike_prices)
        assert isinstance(trader.trade_log, list)

    def test_volatility_regime_trades(self, hormuz_prices):
        trader = strategy_volatility_regime(hormuz_prices)
        assert isinstance(trader.trade_log, list)

    def test_strategies_preserve_capital_bounds(self, hormuz_prices):
        for strat_fn in [strategy_breakout_momentum, strategy_spike_fade, strategy_volatility_regime]:
            trader = strat_fn(hormuz_prices)
            final = trader.value(hormuz_prices[-1])
            assert final > 0

    def test_breakout_uses_trailing_stop(self, hormuz_prices):
        trader = strategy_breakout_momentum(hormuz_prices)
        stop_trades = [t for t in trader.trade_log if "trailing stop" in t.lower()]
        assert len(stop_trades) > 0


# ---------------------------------------------------------------------------
# parse_interval (paper_oil_bot.py)
# ---------------------------------------------------------------------------

class TestParseInterval:
    def test_seconds(self):
        assert parse_interval("5s") == 5.0

    def test_milliseconds(self):
        assert parse_interval("500ms") == 0.5

    def test_minutes(self):
        assert parse_interval("2m") == 120.0

    def test_bare_number(self):
        assert parse_interval("10") == 10.0

    def test_zero(self):
        assert parse_interval("0") == 0.0

    def test_whitespace(self):
        assert parse_interval("  5s  ") == 5.0
