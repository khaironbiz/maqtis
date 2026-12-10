from src.execution.reconciliation import reconcile_orders, reconcile_positions


def test_reconciliation_accepts_matching_positions():
    broker = [{"ticket": "101", "side": "BUY", "volume": 0.01,
               "open_price": 100.0, "stop_loss": 99.0, "take_profit": 102.0}]
    local = [{"ticket": "101", "side": "BUY", "volume": 0.01,
              "open_price": 100.0, "stop_loss": 99.0, "take_profit": 102.0}]
    result = reconcile_positions(local, broker)
    assert result["consistent"]
    assert result["broker_position_count"] == 1


def test_reconciliation_detects_missing_unexpected_and_mismatched_positions():
    local = [{"ticket": "101", "side": "BUY", "volume": 0.01,
              "open_price": 100.0, "stop_loss": 99.0, "take_profit": 102.0}]
    broker = [{"ticket": "101", "side": "SELL", "volume": 0.02,
               "open_price": 100.0, "stop_loss": 99.0, "take_profit": 102.0},
              {"ticket": "102", "side": "BUY", "volume": 0.01,
               "open_price": 101.0, "stop_loss": 100.0, "take_profit": 103.0}]
    result = reconcile_positions(local, broker)
    assert not result["consistent"]
    assert result["unexpected_in_broker"] == ["102"]
    assert result["mismatches"][0]["ticket"] == "101"


def test_order_reconciliation_prefers_mt5_ticket():
    local = [{"mt5_ticket": "101", "client_order_key": "uuid-1"}]
    broker = [{"ticket": "101"}]
    result = reconcile_orders(local, broker)
    assert result["consistent"]


def test_order_reconciliation_detects_missing_and_unexpected():
    result = reconcile_orders(
        [{"mt5_ticket": "101"}],
        [{"ticket": "102"}],
    )
    assert not result["consistent"]
    assert result["missing_in_broker"] == ["101"]
    assert result["unexpected_in_broker"] == ["102"]
