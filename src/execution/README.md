Live execution is intentionally disabled in this starter. Before implementing MT5 order_send, add: default-off live switch; global kill switch; broker position/order reconciliation; idempotency keys; symbol volume/tick/stops-level validation; spread and quote-freshness checks; margin checks; per-trade/aggregate/daily-loss/drawdown limits; persistent request/response/retcode logging; partial-fill/requote/disconnect handling. Test on demo only and require explicit operator enablement before any live mode.

## Phase 5

The simulator module provides paper-only order submission and reconciliation. It does not contain MT5 order calls.

## Phase 6

Phase 6 is demo/read-only reconciliation. It may read account, symbol metadata, tick, positions, and orders, but it does not submit or modify orders.
