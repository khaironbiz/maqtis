from datetime import datetime, timezone

MODEL_TYPE_SHORT: dict[str, str] = {
    "lightgbm": "lgbm",
    "xgboost": "xgb",
    "logistic": "log",
}

SESSION_MODE_CODES: dict[str, str] = {
    "auto": "1",
    "custom": "2",
    "24h": "3",
}

MAX_MODEL_VERSION_LENGTH = 32


def resolve_session_mode(
    *,
    session_mode: str | None = None,
    use_session_filter: bool | None = None,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
) -> str:
    """Resolve session period mode into 'auto', 'custom', or '24h'."""
    if session_mode:
        cleaned = session_mode.strip().lower()
        if cleaned in SESSION_MODE_CODES:
            return cleaned
    if use_session_filter is False:
        return "24h"
    if use_session_filter is True or (
        session_start_hour is not None and session_end_hour is not None
    ):
        return "custom"
    return "auto"


def build_model_version(
    *,
    instrument: str,
    strategy_mode: str,
    timeframe: str,
    model_type: str,
    session_mode: str | None = None,
    use_session_filter: bool | None = None,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    trained_at: datetime | None = None,
) -> str:
    """Build compact model version string: A-B-C-D-E-F (<= 32 chars).

    A : instrument (lowercase, e.g. xauusd)
    B : strategy mode ('1' = trend, '0' = ranging)
    C : timeframe (lowercase, e.g. m15, h1, h4)
    D : algorithm short code (lgbm, xgb, log)
    E : session period ('1' = auto, '2' = custom, '3' = 24h)
    F : training timestamp YYMMDDHHMM (UTC)
    """
    inst = instrument.strip().lower()
    mode_norm = strategy_mode.strip().lower()
    trend_flag = "0" if mode_norm == "ranging" else "1"
    tf = timeframe.strip().lower()
    algo_norm = model_type.strip().lower()
    algo = MODEL_TYPE_SHORT.get(algo_norm, algo_norm[:4])
    resolved_mode = resolve_session_mode(
        session_mode=session_mode,
        use_session_filter=use_session_filter,
        session_start_hour=session_start_hour,
        session_end_hour=session_end_hour,
    )
    period_code = SESSION_MODE_CODES[resolved_mode]
    dt = trained_at or datetime.now(timezone.utc)
    ts = dt.strftime("%y%m%d%H%M")

    suffix = f"-{trend_flag}-{tf}-{algo}-{period_code}-{ts}"
    max_inst_len = MAX_MODEL_VERSION_LENGTH - len(suffix)
    if max_inst_len > 0 and len(inst) > max_inst_len:
        inst = inst[:max_inst_len]
    return f"{inst}{suffix}"
