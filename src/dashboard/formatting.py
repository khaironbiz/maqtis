from datetime import datetime, timedelta, timezone
import io
import math
from xml.sax.saxutils import escape as xml_escape
import zipfile

import pandas as pd

from src.features.pipeline import TIMEFRAME_SECONDS


def candle_freshness(candle_time, timeframe: str, now=None) -> dict:
    if candle_time is None or pd.isna(candle_time):
        return {"status": "no_data", "age_seconds": None}
    period = TIMEFRAME_SECONDS.get(timeframe)
    if period is None:
        return {"status": "unknown_timeframe", "age_seconds": None}

    timestamp = pd.Timestamp(candle_time)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    current = now or datetime.now(timezone.utc)
    current_timestamp = pd.Timestamp(current)
    candle_close_time = timestamp + timedelta(seconds=period)
    age_seconds = (current_timestamp - candle_close_time).total_seconds()
    if age_seconds < -300:
        status = "future_data"
    elif age_seconds <= period * 3:
        status = "fresh"
    else:
        status = "stale"
    return {"status": status, "age_seconds": age_seconds}


def get_pip_size(instrument: str, point_size: float | None = None) -> float:
    code = (instrument or "").strip().upper()
    if code in ("NASDAQ", "NAS100", "US100", "US30", "SPX500"):
        return 1.0
    if code == "XAUUSD" or code.startswith("XAU"):
        return 0.1
    if len(code) == 6 and code.endswith("JPY"):
        return 0.01
    if len(code) == 6 and code.isalpha():
        return 0.0001
    if point_size is not None and point_size > 0:
        return float(point_size) * 10.0
    return 0.1


def summarize_trades_by_direction(
    trades: pd.DataFrame,
    instrument: str,
    point_size: float | None = None,
) -> dict:
    pip_size = get_pip_size(instrument, point_size)

    def _empty_bucket() -> dict:
        return {
            "tp_count": 0,
            "sl_count": 0,
            "time_count": 0,
            "total_count": 0,
            "tp_pips": 0.0,
            "sl_pips": 0.0,
            "net_pips": 0.0,
        }

    result: dict = {"pip_size": pip_size, "BUY": _empty_bucket(), "SELL": _empty_bucket()}
    if trades is None or trades.empty:
        return result

    required = {"direction", "exit_reason", "entry_price", "exit_price"}
    if not required.issubset(trades.columns):
        return result

    directions = trades["direction"].astype(str).str.strip().str.upper()
    reasons = trades["exit_reason"].astype(str).str.strip().str.upper()
    entry_prices = pd.to_numeric(trades["entry_price"], errors="coerce")
    exit_prices = pd.to_numeric(trades["exit_price"], errors="coerce")

    for side in ("BUY", "SELL"):
        mask = directions == side
        if not mask.any():
            continue
        side_reasons = reasons[mask]
        is_tp = side_reasons == "TARGET"
        is_sl = side_reasons.str.startswith("STOP")
        is_time = ~(is_tp | is_sl)

        if side == "BUY":
            price_diff = exit_prices[mask] - entry_prices[mask]
        else:
            price_diff = entry_prices[mask] - exit_prices[mask]
        pips = (price_diff / pip_size).fillna(0.0)

        result[side] = {
            "tp_count": int(is_tp.sum()),
            "sl_count": int(is_sl.sum()),
            "time_count": int(is_time.sum()),
            "total_count": int(mask.sum()),
            "tp_pips": float(pips[is_tp].sum()),
            "sl_pips": float(pips[is_sl].sum()),
            "net_pips": float(pips.sum()),
        }

    return result


def summarize_drawdowns(
    trades: pd.DataFrame,
    initial_equity: float = 10000.0,
) -> dict:
    empty_result = {
        "max_drawdown_pct": 0.0,
        "episode_count": 0,
        "dd_ge_1_pct_count": 0,
        "dd_ge_2_pct_count": 0,
        "dd_ge_5_pct_count": 0,
        "near_max_dd_count": 0,
        "max_consecutive_losses": 0,
        "max_consecutive_wins": 0,
        "max_dd_duration_trades": 0,
        "max_dd_recovered": True,
        "max_dd_episode": None,
        "episodes": [],
    }
    if trades is None or trades.empty or "net_pnl" not in trades.columns:
        return empty_result

    df = trades.copy()
    if "entry_time" in df.columns:
        df = df.sort_values("entry_time").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    pnl_series = pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0)
    entry_times = df["entry_time"].tolist() if "entry_time" in df.columns else [None] * len(df)
    exit_times = df["exit_time"].tolist() if "exit_time" in df.columns else entry_times

    equity = float(initial_equity)
    peak = float(initial_equity)
    episodes: list[dict] = []
    current_ep: dict | None = None

    cur_loss_streak = 0
    max_loss_streak = 0
    cur_win_streak = 0
    max_win_streak = 0

    for idx, pnl in enumerate(pnl_series.tolist()):
        if pnl < 0:
            cur_loss_streak += 1
            cur_win_streak = 0
            if cur_loss_streak > max_loss_streak:
                max_loss_streak = cur_loss_streak
        elif pnl > 0:
            cur_win_streak += 1
            cur_loss_streak = 0
            if cur_win_streak > max_win_streak:
                max_win_streak = cur_win_streak
        else:
            cur_loss_streak = 0
            cur_win_streak = 0

        equity += pnl
        if equity < peak:
            dd_pct = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
            if current_ep is None:
                current_ep = {
                    "start_idx": idx,
                    "start_time": entry_times[idx],
                    "peak_equity": peak,
                    "trough_idx": idx,
                    "trough_time": exit_times[idx],
                    "trough_equity": equity,
                    "max_dd_pct": dd_pct,
                    "recovery_idx": None,
                    "recovery_time": None,
                    "duration_trades": 1,
                    "recovered": False,
                }
            else:
                current_ep["duration_trades"] = idx - current_ep["start_idx"] + 1
                if dd_pct > current_ep["max_dd_pct"]:
                    current_ep["max_dd_pct"] = dd_pct
                    current_ep["trough_idx"] = idx
                    current_ep["trough_time"] = exit_times[idx]
                    current_ep["trough_equity"] = equity
        else:
            peak = equity
            if current_ep is not None:
                current_ep["recovered"] = True
                current_ep["recovery_idx"] = idx
                current_ep["recovery_time"] = exit_times[idx]
                current_ep["duration_trades"] = idx - current_ep["start_idx"] + 1
                episodes.append(current_ep)
                current_ep = None

    if current_ep is not None:
        current_ep["duration_trades"] = len(df) - current_ep["start_idx"]
        episodes.append(current_ep)

    max_dd_episode = max(episodes, key=lambda ep: ep["max_dd_pct"]) if episodes else None
    max_dd_pct = float(max_dd_episode["max_dd_pct"]) if max_dd_episode else 0.0
    half_max = max_dd_pct * 0.5

    return {
        "max_drawdown_pct": max_dd_pct,
        "episode_count": len(episodes),
        "dd_ge_1_pct_count": sum(1 for ep in episodes if ep["max_dd_pct"] >= 1.0),
        "dd_ge_2_pct_count": sum(1 for ep in episodes if ep["max_dd_pct"] >= 2.0),
        "dd_ge_5_pct_count": sum(1 for ep in episodes if ep["max_dd_pct"] >= 5.0),
        "near_max_dd_count": sum(1 for ep in episodes if max_dd_pct > 0 and ep["max_dd_pct"] >= half_max),
        "max_consecutive_losses": int(max_loss_streak),
        "max_consecutive_wins": int(max_win_streak),
        "max_dd_duration_trades": int(max_dd_episode["duration_trades"]) if max_dd_episode else 0,
        "max_dd_recovered": bool(max_dd_episode["recovered"]) if max_dd_episode else True,
        "max_dd_episode": max_dd_episode,
        "episodes": episodes,
    }


def _excel_col_letter(index: int) -> str:
    result = []
    n = index + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result.append(chr(65 + rem))
    return "".join(reversed(result))


def _dataframe_to_sheet_xml(df: pd.DataFrame) -> str:
    rows_xml: list[str] = []
    headers = [str(col) for col in df.columns]

    def _cell_xml(row_idx: int, col_idx: int, value) -> str:
        ref = f"{_excel_col_letter(col_idx)}{row_idx}"
        if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
            return f'<c r="{ref}" t="inlineStr"><is><t></t></is></c>'
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)):
                return f'<c r="{ref}"><v>{value}</v></c>'
            return f'<c r="{ref}" t="inlineStr"><is><t></t></is></c>'
        text = xml_escape(str(value))
        return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'

    header_cells = "".join(_cell_xml(1, c_idx, h) for c_idx, h in enumerate(headers))
    rows_xml.append(f'<row r="1">{header_cells}</row>')

    for r_offset, row_values in enumerate(df.itertuples(index=False, name=None), start=2):
        cells = "".join(_cell_xml(r_offset, c_idx, val) for c_idx, val in enumerate(row_values))
        rows_xml.append(f'<row r="{r_offset}">{cells}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows_xml)}</sheetData>'
        "</worksheet>"
    )


def _write_minimal_xlsx(sheets: list[tuple[str, pd.DataFrame]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        sheet_overrides = []
        workbook_sheets = []
        workbook_rels = []

        for idx, (sheet_name, df) in enumerate(sheets, start=1):
            safe_name = xml_escape(sheet_name[:31])
            sheet_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            workbook_sheets.append(
                f'<sheet name="{safe_name}" sheetId="{idx}" r:id="rId{idx}"/>'
            )
            workbook_rels.append(
                f'<Relationship Id="rId{idx}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{idx}.xml"/>'
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", _dataframe_to_sheet_xml(df))

        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f'{"".join(sheet_overrides)}'
            "</Types>"
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            "</Relationships>"
        )
        workbook_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(workbook_sheets)}</sheets>'
            "</workbook>"
        )
        workbook_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(workbook_rels)}'
            "</Relationships>"
        )

        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)

    return buffer.getvalue()


def _prepare_excel_trades_frame(trades_display: pd.DataFrame) -> pd.DataFrame:
    df = trades_display.copy()
    rename_map: dict[str, str] = {}
    for base_col in ("entry_time", "exit_time"):
        utc_col = f"{base_col} (UTC)"
        target_col = utc_col if utc_col in df.columns else base_col if base_col in df.columns else None
        if target_col is None:
            continue
        parsed = pd.to_datetime(df[target_col], utc=True, errors="coerce")
        if parsed.notna().any():
            df[target_col] = parsed.dt.tz_localize(None)
        if target_col == base_col:
            rename_map[base_col] = utc_col
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def build_trades_excel(
    trades_display: pd.DataFrame,
    resume: dict,
    *,
    instrument: str = "",
    timeframe: str = "",
    model_version: str = "",
    strategy_name: str = "",
) -> bytes:
    buy = resume.get("BUY", {})
    sell = resume.get("SELL", {})
    pip_size = resume.get("pip_size", 0.1)

    resume_rows = [
        {"Kategori": "Instrument", "BUY": instrument, "SELL": timeframe, "Total": strategy_name},
        {"Kategori": "Model", "BUY": model_version, "SELL": f"1 pip = {pip_size:g}", "Total": ""},
        {"Kategori": "", "BUY": "", "SELL": "", "Total": ""},
        {
            "Kategori": "TP (Count)",
            "BUY": int(buy.get("tp_count", 0)),
            "SELL": int(sell.get("tp_count", 0)),
            "Total": int(buy.get("tp_count", 0)) + int(sell.get("tp_count", 0)),
        },
        {
            "Kategori": "SL (Count)",
            "BUY": int(buy.get("sl_count", 0)),
            "SELL": int(sell.get("sl_count", 0)),
            "Total": int(buy.get("sl_count", 0)) + int(sell.get("sl_count", 0)),
        },
        {
            "Kategori": "TIME (Count)",
            "BUY": int(buy.get("time_count", 0)),
            "SELL": int(sell.get("time_count", 0)),
            "Total": int(buy.get("time_count", 0)) + int(sell.get("time_count", 0)),
        },
        {
            "Kategori": "Total (Count)",
            "BUY": int(buy.get("total_count", 0)),
            "SELL": int(sell.get("total_count", 0)),
            "Total": int(buy.get("total_count", 0)) + int(sell.get("total_count", 0)),
        },
        {
            "Kategori": "TP (PIPS)",
            "BUY": round(float(buy.get("tp_pips", 0.0)), 1),
            "SELL": round(float(sell.get("tp_pips", 0.0)), 1),
            "Total": round(float(buy.get("tp_pips", 0.0)) + float(sell.get("tp_pips", 0.0)), 1),
        },
        {
            "Kategori": "SL (PIPS)",
            "BUY": round(float(buy.get("sl_pips", 0.0)), 1),
            "SELL": round(float(sell.get("sl_pips", 0.0)), 1),
            "Total": round(float(buy.get("sl_pips", 0.0)) + float(sell.get("sl_pips", 0.0)), 1),
        },
        {
            "Kategori": "Net (PIPS)",
            "BUY": round(float(buy.get("net_pips", 0.0)), 1),
            "SELL": round(float(sell.get("net_pips", 0.0)), 1),
            "Total": round(float(buy.get("net_pips", 0.0)) + float(sell.get("net_pips", 0.0)), 1),
        },
    ]
    resume_df = pd.DataFrame(resume_rows)
    excel_trades = _prepare_excel_trades_frame(trades_display)
    sheets = [("Resume", resume_df), ("Transaksi", excel_trades)]

    try:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm:ss") as writer:
            for sheet_name, frame in sheets:
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
                ws = writer.sheets[sheet_name]
                for col_idx, col_name in enumerate(frame.columns, start=1):
                    col_letter = _excel_col_letter(col_idx - 1)
                    is_dt = pd.api.types.is_datetime64_any_dtype(frame[col_name])
                    if is_dt:
                        for row_idx in range(2, len(frame) + 2):
                            ws.cell(row=row_idx, column=col_idx).number_format = "yyyy-mm-dd hh:mm:ss"
                        ws.column_dimensions[col_letter].width = 22
                    else:
                        max_len = max(
                            [len(str(col_name))]
                            + [len(str(val)) for val in frame[col_name].tolist()[:500]]
                        )
                        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 36)
        return buffer.getvalue()
    except ImportError:
        fallback_trades = excel_trades.copy()
        for col_name in fallback_trades.columns:
            if pd.api.types.is_datetime64_any_dtype(fallback_trades[col_name]):
                fallback_trades[col_name] = fallback_trades[col_name].dt.strftime("%Y-%m-%d %H:%M:%S")
        return _write_minimal_xlsx([("Resume", resume_df), ("Transaksi", fallback_trades)])
