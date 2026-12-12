from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.features.pipeline import TIMEFRAME_SECONDS


def _normalize_upper(value: str, field_name: str) -> str:
    cleaned = str(value).strip().upper()
    if not cleaned:
        raise ValueError(f"{field_name} tidak boleh kosong.")
    return cleaned


def _validate_timeframe(value: str) -> str:
    tf = _normalize_upper(value, "timeframe")
    if tf not in TIMEFRAME_SECONDS:
        supported = ", ".join(TIMEFRAME_SECONDS.keys())
        raise ValueError(f"Timeframe {tf!r} tidak didukung. Pilihan: {supported}")
    return tf


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Pesan penjelasan error dari server.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "detail": "Tidak ada file model .joblib untuk XAUUSD (M15) di artifacts."
            }
        }
    )


class CandleInput(BaseModel):
    candle_time: datetime = Field(
        ...,
        description="Waktu pembukaan candle dalam format ISO-8601 UTC.",
    )
    open: float = Field(..., gt=0, description="Harga open candle (> 0).")
    high: float = Field(..., gt=0, description="Harga tertinggi candle (>= max(open, close)).")
    low: float = Field(..., gt=0, description="Harga terendah candle (<= min(open, close)).")
    close: float = Field(..., gt=0, description="Harga penutupan candle (> 0).")
    tick_volume: float | None = Field(default=None, ge=0, description="Tick volume broker (opsional).")
    real_volume: float | None = Field(default=None, ge=0, description="Real volume (opsional).")
    spread_points: float | None = Field(default=None, ge=0, description="Spread dalam points (opsional).")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candle_time": "2026-12-11T21:45:00Z",
                "open": 3724.10,
                "high": 3727.50,
                "low": 3723.20,
                "close": 3725.79,
                "tick_volume": 1240,
                "spread_points": 20,
            }
        }
    )

    @model_validator(mode="after")
    def check_ohlc_consistency(self):
        if self.high < self.low:
            raise ValueError("high harus >= low")
        if self.high < max(self.open, self.close):
            raise ValueError("high harus >= max(open, close)")
        if self.low > min(self.open, self.close):
            raise ValueError("low harus <= min(open, close)")
        return self


class PredictLatestRequest(BaseModel):
    instrument: str = Field(
        default="XAUUSD",
        min_length=1,
        description="Kode instrumen pasar, mis. XAUUSD, EURUSD, GBPUSD, USDJPY.",
    )
    timeframe: str = Field(
        default="M15",
        min_length=1,
        description="Timeframe candle (M1, M5, M15, M30, H1, H4, D1).",
    )
    model_file: str | None = Field(
        default=None,
        description="Nama file .joblib di folder artifacts/. Kosongkan untuk otomatis pilih model terbaru.",
    )
    feature_set_version: str = Field(
        default="v1-basic-multitf",
        min_length=1,
        description="Versi feature set di tabel feature_values PostgreSQL.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "instrument": "XAUUSD",
                "timeframe": "M15",
                "model_file": "XAUUSD_M15_phase3-v1.joblib",
                "feature_set_version": "v1-basic-multitf",
            }
        }
    )

    @field_validator("instrument")
    @classmethod
    def normalize_instrument(cls, value: str) -> str:
        return _normalize_upper(value, "instrument")

    @field_validator("timeframe")
    @classmethod
    def validate_timeframe(cls, value: str) -> str:
        return _validate_timeframe(value)


class PredictFromCandlesRequest(BaseModel):
    instrument: str = Field(
        default="XAUUSD",
        min_length=1,
        description="Kode instrumen pasar.",
    )
    timeframe: str = Field(
        default="M15",
        min_length=1,
        description="Timeframe dasar dari array candles.",
    )
    model_file: str | None = Field(
        default=None,
        description="Nama file .joblib di folder artifacts/. Kosongkan untuk otomatis pilih model terbaru.",
    )
    candles: list[CandleInput] = Field(
        ...,
        min_length=1,
        description=(
            "Daftar candle tertutup urut lama ke baru. Disarankan minimal ~120 candle "
            "agar indikator rolling(100) seperti atr_percentile_100 tidak bernilai NaN."
        ),
    )
    higher_timeframe_candles: dict[str, list[CandleInput]] | None = Field(
        default=None,
        description=(
            "Opsional (wajib jika model memakai use_multitf=true). "
            "Map timeframe lebih tinggi ke list candle OHLCV, mis. {'H1': [...], 'H4': [...], 'D1': [...]}."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "instrument": "XAUUSD",
                "timeframe": "M15",
                "model_file": "XAUUSD_M15_phase3-v1.joblib",
                "candles": [
                    {
                        "candle_time": "2026-12-11T21:30:00Z",
                        "open": 3722.40,
                        "high": 3725.10,
                        "low": 3721.80,
                        "close": 3724.10,
                        "tick_volume": 980,
                        "spread_points": 20,
                    },
                    {
                        "candle_time": "2026-12-11T21:45:00Z",
                        "open": 3724.10,
                        "high": 3727.50,
                        "low": 3723.20,
                        "close": 3725.79,
                        "tick_volume": 1240,
                        "spread_points": 20,
                    },
                ],
                "higher_timeframe_candles": {
                    "H1": [
                        {
                            "candle_time": "2026-12-11T21:00:00Z",
                            "open": 3720.00,
                            "high": 3728.00,
                            "low": 3719.50,
                            "close": 3725.79,
                        }
                    ]
                },
            }
        }
    )

    @field_validator("instrument")
    @classmethod
    def normalize_instrument(cls, value: str) -> str:
        return _normalize_upper(value, "instrument")

    @field_validator("timeframe")
    @classmethod
    def validate_timeframe(cls, value: str) -> str:
        return _validate_timeframe(value)

    @field_validator("higher_timeframe_candles")
    @classmethod
    def validate_higher_timeframes(cls, value: dict[str, list[CandleInput]] | None):
        if not value:
            return value
        normalized: dict[str, list[CandleInput]] = {}
        for tf, items in value.items():
            tf_norm = _validate_timeframe(tf)
            if not items:
                raise ValueError(f"Daftar candle untuk timeframe {tf_norm} tidak boleh kosong.")
            normalized[tf_norm] = items
        return normalized


class PredictionResponse(BaseModel):
    instrument: str = Field(..., description="Kode instrumen.")
    timeframe: str = Field(..., description="Timeframe prediksi.")
    model_file: str = Field(..., description="Nama file model .joblib yang dipakai.")
    model_type: str = Field(..., description="Tipe classifier (logistic, lightgbm, xgboost).")
    strategy_mode: str = Field(..., description="Mode strategi model (trend atau ranging).")
    confidence_threshold: float = Field(..., description="Ambang probabilitas minimum untuk sinyal BUY/SELL.")
    target_atr_multiple: float = Field(..., description="Pengali ATR untuk Take Profit.")
    stop_atr_multiple: float = Field(..., description="Pengali ATR untuk Stop Loss.")
    session_start_hour: int | None = Field(default=None, description="Jam mulai sesi aktif (UTC).")
    session_end_hour: int | None = Field(default=None, description="Jam akhir sesi aktif (UTC).")
    session_filtered: bool = Field(..., description="True jika sinyal BUY/SELL ditahan menjadi FLAT oleh filter jam sesi.")
    regime_filtered: bool = Field(default=False, description="True jika sinyal ditahan menjadi FLAT oleh filter regime ranging.")
    candle_time: str = Field(..., description="Timestamp candle terakhir yang dievaluasi (ISO-8601 UTC).")
    direction: Literal["BUY", "SELL", "FLAT"] = Field(..., description="Keputusan arah prediksi final.")
    entry_price: float = Field(..., description="Harga close candle terakhir.")
    atr_14: float = Field(..., description="Nilai ATR(14) pada candle terakhir.")
    stop_loss: float | None = Field(default=None, description="Level Stop Loss berbasis ATR (null jika FLAT).")
    take_profit: float | None = Field(default=None, description="Level Take Profit berbasis ATR (null jika FLAT).")
    probabilities: dict[str, float] = Field(..., description="Probabilitas per kelas (BUY, FLAT, SELL).")
    source: Literal["database", "candles"] = Field(..., description="Sumber data prediksi (database atau candles).")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "instrument": "XAUUSD",
                "timeframe": "M15",
                "model_file": "XAUUSD_M15_phase3-v1.joblib",
                "model_type": "lightgbm",
                "strategy_mode": "trend",
                "confidence_threshold": 0.55,
                "target_atr_multiple": 2.0,
                "stop_atr_multiple": 1.0,
                "session_start_hour": 7,
                "session_end_hour": 19,
                "session_filtered": False,
                "regime_filtered": False,
                "candle_time": "2026-12-11T14:45:00+00:00",
                "direction": "BUY",
                "entry_price": 3725.79,
                "atr_14": 5.70,
                "stop_loss": 3720.09,
                "take_profit": 3737.19,
                "probabilities": {"BUY": 0.62, "FLAT": 0.21, "SELL": 0.17},
                "source": "candles",
            }
        }
    )


class ModelArtifactInfo(BaseModel):
    model_file: str = Field(..., description="Nama file model .joblib.")
    instrument: str | None = Field(default=None, description="Kode instrumen dari nama file.")
    timeframe: str | None = Field(default=None, description="Timeframe dari nama file.")
    model_type: str | None = Field(default=None, description="Jenis algoritma model.")
    strategy_mode: str | None = Field(default=None, description="Mode strategi (trend atau ranging).")
    confidence_threshold: float | None = Field(default=None, description="Threshold confidence model.")
    use_multitf: bool = Field(default=False, description="Apakah model memakai fitur higher timeframe.")
    feature_count: int = Field(default=0, description="Jumlah fitur input model.")
    training_range: list[str] | None = Field(default=None, description="Rentang tanggal data training [awal, akhir].")
    modified_at: str = Field(..., description="Waktu modifikasi terakhir file (ISO-8601 UTC).")


class ModelsListResponse(BaseModel):
    count: int = Field(..., description="Jumlah model yang cocok.")
    models: list[ModelArtifactInfo] = Field(..., description="Daftar metadata model .joblib.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "count": 1,
                "models": [
                    {
                        "model_file": "XAUUSD_M15_phase3-v1.joblib",
                        "instrument": "XAUUSD",
                        "timeframe": "M15",
                        "model_type": "logistic",
                        "strategy_mode": "trend",
                        "confidence_threshold": 0.55,
                        "use_multitf": False,
                        "feature_count": 19,
                        "training_range": [
                            "2021-12-10T00:00:00+00:00",
                            "2025-12-01T00:00:00+00:00",
                        ],
                        "modified_at": "2026-12-10T23:36:00+00:00",
                    }
                ],
            }
        }
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = Field(..., description="Status layanan API.")
    database: Literal["ok", "unavailable"] = Field(..., description="Status koneksi PostgreSQL.")
    artifacts_dir: str = Field(..., description="Direktori penyimpanan file model .joblib.")
    model_count: int = Field(..., description="Jumlah file model .joblib yang ditemukan.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "database": "ok",
                "artifacts_dir": "artifacts",
                "model_count": 19,
            }
        }
    )
