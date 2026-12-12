import hmac
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelsListResponse,
    PredictFromCandlesRequest,
    PredictionResponse,
    PredictLatestRequest,
)
from src.api.service import (
    list_available_models,
    predict_from_candles,
    predict_latest_from_db,
)
from src.config import settings
from src.db import engine
from src.notifications.telegram import list_model_artifacts

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Pemeriksaan kesehatan layanan API dan ketersediaan koneksi database.",
    },
    {
        "name": "Models",
        "description": "Inspeksi daftar artefak model `.joblib` beserta metadata training-nya.",
    },
    {
        "name": "Prediction",
        "description": (
            "Endpoint prediksi sinyal (`BUY` / `SELL` / `FLAT`) beserta level SL/TP berbasis ATR. "
            "Mendukung mode database PostgreSQL (Opsi 1) dan mode stateless payload OHLCV (Opsi 2)."
        ),
    },
]

_COMMON_ERROR_RESPONSES = {
    401: {"model": ErrorResponse, "description": "API key tidak valid atau tidak disertakan."},
    404: {"model": ErrorResponse, "description": "File model `.joblib` tidak ditemukan."},
    422: {"model": ErrorResponse, "description": "Payload tidak valid atau data fitur tidak mencukupi."},
}

_api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="API Key melalui header `X-API-Key` (opsional jika `API_KEY` di `.env` kosong).",
)
_bearer_scheme = HTTPBearer(
    auto_error=False,
    description="API Key melalui header `Authorization: Bearer <token>`.",
)


def create_app(
    *,
    artifacts_dir: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="MAQTIS Prediction API",
        summary="REST API prediksi arah trading XAUUSD / FX berbasis machine learning.",
        description=(
            "API service prediksi sinyal trading (`BUY` / `SELL` / `FLAT`) dari proyek MAQTIS "
            "menggunakan model `scikit-learn`, `XGBoost`, dan `LightGBM`.\n\n"
            "### Dua Mode Prediksi\n"
            "- **Opsi 1 (`/predict/latest`)**: Mengambil candle & fitur terbaru langsung dari PostgreSQL.\n"
            "- **Opsi 2 (`/predict`)**: *Stateless*, menghitung fitur langsung dari payload OHLCV JSON yang dikirim client.\n\n"
            "### Autentikasi\n"
            "Jika `API_KEY` diset di `.env`, gunakan tombol **Authorize** di Swagger UI dengan header "
            "`X-API-Key` atau `Authorization: Bearer <token>`. Jika `API_KEY` kosong, seluruh endpoint dapat diakses tanpa token."
        ),
        version="1.0.0",
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        swagger_ui_parameters={
            "persistAuthorization": True,
            "displayRequestDuration": True,
            "docExpansion": "list",
            "filter": True,
        },
        license_info={
            "name": "Internal / Experimental Research Prototype",
        },
    )

    def _effective_artifacts_dir() -> str:
        return str(artifacts_dir if artifacts_dir is not None else settings.api_artifacts_dir)

    def _effective_api_key() -> str:
        raw = api_key if api_key is not None else settings.api_key
        return (raw or "").strip()

    def verify_api_key(
        x_api_key: str | None = Security(_api_key_header),
        bearer: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
    ) -> None:
        expected = _effective_api_key()
        if not expected:
            return
        provided = (x_api_key or "").strip() or ((bearer.credentials if bearer else "") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=401,
                detail="API key tidak valid atau tidak disertakan.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Cek status API & database",
        description="Endpoint publik untuk memeriksa apakah service FastAPI aktif, koneksi PostgreSQL tersedia, dan berapa banyak model `.joblib` ditemukan.",
    )
    def health() -> HealthResponse:
        db_status = "ok"
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            db_status = "unavailable"

        art_dir = _effective_artifacts_dir()
        model_count = len(list_model_artifacts(directory=art_dir))
        return HealthResponse(
            status="ok",
            database=db_status,
            artifacts_dir=art_dir,
            model_count=model_count,
        )

    @app.get(
        "/models",
        response_model=ModelsListResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Models"],
        summary="Daftar model .joblib tersedia",
        description="Mengembalikan daftar model terlatih di folder `artifacts/` beserta metadata `model_type`, `strategy_mode`, `confidence_threshold`, dan `use_multitf`.",
        responses={401: _COMMON_ERROR_RESPONSES[401]},
    )
    def get_models(
        instrument: str | None = Query(default=None, description="Filter kode instrumen, mis. `XAUUSD`"),
        timeframe: str | None = Query(default=None, description="Filter timeframe, mis. `M15`"),
    ) -> ModelsListResponse:
        items = list_available_models(
            instrument=instrument.strip().upper() if instrument else None,
            timeframe=timeframe.strip().upper() if timeframe else None,
            artifacts_dir=_effective_artifacts_dir(),
        )
        return ModelsListResponse(count=len(items), models=items)

    def _run_latest_prediction(req: PredictLatestRequest) -> PredictionResponse:
        try:
            result = predict_latest_from_db(
                instrument=req.instrument,
                timeframe=req.timeframe,
                model_file=req.model_file,
                feature_set_version=req.feature_set_version,
                artifacts_dir=_effective_artifacts_dir(),
            )
            return PredictionResponse(**result)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except SQLAlchemyError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Gagal mengakses database PostgreSQL: {exc}",
            ) from exc

    @app.post(
        "/predict/latest",
        response_model=PredictionResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Prediction"],
        summary="Prediksi terbaru dari database (POST)",
        description="Opsi 1: Mengambil 300 candle/fitur terakhir dari PostgreSQL dan mengembalikan prediksi arah trading terbaru.",
        responses={
            **_COMMON_ERROR_RESPONSES,
            503: {"model": ErrorResponse, "description": "Database PostgreSQL tidak dapat diakses."},
        },
    )
    def predict_latest_post(req: PredictLatestRequest) -> PredictionResponse:
        return _run_latest_prediction(req)

    @app.get(
        "/predict/latest",
        response_model=PredictionResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Prediction"],
        summary="Prediksi terbaru dari database (GET)",
        description="Opsi 1 versi GET: Menggunakan query parameter `instrument`, `timeframe`, `model_file`, dan `feature_set_version`.",
        responses={
            **_COMMON_ERROR_RESPONSES,
            503: {"model": ErrorResponse, "description": "Database PostgreSQL tidak dapat diakses."},
        },
    )
    def predict_latest_get(
        instrument: str = Query(default="XAUUSD", description="Kode instrumen, mis. `XAUUSD`"),
        timeframe: str = Query(default="M15", description="Timeframe dasar, mis. `M15`"),
        model_file: str | None = Query(default=None, description="Nama file `.joblib` (opsional)"),
        feature_set_version: str = Query(default="v1-basic-multitf", description="Versi feature set DB"),
    ) -> PredictionResponse:
        req = PredictLatestRequest(
            instrument=instrument,
            timeframe=timeframe,
            model_file=model_file,
            feature_set_version=feature_set_version,
        )
        return _run_latest_prediction(req)

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Prediction"],
        summary="Prediksi stateless dari payload OHLCV",
        description=(
            "Opsi 2: Menghitung indikator teknikal secara langsung dari array `candles` di body request "
            "(disarankan minimal 120 candle). Jika model memakai fitur multi-timeframe (`use_multitf: true`), "
            "sertakan `higher_timeframe_candles` sesuai timeframe yang dibutuhkan (mis. `H1`, `H4`, `D1`)."
        ),
        responses=_COMMON_ERROR_RESPONSES,
    )
    def predict_candles_post(req: PredictFromCandlesRequest) -> PredictionResponse:
        try:
            result = predict_from_candles(
                instrument=req.instrument,
                timeframe=req.timeframe,
                candles=req.candles,
                model_file=req.model_file,
                higher_timeframe_candles=req.higher_timeframe_candles,
                artifacts_dir=_effective_artifacts_dir(),
            )
            return PredictionResponse(**result)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
