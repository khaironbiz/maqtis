from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api import service as api_service
from src.api.app import create_app
from src.api.openapi import export_openapi


def _make_candles(count: int = 130, *, start_hour: int = 10, step_minutes: int = 15, base_price: float = 2650.0) -> list[dict]:
    start = datetime(2026, 12, 10, start_hour, 0, tzinfo=timezone.utc)
    candles = []
    price = base_price
    for i in range(count):
        ts = start + timedelta(minutes=i * step_minutes)
        delta = 1.2 if i % 3 != 0 else -0.8
        open_p = round(price, 2)
        close_p = round(price + delta, 2)
        high_p = round(max(open_p, close_p) + 0.9, 2)
        low_p = round(min(open_p, close_p) - 0.7, 2)
        candles.append({
            "candle_time": ts.isoformat(),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "tick_volume": 1000 + i,
            "spread_points": 20,
        })
        price = close_p
    return candles


def _build_fitted_model(feature_columns: list[str]) -> Pipeline:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, len(feature_columns)))
    y = np.array(["BUY", "SELL", "FLAT"] * 20)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", LogisticRegression(max_iter=200)),
    ])
    pipe.fit(X, y)
    return pipe


def _save_dummy_artifact(
    directory: Path,
    filename: str = "XAUUSD_M15_test-v1.joblib",
    *,
    feature_columns: list[str] | None = None,
    confidence_threshold: float = 0.0,
    strategy_mode: str = "trend",
    ranging_adx_max: float = 25.0,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    use_multitf: bool = False,
) -> Path:
    cols = feature_columns or ["atr_pct", "rsi_14", "close_vs_ema20_atr", "adx_14"]
    model = _build_fitted_model(cols)
    path = directory / filename
    joblib.dump({
        "model": model,
        "model_type": "logistic",
        "strategy_mode": strategy_mode,
        "ranging_adx_max": ranging_adx_max,
        "use_multitf": use_multitf,
        "confidence_threshold": confidence_threshold,
        "target_atr_multiple": 2.0,
        "stop_atr_multiple": 1.0,
        "session_start_hour": session_start_hour,
        "session_end_hour": session_end_hour,
        "feature_columns": cols,
        "training_range": ["2026-01-01T00:00:00+00:00", "2026-11-30T00:00:00+00:00"],
    }, path)
    return path


@pytest.fixture(autouse=True)
def _reset_cache():
    api_service.clear_model_cache()
    yield
    api_service.clear_model_cache()


def test_health_and_models_listing(tmp_path):
    _save_dummy_artifact(tmp_path, "XAUUSD_M15_test-v1.joblib")
    _save_dummy_artifact(tmp_path, "EURUSD_H1_test-v2.joblib")
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))

    health = client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["database"] in ("ok", "unavailable")
    assert health_data["model_count"] == 2

    models = client.get("/models", params={"instrument": "XAUUSD", "timeframe": "M15"})
    assert models.status_code == 200
    models_data = models.json()
    assert models_data["count"] == 1
    assert models_data["models"][0]["model_file"] == "XAUUSD_M15_test-v1.joblib"
    assert models_data["models"][0]["instrument"] == "XAUUSD"
    assert models_data["models"][0]["timeframe"] == "M15"


def test_predict_from_candles_stateless_option2(tmp_path):
    _save_dummy_artifact(tmp_path, "XAUUSD_M15_test-v1.joblib")
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))

    candles = _make_candles(130)
    resp = client.post("/predict", json={
        "instrument": "xauusd",
        "timeframe": "m15",
        "candles": candles,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["instrument"] == "XAUUSD"
    assert data["timeframe"] == "M15"
    assert data["model_file"] == "XAUUSD_M15_test-v1.joblib"
    assert data["source"] == "candles"
    assert data["direction"] in ("BUY", "SELL", "FLAT")
    assert data["atr_14"] > 0
    assert set(data["probabilities"].keys()) == {"BUY", "FLAT", "SELL"}
    assert pytest.approx(sum(data["probabilities"].values()), abs=1e-5) == 1.0
    if data["direction"] == "BUY":
        assert data["stop_loss"] < data["entry_price"] < data["take_profit"]
    elif data["direction"] == "SELL":
        assert data["take_profit"] < data["entry_price"] < data["stop_loss"]
    else:
        assert data["stop_loss"] is None and data["take_profit"] is None


def test_predict_from_candles_multitf_requires_and_aligns_higher_tf(tmp_path):
    _save_dummy_artifact(
        tmp_path,
        "XAUUSD_M15_multitf.joblib",
        feature_columns=["atr_pct", "rsi_14", "H1_adx_14"],
        use_multitf=True,
    )
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))
    base_candles = _make_candles(130, step_minutes=15)

    missing_htf = client.post("/predict", json={
        "instrument": "XAUUSD",
        "timeframe": "M15",
        "model_file": "XAUUSD_M15_multitf.joblib",
        "candles": base_candles,
    })
    assert missing_htf.status_code == 422
    assert "H1" in missing_htf.json()["detail"]

    h1_candles = _make_candles(60, step_minutes=60)
    ok_resp = client.post("/predict", json={
        "instrument": "XAUUSD",
        "timeframe": "M15",
        "model_file": "XAUUSD_M15_multitf.joblib",
        "candles": base_candles,
        "higher_timeframe_candles": {"H1": h1_candles},
    })
    assert ok_resp.status_code == 200
    assert ok_resp.json()["model_file"] == "XAUUSD_M15_multitf.joblib"


def test_predict_from_candles_ranging_regime_filter(tmp_path):
    _save_dummy_artifact(
        tmp_path,
        "XAUUSD_M15_ranging.joblib",
        feature_columns=["atr_pct", "rsi_14", "adx_14", "bb_pct_b"],
        strategy_mode="ranging",
        ranging_adx_max=0.1,  # Impossible ADX threshold -> forces FLAT if directional
        confidence_threshold=0.0,
    )
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))
    resp = client.post("/predict", json={
        "instrument": "XAUUSD",
        "timeframe": "M15",
        "candles": _make_candles(130),
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["strategy_mode"] == "ranging"
    assert data["direction"] == "FLAT"


def test_predict_latest_from_db_option1(tmp_path, monkeypatch):
    _save_dummy_artifact(tmp_path, "XAUUSD_M15_db.joblib")
    candles_df = pd.DataFrame(_make_candles(130))
    candles_df["candle_time"] = pd.to_datetime(candles_df["candle_time"], utc=True)

    monkeypatch.setattr(api_service, "load_feature_frames", lambda inst, tf, ver, **kw: candles_df.copy())
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))

    post_resp = client.post("/predict/latest", json={
        "instrument": "XAUUSD",
        "timeframe": "M15",
        "model_file": "XAUUSD_M15_db.joblib",
    })
    assert post_resp.status_code == 200
    post_data = post_resp.json()
    assert post_data["source"] == "database"
    assert post_data["model_file"] == "XAUUSD_M15_db.joblib"

    get_resp = client.get("/predict/latest", params={"instrument": "XAUUSD", "timeframe": "M15"})
    assert get_resp.status_code == 200
    assert get_resp.json()["source"] == "database"


def test_api_key_authentication_and_validation_errors(tmp_path):
    _save_dummy_artifact(tmp_path, "XAUUSD_M15_auth.joblib")
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key="super-secret"))

    # /health stays open
    assert client.get("/health").status_code == 200

    # Protected endpoints reject missing/wrong key
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401

    # Accepts X-API-Key and Bearer token
    assert client.get("/models", headers={"X-API-Key": "super-secret"}).status_code == 200
    assert client.get("/models", headers={"Authorization": "Bearer super-secret"}).status_code == 200

    # Invalid OHLC returns 422
    bad_ohlc = client.post(
        "/predict",
        headers={"X-API-Key": "super-secret"},
        json={
            "instrument": "XAUUSD",
            "timeframe": "M15",
            "candles": [{
                "candle_time": "2026-12-10T10:00:00Z",
                "open": 100.0,
                "high": 99.0,  # invalid: high < open & low
                "low": 101.0,
                "close": 100.5,
            }],
        },
    )
    assert bad_ohlc.status_code == 422

    # Path traversal in model_file rejected
    bad_path = client.post(
        "/predict",
        headers={"X-API-Key": "super-secret"},
        json={
            "instrument": "XAUUSD",
            "timeframe": "M15",
            "model_file": "../outside.joblib",
            "candles": _make_candles(30),
        },
    )
    assert bad_path.status_code == 422


def test_model_payload_cache_reuses_loaded_model(tmp_path, monkeypatch):
    artifact_path = _save_dummy_artifact(tmp_path, "XAUUSD_M15_cache.joblib")
    load_calls = 0
    real_load = joblib.load

    def counted_load(path):
        nonlocal load_calls
        load_calls += 1
        return real_load(path)

    monkeypatch.setattr(api_service.joblib, "load", counted_load)

    api_service.load_model_payload(artifact_path)
    api_service.load_model_payload(artifact_path)
    assert load_calls == 1


def test_openapi_schema_swagger_ui_and_export(tmp_path):
    client = TestClient(create_app(artifacts_dir=tmp_path, api_key=""))

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "SwaggerUIBundle" in docs_resp.text

    redoc_resp = client.get("/redoc")
    assert redoc_resp.status_code == 200

    spec_resp = client.get("/openapi.json")
    assert spec_resp.status_code == 200
    spec = spec_resp.json()
    assert spec["info"]["title"] == "MAQTIS Prediction API"
    assert spec["openapi"].startswith("3.")
    assert {"/health", "/models", "/predict/latest", "/predict"}.issubset(spec["paths"].keys())
    schemes = spec["components"]["securitySchemes"]
    assert "APIKeyHeader" in schemes
    assert "HTTPBearer" in schemes

    json_out = tmp_path / "openapi.json"
    yaml_out = tmp_path / "openapi.yaml"
    exported = export_openapi(json_path=json_out, yaml_path=yaml_out)
    assert json_out.is_file()
    assert yaml_out.is_file()
    assert exported["info"]["title"] == "MAQTIS Prediction API"

