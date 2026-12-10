import os

from src.config import Settings


def test_empty_mt5_login_is_none():
    os.environ["MT5_LOGIN"] = ""
    settings = Settings()
    assert settings.mt5_login is None
