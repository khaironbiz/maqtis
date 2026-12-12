from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:CHANGE_ME@localhost:5432/maqtis"
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    mt5_path: str | None = None
    mt5_symbol: str = "XAUUSD"
    mt5_timeframe: str = "M15"
    log_level: str = "INFO"
    execution_mode: str = "DATA_ONLY"
    live_execution_enabled: bool = False
    live_operator_approval: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    api_key: str | None = None
    api_artifacts_dir: str = "artifacts"
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("mt5_login", mode="before")
    @classmethod
    def empty_login_is_none(cls, value):
        if value == "":
            return None
        return value

settings = Settings()
