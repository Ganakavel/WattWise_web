import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_secret_key() -> str:
    return (
        os.environ.get("SECRET_KEY")
        or os.environ.get("JWT_SECRET")
        or "wattwise-default-secret-key"
    ).strip()


def _resolve_database_path() -> str:
    env_db = os.environ.get("DATABASE_PATH", "").strip()
    if env_db:
        return env_db
    if os.environ.get("VERCEL"):
        # Vercel serverless code directories are read-only; /tmp is writable.
        return "/tmp/wattwise.db"
    return str(BASE_DIR / "wattwise.db")


def _resolve_cors_origins() -> list[str]:
    origins = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]
    for env_host in (
        os.getenv("VERCEL_URL", "").strip(),
        os.getenv("VERCEL_PROJECT_PRODUCTION_URL", "").strip(),
    ):
        if env_host:
            https_origin = f"https://{env_host.removeprefix('https://').removeprefix('http://')}"
            if https_origin not in origins:
                origins.append(https_origin)
    return origins


class Settings:
    """Application configuration loaded from environment variables."""

    SECRET_KEY: str = _resolve_secret_key()
    JWT_SECRET: str = SECRET_KEY
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24 * 7)))

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

    # Twilio SMS credentials (strictly via backend/.env)
    TWILIO_ACCOUNT_SID: str = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    TWILIO_AUTH_TOKEN: str = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    TWILIO_FROM_NUMBER: str = os.getenv("TWILIO_FROM_NUMBER", "").strip()

    DATABASE_PATH: str = _resolve_database_path()
    CORS_ORIGINS: list[str] = _resolve_cors_origins()


settings = Settings()
