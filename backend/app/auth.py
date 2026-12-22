import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings
from app.database import get_db

IST = timezone(timedelta(hours=5, minutes=30))
bearer_scheme = HTTPBearer(auto_error=False)


def now_ist_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(
    user_id: int,
    email: str,
    full_name: str = "WattWise User",
    home_name: str = "My Tamil Nadu Home",
    city: str = "Chennai",
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "name": full_name,
        "home": home_name,
        "city": city,
        "iat": now,
        "exp": now + timedelta(minutes=settings.JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(
            token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM]
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        ) from exc


def get_user_by_id(user_id: int) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict:
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    payload = decode_access_token(credentials.credentials)
    user_id = int(payload["sub"])
    user = get_user_by_id(user_id)
    if not user and os.getenv("VERCEL") and payload.get("email"):
        # Serverless /tmp SQLite can start fresh after a cold start; rehydrate from verified JWT claims.
        email = str(payload["email"]).strip().lower()
        with get_db() as conn:
            existing = conn.execute(
                "SELECT * FROM users WHERE email = ?", (email,)
            ).fetchone()
            if existing:
                user = dict(existing)
            else:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, email, password_hash, full_name, home_name, city,
                        meter_api_key, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        email,
                        hash_password(secrets.token_urlsafe(16)),
                        str(payload.get("name") or "WattWise User"),
                        str(payload.get("home") or "My Tamil Nadu Home"),
                        str(payload.get("city") or "Chennai"),
                        f"ww_{secrets.token_hex(16)}",
                        now_ist_iso(),
                    ),
                )
        if not user:
            user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    return user


def get_user_by_meter_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")
) -> dict:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE meter_api_key = ?", (x_api_key.strip(),)
        ).fetchone()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid meter API key",
        )
    return dict(row)
