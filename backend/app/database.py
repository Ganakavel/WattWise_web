import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import bcrypt

from app.config import settings

_initialized_db_paths: set[str] = set()
_initializing_db_paths: set[str] = set()


def get_db_path() -> str:
    env_db = os.environ.get("DATABASE_PATH", "").strip()
    if env_db:
        path = Path(env_db)
    elif os.environ.get("VERCEL"):
        path = Path("/tmp/wattwise.db")
    else:
        path = Path(settings.DATABASE_PATH)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    if (
        (db_path not in _initialized_db_paths or not os.path.exists(db_path))
        and db_path not in _initializing_db_paths
    ):
        init_db()
    conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    db_path = get_db_path()
    if db_path in _initializing_db_paths:
        return
    _initializing_db_paths.add(db_path)
    try:
        _run_init_schema(db_path)
        _initialized_db_paths.add(db_path)
    finally:
        _initializing_db_paths.discard(db_path)


def _run_init_schema(_db_path: str) -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                home_name TEXT NOT NULL DEFAULT 'My Tamil Nadu Home',
                electricity_provider TEXT NOT NULL DEFAULT 'TNEB / TANGEDCO',
                city TEXT NOT NULL DEFAULT 'Chennai',
                latitude REAL NOT NULL DEFAULT 13.0827,
                longitude REAL NOT NULL DEFAULT 80.2707,
                cycle_days INTEGER NOT NULL DEFAULT 60,
                monthly_budget_target REAL,
                target_units REAL,
                correction_factor REAL NOT NULL DEFAULT 1.0,
                meter_api_key TEXT UNIQUE NOT NULL,
                smart_meter_id TEXT NOT NULL DEFAULT 'ESP32-PZEM-001',
                phone_number TEXT NOT NULL DEFAULT '',
                sms_alerts_enabled INTEGER NOT NULL DEFAULT 1,
                voltage_high_limit REAL NOT NULL DEFAULT 255.0,
                voltage_low_limit REAL NOT NULL DEFAULT 185.0,
                watts_spike_limit REAL NOT NULL DEFAULT 3000.0,
                show_rupees INTEGER NOT NULL DEFAULT 1,
                reduce_animations INTEGER NOT NULL DEFAULT 0,
                dark_mode INTEGER NOT NULL DEFAULT 0,
                profile_image TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tariff_slabs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                from_unit INTEGER NOT NULL,
                to_unit INTEGER,
                rate_per_kwh REAL NOT NULL,
                fixed_charge REAL NOT NULL DEFAULT 0.0,
                label TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                invoice_id TEXT NOT NULL DEFAULT '',
                units REAL NOT NULL,
                billing_days INTEGER NOT NULL,
                amount REAL NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS appliances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                watts REAL NOT NULL,
                is_essential INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                watts REAL NOT NULL,
                voltage REAL NOT NULL DEFAULT 230.0,
                current REAL NOT NULL DEFAULT 0.0,
                pf REAL NOT NULL DEFAULT 0.95,
                kwh_total REAL NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'esp32',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_telemetry_user_ts
                ON telemetry(user_id, timestamp);

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'warning',
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                is_resolved INTEGER NOT NULL DEFAULT 0,
                resolved_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS schedule_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                rule_date TEXT,
                appliance_name TEXT NOT NULL,
                action_text TEXT NOT NULL,
                rule_type TEXT NOT NULL DEFAULT 'custom',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS coach_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS sms_notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                alert_id INTEGER,
                phone_number TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'simulated',
                status TEXT NOT NULL DEFAULT 'simulated',
                provider_sid TEXT NOT NULL DEFAULT '',
                error_detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE SET NULL
            );
            """
        )

        # Safe additive migrations for existing SQLite databases
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        migrations = [
            ("phone_number", "TEXT NOT NULL DEFAULT ''"),
            ("sms_alerts_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("voltage_high_limit", "REAL NOT NULL DEFAULT 255.0"),
            ("voltage_low_limit", "REAL NOT NULL DEFAULT 185.0"),
            ("watts_spike_limit", "REAL NOT NULL DEFAULT 3000.0"),
            ("profile_image", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")

        # Seed a default user automatically on fresh serverless DB startup when empty
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            ist = timezone(timedelta(hours=5, minutes=30))
            now_iso = datetime.now(ist).isoformat(timespec="seconds")
            pw_hash = bcrypt.hashpw(b"WattWise@123", bcrypt.gensalt()).decode("utf-8")
            conn.execute(
                """
                INSERT INTO users (
                    email, password_hash, full_name, home_name, city,
                    meter_api_key, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "demo@wattwise.in",
                    pw_hash,
                    "WattWise Home",
                    "Chennai Smart Home",
                    "Chennai",
                    f"ww_{secrets.token_hex(16)}",
                    now_iso,
                ),
            )
