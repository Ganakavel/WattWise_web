import asyncio
import csv
import io
import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.auth import (
    IST,
    create_access_token,
    decode_access_token,
    get_current_user,
    get_user_by_id,
    get_user_by_meter_api_key,
    hash_password,
    now_ist_iso,
    verify_password,
)
from app.config import settings
from app.database import get_db, init_db
from app.schemas import (
    ApplianceCreateRequest,
    ApplianceUpdateRequest,
    BillCreateRequest,
    CoachChatRequest,
    LoginRequest,
    RegisterRequest,
    ScheduleRuleCreateRequest,
    SettingsUpdateRequest,
    SimulateVoltageAlertRequest,
    TariffSlabsUpdateRequest,
    TelemetryIngestRequest,
    TestSmsRequest,
)
from app.services.energy_engine import (
    calibrate_appliances,
    compute_bill_daily_avg,
    compute_daily_status,
    compute_prediction,
    generate_rule_based_tips,
)
from app.services.gemini_service import (
    ask_ai_coach,
    extract_bill_with_gemini,
    generate_ai_insights,
)
from app.services.sms_service import (
    get_sms_provider_status,
    normalize_phone_number,
    send_sms_notification,
)
from app.services.weather_service import fetch_weather_schedule

TAMIL_NADU_CITIES: dict[str, tuple[float, float]] = {
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Madurai": (9.9252, 78.1198),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Salem": (11.6643, 78.1460),
    "Tirunelveli": (8.7139, 77.7567),
    "Vellore": (12.9165, 79.1325),
    "Erode": (11.3410, 77.7172),
    "Thoothukudi": (8.7642, 78.1348),
    "Thanjavur": (10.7870, 79.1378),
}


class LiveConnectionManager:
    def __init__(self) -> None:
        self.connections: dict[int, list[WebSocket]] = {}

    async def connect(self, user_id: int, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.setdefault(user_id, []).append(ws)

    def disconnect(self, user_id: int, ws: WebSocket) -> None:
        conns = self.connections.get(user_id, [])
        if ws in conns:
            conns.remove(ws)

    async def broadcast_to_user(self, user_id: int, payload: dict[str, Any]) -> None:
        conns = list(self.connections.get(user_id, []))
        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(user_id, ws)


ws_manager = LiveConnectionManager()


_ONE_MIN_TEMPLATE_CACHE: list[dict[str, Any]] = []


def _load_1min_template() -> list[dict[str, Any]]:
    if _ONE_MIN_TEMPLATE_CACHE:
        return _ONE_MIN_TEMPLATE_CACHE
    min_csv = (
        Path(__file__).resolve().parents[2]
        / "sample_dataset"
        / "sample_1min_telemetry_2026-12-18.csv"
    )
    if not min_csv.exists():
        return []
    with min_csv.open("r", encoding="utf-8") as mf:
        rows = list(csv.DictReader(mf))
    if not rows:
        return []
    base_kwh = float(rows[0]["kwh_total"])
    for r in rows:
        ts = r["timestamp"].strip()
        _ONE_MIN_TEMPLATE_CACHE.append(
            {
                "hhmm": ts[11:16],
                "hhmmss": ts[11:],
                "watts": round(float(r["watts"]), 1),
                "volts": round(float(r["volts"]), 1),
                "amps": round(float(r["amps"]), 2),
                "delta_kwh": round(float(r["kwh_total"]) - base_kwh, 4),
            }
        )
    return _ONE_MIN_TEMPLATE_CACHE


def _catch_up_home_meter(user_id: int) -> bool:
    """
    Keep built-in home_meter telemetry continuous up to the current IST minute
    so Live Usage charts and current power never freeze at an earlier hour.
    Never modifies real ESP32 hardware, simulator, or CSV streams.
    """
    template = _load_1min_template()
    if not template:
        return False

    now_dt = datetime.now(IST)
    today_str = now_dt.strftime("%Y-%m-%d")
    now_hhmm = now_dt.strftime("%H:%M")
    now_iso = now_dt.isoformat(timespec="seconds")

    with get_db() as conn:
        latest = conn.execute(
            """
            SELECT timestamp, kwh_total, source FROM telemetry
            WHERE user_id = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()
        if not latest or latest["source"] not in ("home_meter", "home_history"):
            return False

        latest_ts = str(latest["timestamp"])
        latest_day = latest_ts[:10]
        latest_hhmm = latest_ts[11:16] if len(latest_ts) >= 16 else "00:00"

        if latest_day > today_str or (latest_day == today_str and latest_hhmm >= now_hhmm):
            return False

        rows_to_add: list[tuple[Any, ...]] = []

        if latest_day == today_str:
            before_today = conn.execute(
                """
                SELECT kwh_total FROM telemetry
                WHERE user_id = ? AND substr(timestamp, 1, 10) < ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
                """,
                (user_id, today_str),
            ).fetchone()
            midnight_kwh = (
                float(before_today["kwh_total"])
                if before_today is not None
                else float(latest["kwh_total"])
            )
            for m in template:
                if latest_hhmm < m["hhmm"] <= now_hhmm:
                    rows_to_add.append(
                        (
                            user_id,
                            f"{today_str}T{m['hhmmss']}",
                            m["watts"],
                            m["volts"],
                            m["amps"],
                            0.96,
                            round(midnight_kwh + m["delta_kwh"], 3),
                            1,
                            "home_meter",
                            now_iso,
                        )
                    )
        else:
            # Fill any remaining minutes on latest_day plus intermediate days, then today up to now
            kwh_cursor = float(latest["kwh_total"])
            # Close out latest_day at end-of-day baseline (+remaining delta)
            last_template_delta = template[-1]["delta_kwh"]
            curr_template_delta = 0.0
            for m in template:
                if m["hhmm"] <= latest_hhmm:
                    curr_template_delta = m["delta_kwh"]
            if latest["source"] == "home_meter":
                rem = max(0.0, last_template_delta - curr_template_delta)
                if rem > 0.001:
                    kwh_cursor = round(kwh_cursor + rem, 3)
                    rows_to_add.append(
                        (
                            user_id,
                            f"{latest_day}T23:59:00+05:30",
                            template[-1]["watts"],
                            template[-1]["volts"],
                            template[-1]["amps"],
                            0.96,
                            kwh_cursor,
                            1,
                            "home_history",
                            now_iso,
                        )
                    )
            d_ptr = datetime.strptime(latest_day, "%Y-%m-%d").date() + timedelta(days=1)
            today_date = now_dt.date()
            while d_ptr < today_date:
                kwh_cursor = round(kwh_cursor + last_template_delta, 3)
                rows_to_add.append(
                    (
                        user_id,
                        f"{d_ptr.isoformat()}T23:55:00+05:30",
                        316.7,
                        230.4,
                        1.41,
                        0.96,
                        kwh_cursor,
                        1,
                        "home_history",
                        now_iso,
                    )
                )
                d_ptr += timedelta(days=1)

            midnight_kwh = kwh_cursor
            for m in template:
                if m["hhmm"] <= now_hhmm:
                    rows_to_add.append(
                        (
                            user_id,
                            f"{today_str}T{m['hhmmss']}",
                            m["watts"],
                            m["volts"],
                            m["amps"],
                            0.96,
                            round(midnight_kwh + m["delta_kwh"], 3),
                            1,
                            "home_meter",
                            now_iso,
                        )
                    )

        if not rows_to_add:
            return False

        conn.executemany(
            """
            INSERT INTO telemetry (
                user_id, timestamp, watts, voltage, current, pf, kwh_total,
                is_simulated, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_add,
        )
        return True


async def _live_meter_broadcast_loop() -> None:
    try:
        while True:
            await asyncio.sleep(15)
            user_ids = list(ws_manager.connections.keys())
            for uid in user_ids:
                if not ws_manager.connections.get(uid):
                    continue
                try:
                    updated = _catch_up_home_meter(uid)
                    if updated:
                        user = get_user_by_id(uid)
                        if user:
                            _, bills, _ = _fetch_user_bundle(uid)
                            summary = _compute_telemetry_summary(user, bills)
                            await ws_manager.broadcast_to_user(
                                uid, {"type": "telemetry_update", "summary": summary}
                            )
                except Exception:
                    continue
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    ticker_task = (
        None if os.getenv("VERCEL") else asyncio.create_task(_live_meter_broadcast_loop())
    )
    try:
        yield
    finally:
        if ticker_task is not None:
            ticker_task.cancel()
            try:
                await ticker_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="WattWise API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _serialize_user(user: dict) -> dict[str, Any]:
    return {
        "id": user["id"],
        "email": user["email"],
        "full_name": user["full_name"],
        "home_name": user["home_name"],
        "electricity_provider": user["electricity_provider"],
        "city": user["city"],
        "latitude": user["latitude"],
        "longitude": user["longitude"],
        "cycle_days": user["cycle_days"],
        "monthly_budget_target": user["monthly_budget_target"],
        "target_units": user["target_units"],
        "correction_factor": user["correction_factor"],
        "meter_api_key": user["meter_api_key"],
        "smart_meter_id": user["smart_meter_id"],
        "phone_number": user.get("phone_number", ""),
        "sms_alerts_enabled": bool(user.get("sms_alerts_enabled", 1)),
        "voltage_high_limit": float(user.get("voltage_high_limit") or 255.0),
        "voltage_low_limit": float(user.get("voltage_low_limit") or 185.0),
        "watts_spike_limit": float(user.get("watts_spike_limit") or 3000.0),
        "show_rupees": bool(user["show_rupees"]),
        "reduce_animations": bool(user["reduce_animations"]),
        "dark_mode": bool(user["dark_mode"]),
        "profile_image": user.get("profile_image") or "",
        "created_at": user["created_at"],
    }


def _fetch_user_bundle(user_id: int) -> tuple[list[dict], list[dict], list[dict]]:
    with get_db() as conn:
        slabs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM tariff_slabs WHERE user_id = ? ORDER BY from_unit ASC",
                (user_id,),
            ).fetchall()
        ]
        bills = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM bills WHERE user_id = ? ORDER BY end_date DESC, id DESC",
                (user_id,),
            ).fetchall()
        ]
        appliances = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM appliances WHERE user_id = ? ORDER BY watts DESC, id DESC",
                (user_id,),
            ).fetchall()
        ]
    return slabs, bills, appliances


def _compute_telemetry_summary(user: dict, bills: list[dict]) -> dict[str, Any]:
    user_id = user["id"]
    _catch_up_home_meter(user_id)
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    with get_db() as conn:
        recent = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM telemetry
                WHERE user_id = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 120
                """,
                (user_id,),
            ).fetchall()
        ]
        latest = recent[0] if recent else None
        active_day = (
            latest["timestamp"][:10]
            if latest and len(str(latest["timestamp"])) >= 10
            else today_str
        )

        today_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM telemetry
                WHERE user_id = ? AND substr(timestamp, 1, 10) = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (user_id, today_str),
            ).fetchall()
        ]
        target_day = today_str if today_rows else active_day
        if not today_rows and latest is not None:
            today_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM telemetry
                    WHERE user_id = ? AND substr(timestamp, 1, 10) = ?
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (user_id, target_day),
                ).fetchall()
            ]

        # Baseline midnight reading: last reading BEFORE target_day, or first reading of target_day
        before_today = conn.execute(
            """
            SELECT kwh_total FROM telemetry
            WHERE user_id = ? AND substr(timestamp, 1, 10) < ?
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
            """,
            (user_id, target_day),
        ).fetchone()

        # Daily totals grouped by date for up to 36 days (+1 optional anchor row)
        all_recent_days = [
            dict(r)
            for r in conn.execute(
                """
                SELECT substr(timestamp, 1, 10) as day,
                       MIN(kwh_total) as min_kwh,
                       MAX(kwh_total) as max_kwh,
                       AVG(watts) as avg_watts,
                       MAX(watts) as peak_watts,
                       MAX(is_simulated) as has_simulated,
                       MAX(source) as day_source,
                       COUNT(*) as readings_count
                FROM telemetry
                WHERE user_id = ?
                GROUP BY substr(timestamp, 1, 10)
                ORDER BY day DESC
                LIMIT 37
                """,
                (user_id,),
            ).fetchall()
        ]

    today_daily_units: Optional[float] = None
    midnight_kwh: Optional[float] = None

    if today_rows:
        latest_kwh = float(today_rows[-1]["kwh_total"])
        midnight_kwh = (
            float(before_today["kwh_total"])
            if before_today is not None
            else float(today_rows[0]["kwh_total"])
        )
        today_daily_units = round(max(0.0, latest_kwh - midnight_kwh), 3)

    bills_desc = sorted(bills, key=lambda b: b["end_date"], reverse=True)
    baseline_daily_avg = compute_bill_daily_avg(bills_desc[0]) if bills_desc else None

    # Load hourly usual-day lookup if present in sample_dataset
    usual_hourly_map: dict[str, int] = {}
    hourly_csv_path = Path(__file__).resolve().parents[2] / "sample_dataset" / "sample_hourly_comparison.csv"
    if hourly_csv_path.exists():
        try:
            with hourly_csv_path.open("r", encoding="utf-8") as hf:
                for hr_row in csv.DictReader(hf):
                    h_lbl = (hr_row.get("hour") or "").strip()
                    u_val = hr_row.get("avg_watts_usual_day")
                    if h_lbl and u_val:
                        usual_hourly_map[h_lbl] = int(float(u_val))
        except Exception:
            usual_hourly_map = {}

    # Prorate usual baseline up to the current clock time when evaluating an in-progress day
    effective_baseline = baseline_daily_avg
    if (
        baseline_daily_avg is not None
        and today_daily_units is not None
        and target_day == today_str
        and today_rows
    ):
        last_ts = str(today_rows[-1]["timestamp"])
        try:
            last_hr = int(last_ts[11:13])
            last_min = int(last_ts[14:16])
            mins_elapsed = max(15, last_hr * 60 + last_min)
        except Exception:
            mins_elapsed = 1440
        if mins_elapsed < 1380:
            if len(usual_hourly_map) == 24:
                total_u = max(1.0, float(sum(usual_hourly_map.values())))
                partial_u = sum(
                    float(usual_hourly_map.get(f"{h:02d}:00", 0))
                    for h in range(last_hr)
                ) + float(usual_hourly_map.get(f"{last_hr:02d}:00", 0)) * (last_min / 60.0)
                frac = max(0.02, min(1.0, partial_u / total_u))
            else:
                frac = max(0.02, min(1.0, mins_elapsed / 1440.0))
            effective_baseline = round(baseline_daily_avg * frac, 3)

    daily_status = compute_daily_status(today_daily_units, effective_baseline)
    daily_status["full_day_baseline"] = baseline_daily_avg

    daily_history = []
    ordered_days = list(reversed(all_recent_days))
    prev_end_kwh: Optional[float] = None
    if len(ordered_days) > 36:
        first_d = ordered_days[0]
        if (
            int(first_d["readings_count"]) == 1
            and abs(float(first_d["max_kwh"]) - float(first_d["min_kwh"])) < 0.001
        ):
            prev_end_kwh = float(first_d["max_kwh"])
            ordered_days = ordered_days[1:]

    for d in ordered_days:
        if prev_end_kwh is not None:
            daily_kwh = round(max(0.0, float(d["max_kwh"]) - prev_end_kwh), 2)
        elif int(d["readings_count"]) == 1 and d.get("day_source") == "csv":
            inferred = round((float(d["avg_watts"]) * 24.0) / 1000.0, 2)
            daily_kwh = inferred if float(d["max_kwh"]) >= inferred - 0.05 else 0.0
        else:
            daily_kwh = round(max(0.0, float(d["max_kwh"]) - float(d["min_kwh"])), 2)
        prev_end_kwh = float(d["max_kwh"])
        daily_history.append(
            {
                "day": d["day"],
                "daily_units": daily_kwh,
                "avg_watts": round(float(d["avg_watts"]), 1),
                "peak_watts": round(float(d["peak_watts"]), 1),
                "is_simulated": bool(d["has_simulated"]),
                "readings_count": d["readings_count"],
            }
        )
    daily_history = daily_history[-36:]

    today_curve_rows = today_rows if today_rows else list(reversed(recent[:24]))
    hourly_mode = "measured"
    if len(today_curve_rows) > 10:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in today_curve_rows:
            ts_str = str(r["timestamp"])
            hr_key = ts_str[11:13] if len(ts_str) >= 13 else "00"
            buckets.setdefault(hr_key, []).append(r)

        hour_keys = (
            [f"{h:02d}" for h in range(24)]
            if len(usual_hourly_map) == 24
            else sorted(buckets.keys())
        )
        hourly_rows = []
        last_known_kwh = midnight_kwh or 0.0
        for hr_key in hour_keys:
            label = f"{hr_key}:00"
            uw = usual_hourly_map.get(label)
            grp = buckets.get(hr_key)
            if grp:
                avg_w = sum(float(x["watts"]) for x in grp) / len(grp)
                avg_v = sum(float(x["voltage"]) for x in grp) / len(grp)
                last_item = grp[-1]
                last_known_kwh = round(float(last_item["kwh_total"]), 3)
                hourly_rows.append(
                    {
                        "timestamp": f"{target_day}T{hr_key}:00:00+05:30",
                        "time_label": label,
                        "watts": round(avg_w, 1),
                        "usual_watts": uw,
                        "usual_range": [round(uw * 0.84), round(uw * 1.16)] if uw is not None else None,
                        "kwh_total": last_known_kwh,
                        "voltage": round(avg_v, 1),
                        "is_simulated": any(bool(x["is_simulated"]) for x in grp),
                        "source": last_item["source"],
                    }
                )
            else:
                hourly_rows.append(
                    {
                        "timestamp": f"{target_day}T{hr_key}:00:00+05:30",
                        "time_label": label,
                        "watts": None,
                        "usual_watts": uw,
                        "usual_range": [round(uw * 0.84), round(uw * 1.16)] if uw is not None else None,
                        "kwh_total": last_known_kwh,
                        "voltage": 230.0,
                        "is_simulated": False,
                        "source": "forecast_band",
                    }
                )
        formatted_recent = hourly_rows
    elif (
        len(today_curve_rows) == 1
        and today_curve_rows[0].get("source") == "csv"
        and usual_hourly_map
        and today_daily_units
    ):
        hourly_mode = "estimated_from_daily"
        usual_sum = max(1.0, float(sum(usual_hourly_map.values())))
        scale = (today_daily_units * 1000.0) / usual_sum
        base_kwh = midnight_kwh if midnight_kwh is not None else 0.0
        running_kwh = base_kwh
        formatted_recent = []
        for label, uw in sorted(usual_hourly_map.items()):
            est_w = round(uw * scale, 1)
            running_kwh = round(running_kwh + est_w / 1000.0, 3)
            formatted_recent.append(
                {
                    "timestamp": f"{target_day}T{label}:00+05:30",
                    "time_label": label,
                    "watts": est_w,
                    "usual_watts": uw,
                    "usual_range": [round(uw * 0.84), round(uw * 1.16)],
                    "kwh_total": running_kwh,
                    "voltage": 230.0,
                    "is_simulated": bool(today_curve_rows[0]["is_simulated"]),
                    "source": "daily_csv_profile",
                }
            )
    else:
        formatted_recent = []
        for r in today_curve_rows:
            hr_lbl = (r["timestamp"][11:13] + ":00") if len(str(r["timestamp"])) >= 13 else ""
            uw = usual_hourly_map.get(hr_lbl)
            formatted_recent.append(
                {
                    "timestamp": r["timestamp"],
                    "time_label": r["timestamp"][11:16] if len(r["timestamp"]) >= 16 else r["timestamp"],
                    "watts": round(float(r["watts"]), 1),
                    "usual_watts": uw,
                    "usual_range": [round(uw * 0.84), round(uw * 1.16)] if uw is not None else None,
                    "kwh_total": round(float(r["kwh_total"]), 3),
                    "voltage": round(float(r["voltage"]), 1),
                    "is_simulated": bool(r["is_simulated"]),
                    "source": r["source"],
                }
            )

    return {
        "latest": (
            {
                "id": latest["id"],
                "timestamp": latest["timestamp"],
                "watts": round(float(latest["watts"]), 1),
                "voltage": round(float(latest["voltage"]), 1),
                "current": round(float(latest["current"]), 2),
                "pf": round(float(latest["pf"]), 2),
                "kwh_total": round(float(latest["kwh_total"]), 3),
                "is_simulated": bool(latest["is_simulated"]),
                "source": latest["source"],
            }
            if latest
            else None
        ),
        "midnight_kwh": round(midnight_kwh, 3) if midnight_kwh is not None else None,
        "today_daily_units": today_daily_units,
        "daily_status": daily_status,
        "hourly_mode": hourly_mode,
        "recent_readings": formatted_recent,
        "daily_history": daily_history,
        "has_simulated": any(bool(r["is_simulated"]) for r in recent),
    }


def _create_alert_if_new(
    user_id: int, category: str, severity: str, title: str, message: str
) -> tuple[int, bool]:
    with get_db() as conn:
        existing = conn.execute(
            """
            SELECT id FROM alerts
            WHERE user_id = ? AND category = ? AND title = ? AND is_resolved = 0
            LIMIT 1
            """,
            (user_id, category, title),
        ).fetchone()
        if not existing:
            cur = conn.execute(
                """
                INSERT INTO alerts (user_id, category, severity, title, message, is_resolved, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (user_id, category, severity, title, message, now_ist_iso()),
            )
            return int(cur.lastrowid), True
        return int(existing["id"]), False


def _resolve_alert_thresholds(user: dict) -> tuple[float, float, float]:
    """
    Use user-configured thresholds when valid, falling back to realistic
    Indian domestic defaults (185 V low, 255 V high, 3000 W spike).
    """
    raw_low = user.get("voltage_low_limit")
    raw_high = user.get("voltage_high_limit")
    raw_spike = user.get("watts_spike_limit")
    low_v = float(raw_low) if raw_low is not None and float(raw_low) >= 100.0 else 185.0
    high_v = float(raw_high) if raw_high is not None and float(raw_high) >= 210.0 else 255.0
    spike_w = float(raw_spike) if raw_spike is not None and float(raw_spike) >= 500.0 else 3000.0
    return low_v, high_v, spike_w


async def _evaluate_voltage_and_usage_alerts(
    user: dict,
    watts: float,
    voltage: float,
    is_simulated: bool,
    summary: dict[str, Any],
    appliances: list[dict],
) -> list[dict[str, Any]]:
    sms_results: list[dict[str, Any]] = []
    low_v, high_v, spike_w = _resolve_alert_thresholds(user)
    top_apps = sorted(
        [a for a in appliances if float(a.get("watts") or 0) > 0],
        key=lambda a: float(a["watts"]),
        reverse=True,
    )[:2]
    app_summary = (
        ", ".join(f"{a['name']} ({float(a['watts']):.0f}W)" for a in top_apps)
        if top_apps
        else "connected home appliances"
    )
    home_label = user.get("home_name") or "WattWise Home"

    if voltage > high_v:
        title = f"High voltage surge detected ({voltage:.1f} V)"
        msg = (
            f"Live voltage reached {voltage:.1f} V (limit {high_v:.0f} V) with {watts:.0f} W load "
            f"({'simulated' if is_simulated else 'hardware'}). Protect appliances: {app_summary}."
        )
        alert_id, is_new = _create_alert_if_new(
            user["id"], "voltage_alert", "critical", title, msg
        )
        if is_new:
            sms_body = (
                f"WattWise ALERT ({home_label}): High voltage {voltage:.1f}V "
                f"(above {high_v:.0f}V) at {watts:.0f}W draw. Check/switch off {app_summary}."
            )
            sms_results.append(
                await send_sms_notification(user, "voltage_alert", sms_body, alert_id=alert_id)
            )
    elif 0 < voltage < low_v:
        title = f"Low voltage / brownout detected ({voltage:.1f} V)"
        msg = (
            f"Live voltage dropped to {voltage:.1f} V (min {low_v:.0f} V) with {watts:.0f} W load "
            f"({'simulated' if is_simulated else 'hardware'}). Compressor/motor loads at risk: {app_summary}."
        )
        alert_id, is_new = _create_alert_if_new(
            user["id"], "voltage_alert", "warning", title, msg
        )
        if is_new:
            sms_body = (
                f"WattWise ALERT ({home_label}): Low voltage {voltage:.1f}V "
                f"(below {low_v:.0f}V) at {watts:.0f}W draw. Protect appliances: {app_summary}."
            )
            sms_results.append(
                await send_sms_notification(user, "voltage_alert", sms_body, alert_id=alert_id)
            )

    ds = summary["daily_status"]
    if ds["status"] == "High":
        title = f"Today's usage is High (+{ds['pct_diff']}% vs bill avg)"
        msg = (
            f"Today's consumption ({ds['today_daily_units']} kWh) is more than 20% above "
            f"your bill daily average ({ds['baseline_daily_avg']} kWh/day)."
        )
        alert_id, is_new = _create_alert_if_new(
            user["id"], "high_usage", "warning", title, msg
        )
        if is_new:
            sms_body = (
                f"WattWise Usage Alert ({home_label}): Today {ds['today_daily_units']} kWh "
                f"(+{ds['pct_diff']}% vs {ds['baseline_daily_avg']} kWh/day avg) at {voltage:.1f}V."
            )
            sms_results.append(
                await send_sms_notification(user, "high_usage", sms_body, alert_id=alert_id)
            )

    if watts >= spike_w:
        title = f"High load spike detected ({watts:.0f} W)"
        msg = (
            f"Live meter recorded {watts:.0f} W (limit {spike_w:.0f} W) at {voltage:.1f} V "
            f"({'simulated' if is_simulated else 'hardware'}). Top loads: {app_summary}."
        )
        alert_id, is_new = _create_alert_if_new(
            user["id"], "spike", "critical", title, msg
        )
        if is_new:
            sms_body = (
                f"WattWise Peak Alert ({home_label}): {watts:.0f}W load spike at {voltage:.1f}V "
                f"(limit {spike_w:.0f}W). Heavy loads: {app_summary}."
            )
            sms_results.append(
                await send_sms_notification(user, "spike", sms_body, alert_id=alert_id)
            )

    return sms_results


def _evaluate_slab_guard_alert(user: dict) -> None:
    slabs, bills, _ = _fetch_user_bundle(user["id"])
    pred = compute_prediction(bills, int(user["cycle_days"]), slabs)
    if not pred["has_prediction"]:
        return
    bc = pred["bill_calculation"]
    if not bc["slabs_configured"]:
        return
    if bc["slab_crossed"] or bc["slab_warning"]:
        curr = bc.get("current_slab") or {}
        nxt = bc.get("next_slab")
        pred_units = pred["predicted_units"]
        if bc["slab_crossed"]:
            title = f"Slab Guard: Predicted {pred_units:.0f} kWh enters {curr.get('label', 'higher slab')}"
            msg = (
                f"Your predicted cycle consumption ({pred_units:.1f} kWh) crosses into "
                f"{curr.get('label', 'a higher slab')} at ₹{curr.get('rate_per_kwh', 0):.2f}/kWh. "
                "Review rule-based tips to stay in a lower slab."
            )
            _create_alert_if_new(user["id"], "slab_warning", "warning", title, msg)
        elif nxt:
            rem = bc.get("units_to_next_slab", 0)
            title = f"Slab Guard: {rem:.1f} kWh away from {nxt.get('label', 'next slab')}"
            msg = (
                f"Predicted usage ({pred_units:.1f} kWh) is approaching {nxt.get('label')} "
                f"(₹{nxt.get('rate_per_kwh', 0):.2f}/kWh)."
            )
            _create_alert_if_new(user["id"], "slab_warning", "warning", title, msg)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "wattwise-api"}


@app.get("/api/cities")
def list_tamil_nadu_cities() -> dict[str, Any]:
    return {
        "cities": [
            {"name": name, "latitude": lat, "longitude": lon}
            for name, (lat, lon) in TAMIL_NADU_CITIES.items()
        ]
    }


@app.post("/api/auth/register")
def register(req: RegisterRequest) -> dict[str, Any]:
    email = req.email.strip().lower()
    lat, lon = TAMIL_NADU_CITIES.get(req.city, (13.0827, 80.2707))
    meter_api_key = f"ww_{secrets.token_hex(16)}"
    now = now_ist_iso()

    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        cur = conn.execute(
            """
            INSERT INTO users (
                email, password_hash, full_name, home_name, city, latitude, longitude,
                meter_api_key, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                email,
                hash_password(req.password),
                req.full_name.strip(),
                req.home_name.strip(),
                req.city,
                lat,
                lon,
                meter_api_key,
                now,
            ),
        )
        user_id = cur.lastrowid

    user = get_user_by_id(int(user_id))
    assert user is not None
    token = create_access_token(
        user["id"],
        user["email"],
        full_name=user["full_name"],
        home_name=user["home_name"],
        city=user["city"],
    )
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@app.post("/api/auth/login")
def login(req: LoginRequest) -> dict[str, Any]:
    email = req.email.strip().lower()
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    user = dict(row)
    token = create_access_token(
        user["id"],
        user["email"],
        full_name=user["full_name"],
        home_name=user["home_name"],
        city=user["city"],
    )
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@app.get("/api/auth/me")
def me(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    return {"user": _serialize_user(user)}


@app.get("/api/settings")
def get_settings(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    slabs, _, _ = _fetch_user_bundle(user["id"])
    low_v, high_v, spike_w = _resolve_alert_thresholds(user)
    user_data = _serialize_user(user)
    user_data["voltage_low_limit"] = low_v
    user_data["voltage_high_limit"] = high_v
    user_data["watts_spike_limit"] = spike_w
    return {
        "user": user_data,
        "slabs": slabs,
        "gemini_configured": bool(settings.GEMINI_API_KEY),
        "sms_status": {
            **get_sms_provider_status(),
            "voltage_low_limit": low_v,
            "voltage_high_limit": high_v,
            "watts_spike_limit": spike_w,
        },
        "tariff_notice": "Check official TNEB rates (tangedco.org) before entering your domestic slab rates.",
    }


@app.put("/api/settings")
def update_settings(
    req: SettingsUpdateRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    data = req.model_dump(exclude_unset=True)
    for k, v in data.items():
        if k == "phone_number":
            norm_phone = normalize_phone_number(str(v or ""))
            updates[k] = norm_phone
            if norm_phone and "sms_alerts_enabled" not in data:
                updates["sms_alerts_enabled"] = 1
        elif k == "profile_image":
            img_val = str(v or "").strip()
            if img_val and not img_val.startswith("data:image/"):
                raise HTTPException(
                    status_code=400,
                    detail="Profile image must be a valid image upload.",
                )
            updates[k] = img_val
        elif isinstance(v, bool):
            updates[k] = 1 if v else 0
        else:
            updates[k] = v

    if "city" in updates and updates["city"] in TAMIL_NADU_CITIES:
        if "latitude" not in updates and "longitude" not in updates:
            lat, lon = TAMIL_NADU_CITIES[updates["city"]]
            updates["latitude"] = lat
            updates["longitude"] = lon

    if updates:
        cols = ", ".join(f"{k} = ?" for k in updates.keys())
        vals = list(updates.values()) + [user["id"]]
        with get_db() as conn:
            conn.execute(f"UPDATE users SET {cols} WHERE id = ?", vals)

    updated = get_user_by_id(user["id"])
    assert updated is not None
    _evaluate_slab_guard_alert(updated)
    low_v, high_v, spike_w = _resolve_alert_thresholds(updated)
    user_data = _serialize_user(updated)
    user_data["voltage_low_limit"] = low_v
    user_data["voltage_high_limit"] = high_v
    user_data["watts_spike_limit"] = spike_w
    return {"user": user_data}


@app.post("/api/settings/regenerate-meter-key")
def regenerate_meter_key(user: dict = Depends(get_current_user)) -> dict[str, str]:
    new_key = f"ww_{secrets.token_hex(16)}"
    with get_db() as conn:
        conn.execute(
            "UPDATE users SET meter_api_key = ? WHERE id = ?", (new_key, user["id"])
        )
    return {"meter_api_key": new_key}


@app.put("/api/slabs")
def update_slabs(
    req: TariffSlabsUpdateRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    ordered = sorted(req.slabs, key=lambda s: s.from_unit)
    with get_db() as conn:
        conn.execute("DELETE FROM tariff_slabs WHERE user_id = ?", (user["id"],))
        for idx, s in enumerate(ordered):
            label = s.label.strip() or (
                f"Slab {idx + 1} ({s.from_unit}–{s.to_unit if s.to_unit is not None else '∞'} kWh)"
            )
            conn.execute(
                """
                INSERT INTO tariff_slabs (user_id, from_unit, to_unit, rate_per_kwh, fixed_charge, label)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user["id"], s.from_unit, s.to_unit, s.rate_per_kwh, s.fixed_charge, label),
            )
    _evaluate_slab_guard_alert(user)
    slabs, _, _ = _fetch_user_bundle(user["id"])
    return {"slabs": slabs}


@app.post("/api/bills/extract")
async def extract_bill(
    file: UploadFile = File(...), user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    allowed = {
        "application/pdf",
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    }
    mime = (file.content_type or "application/octet-stream").lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{mime}'. Upload PDF, PNG, JPG, or WEBP.",
        )
    content = await file.read()
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds 15 MB limit.",
        )
    return extract_bill_with_gemini(content, mime, file.filename or "bill")


@app.get("/api/bills")
def list_bills(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    _, bills, _ = _fetch_user_bundle(user["id"])
    enriched = []
    for b in bills:
        b_copy = dict(b)
        b_copy["daily_avg"] = compute_bill_daily_avg(b)
        enriched.append(b_copy)
    return {"bills": enriched}


@app.post("/api/bills")
def create_bill(
    req: BillCreateRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    now = now_ist_iso()
    inv = req.invoice_id.strip() or f"BILL-{datetime.now(IST).strftime('%y%m%d%H%M')}"
    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO bills (
                user_id, invoice_id, units, billing_days, amount,
                start_date, end_date, source, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                inv,
                req.units,
                req.billing_days,
                req.amount,
                req.start_date,
                req.end_date,
                req.source,
                req.notes,
                now,
            ),
        )
        bill_id = cur.lastrowid
        row = conn.execute("SELECT * FROM bills WHERE id = ?", (bill_id,)).fetchone()
    _evaluate_slab_guard_alert(user)
    bill = dict(row)
    bill["daily_avg"] = compute_bill_daily_avg(bill)
    return {"bill": bill}


@app.delete("/api/bills/{bill_id}")
def delete_bill(bill_id: int, user: dict = Depends(get_current_user)) -> dict[str, bool]:
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM bills WHERE id = ? AND user_id = ?", (bill_id, user["id"])
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Bill not found")
    return {"deleted": True}


def _parse_appliance_name(raw_name: str) -> tuple[str, str, int]:
    """Return (canonical_key, base_display_name, unit_count) for duplicate merging."""
    cleaned = " ".join(raw_name.strip().split())
    m = re.match(r"^(.*?)\s*\((\d+)\)\s*$", cleaned)
    if m:
        base_label = m.group(1).strip()
        count = max(1, int(m.group(2)))
    else:
        base_label = cleaned
        count = 1
    words = base_label.lower().split()
    norm_words = [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
    ]
    return " ".join(norm_words), base_label, count


def _merge_duplicate_appliances_for_user(user_id: int) -> bool:
    """Merge any existing appliances that share the same canonical base name."""
    with get_db() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM appliances WHERE user_id = ? ORDER BY watts DESC, id ASC",
                (user_id,),
            ).fetchall()
        ]
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            key, _, _ = _parse_appliance_name(row["name"])
            groups.setdefault(key, []).append(row)

        changed = False
        for grp in groups.values():
            if len(grp) <= 1:
                continue
            changed = True
            primary = grp[0]
            _, base_label, total_cnt = _parse_appliance_name(primary["name"])
            total_watts = float(primary["watts"])
            essential = 1 if primary["is_essential"] else 0
            for dup in grp[1:]:
                _, _, dup_cnt = _parse_appliance_name(dup["name"])
                total_cnt += dup_cnt
                total_watts += float(dup["watts"])
                essential = max(essential, 1 if dup["is_essential"] else 0)
                conn.execute(
                    "DELETE FROM appliances WHERE id = ? AND user_id = ?",
                    (dup["id"], user_id),
                )
            merged_name = f"{base_label} ({total_cnt})" if total_cnt > 1 else base_label
            conn.execute(
                "UPDATE appliances SET name = ?, watts = ?, is_essential = ? WHERE id = ? AND user_id = ?",
                (merged_name, round(total_watts, 1), essential, primary["id"], user_id),
            )
    return changed


@app.get("/api/appliances")
def list_appliances(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    _merge_duplicate_appliances_for_user(user["id"])
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    calibration = calibrate_appliances(appliances, bills, slabs)
    return {"appliances": appliances, "calibration": calibration}


async def _broadcast_appliances_state(user: dict) -> tuple[list[dict], dict[str, Any], dict[str, Any]]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    calibration = calibrate_appliances(appliances, bills, slabs)
    tips = generate_rule_based_tips(
        prediction["predicted_units"], user["target_units"], appliances, slabs
    )
    await ws_manager.broadcast_to_user(
        user["id"],
        {
            "type": "appliances_updated",
            "appliances": appliances,
            "calibration": calibration,
            "tips": tips,
        },
    )
    return appliances, calibration, tips


@app.post("/api/appliances")
async def create_appliance(
    req: ApplianceCreateRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    new_key, new_base, new_cnt = _parse_appliance_name(req.name)
    merged = False
    previous_watts: Optional[float] = None

    with get_db() as conn:
        existing_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM appliances WHERE user_id = ? ORDER BY watts DESC, id ASC",
                (user["id"],),
            ).fetchall()
        ]
        match_row = next(
            (r for r in existing_rows if _parse_appliance_name(r["name"])[0] == new_key),
            None,
        )

        if match_row is not None:
            merged = True
            previous_watts = float(match_row["watts"])
            _, existing_base, existing_cnt = _parse_appliance_name(match_row["name"])
            total_cnt = existing_cnt + new_cnt
            merged_base = existing_base if len(existing_base) >= len(new_base) else new_base
            merged_name = f"{merged_base} ({total_cnt})" if total_cnt > 1 else merged_base
            total_watts = round(previous_watts + float(req.watts), 1)
            essential = 1 if (match_row["is_essential"] or req.is_essential) else 0
            conn.execute(
                "UPDATE appliances SET name = ?, watts = ?, is_essential = ? WHERE id = ? AND user_id = ?",
                (merged_name, total_watts, essential, match_row["id"], user["id"]),
            )
            row = conn.execute(
                "SELECT * FROM appliances WHERE id = ?", (match_row["id"],)
            ).fetchone()
        else:
            cur = conn.execute(
                """
                INSERT INTO appliances (user_id, name, watts, is_essential, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user["id"],
                    req.name.strip(),
                    req.watts,
                    1 if req.is_essential else 0,
                    now_ist_iso(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM appliances WHERE id = ?", (cur.lastrowid,)
            ).fetchone()

    _, calibration, tips = await _broadcast_appliances_state(user)
    return {
        "appliance": dict(row),
        "merged": merged,
        "previous_watts": previous_watts,
        "calibration": calibration,
        "tips": tips,
    }


@app.put("/api/appliances/{appliance_id}")
async def update_appliance(
    appliance_id: int,
    req: ApplianceUpdateRequest,
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    data = req.model_dump(exclude_unset=True)
    if not data:
        raise HTTPException(status_code=400, detail="No fields to update")
    updates: dict[str, Any] = {}
    for k, v in data.items():
        if k == "is_essential":
            updates[k] = 1 if v else 0
        elif isinstance(v, str):
            updates[k] = v.strip()
        else:
            updates[k] = v

    cols = ", ".join(f"{k} = ?" for k in updates.keys())
    vals = list(updates.values()) + [appliance_id, user["id"]]
    with get_db() as conn:
        cur = conn.execute(
            f"UPDATE appliances SET {cols} WHERE id = ? AND user_id = ?", vals
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Appliance not found")
        row = conn.execute(
            "SELECT * FROM appliances WHERE id = ?", (appliance_id,)
        ).fetchone()
    _, calibration, tips = await _broadcast_appliances_state(user)
    return {"appliance": dict(row), "calibration": calibration, "tips": tips}


@app.delete("/api/appliances/{appliance_id}")
async def delete_appliance(
    appliance_id: int, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM appliances WHERE id = ? AND user_id = ?",
            (appliance_id, user["id"]),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Appliance not found")
    _, calibration, tips = await _broadcast_appliances_state(user)
    return {"deleted": True, "calibration": calibration, "tips": tips}


@app.get("/api/predictions")
def get_predictions(
    target_units: Optional[float] = Query(default=None, ge=0),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    eff_target = target_units if target_units is not None else user["target_units"]
    tips = generate_rule_based_tips(
        prediction["predicted_units"], eff_target, appliances, slabs
    )
    calibration = calibrate_appliances(appliances, bills, slabs)
    telemetry_summary = _compute_telemetry_summary(user, bills)
    return {
        "prediction": prediction,
        "tips": tips,
        "calibration": calibration,
        "daily_status": telemetry_summary["daily_status"],
    }


@app.post("/api/telemetry/ingest")
async def ingest_telemetry(
    req: TelemetryIngestRequest,
    user: dict = Depends(get_user_by_meter_api_key),
) -> dict[str, Any]:
    ts = req.timestamp or now_ist_iso()
    cf = float(user["correction_factor"] or 1.0)
    watts = round(req.watts * cf, 2) if req.raw_uncorrected else round(req.watts, 2)
    kwh_total = round(req.kwh_total * cf, 4) if req.raw_uncorrected else round(req.kwh_total, 4)

    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO telemetry (
                user_id, timestamp, watts, voltage, current, pf, kwh_total,
                is_simulated, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                ts,
                watts,
                req.voltage,
                req.current,
                req.pf,
                kwh_total,
                1 if req.is_simulated else 0,
                req.source,
                now_ist_iso(),
            ),
        )
        reading_id = cur.lastrowid

    _, bills, appliances = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(user, bills)
    sms_results = await _evaluate_voltage_and_usage_alerts(
        user, watts, req.voltage, req.is_simulated, summary, appliances
    )

    await ws_manager.broadcast_to_user(
        user["id"],
        {
            "type": "telemetry_update",
            "summary": summary,
            "sms_notifications": sms_results,
        },
    )
    return {
        "status": "ingested",
        "id": reading_id,
        "applied_correction_factor": cf if req.raw_uncorrected else 1.0,
        "watts": watts,
        "voltage": req.voltage,
        "kwh_total": kwh_total,
        "is_simulated": req.is_simulated,
        "sms_notifications": sms_results,
    }


@app.post("/api/telemetry/csv")
async def import_telemetry_csv(
    file: UploadFile = File(...),
    is_simulated: bool = Query(default=False),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="Empty or invalid CSV file")

    fields_lower = {f.strip().lower(): f for f in reader.fieldnames}
    if (
        "watts" not in fields_lower
        and "kwh_total" not in fields_lower
        and "units_kwh" not in fields_lower
        and "daily_units" not in fields_lower
    ):
        raise HTTPException(
            status_code=400,
            detail="CSV must include 'watts', 'kwh_total', or 'units_kwh' (plus 'timestamp' or 'date').",
        )

    rows_to_insert = []
    running_kwh = 0.0
    now_date = datetime.now(IST).strftime("%Y-%m-%d")

    for idx, row in enumerate(reader):
        norm = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
        ts = norm.get("timestamp") or norm.get("date") or f"{now_date}T12:{idx % 60:02d}:00+05:30"
        if len(ts) == 10:
            ts = f"{ts}T23:55:00+05:30"
        units_val = norm.get("units_kwh") or norm.get("daily_units")
        if norm.get("watts"):
            watts = float(norm["watts"])
        elif units_val:
            watts = round((float(units_val) * 1000.0) / 24.0, 2)
        else:
            watts = 0.0
        voltage = float(norm.get("voltage") or norm.get("volts") or 230.0)
        current = float(norm.get("current") or norm.get("amps") or round(watts / max(1.0, voltage), 2))
        pf = float(norm.get("pf") or 0.95)
        if norm.get("kwh_total"):
            kwh_total = float(norm["kwh_total"])
            running_kwh = kwh_total
        elif units_val:
            running_kwh += round(float(units_val), 4)
            kwh_total = running_kwh
        else:
            # Estimate cumulative kWh from daily watts if kwh_total omitted
            running_kwh += round(watts / 1000.0, 4)
            kwh_total = running_kwh

        rows_to_insert.append(
            (
                user["id"],
                ts,
                round(watts, 2),
                voltage,
                current,
                pf,
                round(kwh_total, 4),
                1 if is_simulated else 0,
                "csv",
                now_ist_iso(),
            )
        )

    if not rows_to_insert:
        raise HTTPException(status_code=400, detail="No valid rows found in CSV")

    with get_db() as conn:
        for row_item in rows_to_insert:
            conn.execute(
                "DELETE FROM telemetry WHERE user_id = ? AND source = 'csv' AND timestamp = ?",
                (user["id"], row_item[1]),
            )
        conn.executemany(
            """
            INSERT INTO telemetry (
                user_id, timestamp, watts, voltage, current, pf, kwh_total,
                is_simulated, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )

    _, bills, _ = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(user, bills)
    await ws_manager.broadcast_to_user(
        user["id"], {"type": "telemetry_update", "summary": summary}
    )
    return {"imported_rows": len(rows_to_insert), "summary": summary}


@app.get("/api/telemetry/live")
def get_live_telemetry(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    _, bills, _ = _fetch_user_bundle(user["id"])
    return _compute_telemetry_summary(user, bills)


@app.delete("/api/telemetry/simulated")
async def clear_simulated_telemetry(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM telemetry WHERE user_id = ? AND is_simulated = 1",
            (user["id"],),
        )
        deleted = cur.rowcount
    _, bills, _ = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(user, bills)
    await ws_manager.broadcast_to_user(
        user["id"], {"type": "telemetry_update", "summary": summary}
    )
    return {"deleted_rows": deleted, "summary": summary}


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket, token: str = Query(...)) -> None:
    try:
        payload = decode_access_token(token)
        user_id = int(payload["sub"])
        user = get_user_by_id(user_id)
        if not user:
            await websocket.close(code=4401)
            return
    except Exception:
        await websocket.close(code=4401)
        return

    await ws_manager.connect(user_id, websocket)
    try:
        _, bills, _ = _fetch_user_bundle(user_id)
        summary = _compute_telemetry_summary(user, bills)
        await websocket.send_json({"type": "telemetry_snapshot", "summary": summary})
        while True:
            # Keep socket alive and respond to ping
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_manager.disconnect(user_id, websocket)
    except Exception:
        ws_manager.disconnect(user_id, websocket)


@app.get("/api/schedule")
async def get_weather_schedule(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    with get_db() as conn:
        appliances = [
            dict(r)
            for r in conn.execute(
                "SELECT id, name, watts, is_essential FROM appliances WHERE user_id = ? ORDER BY watts DESC",
                (user["id"],),
            ).fetchall()
        ]
        custom_rules = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM schedule_rules WHERE user_id = ? ORDER BY id DESC",
                (user["id"],),
            ).fetchall()
        ]
    forecast = await fetch_weather_schedule(
        float(user["latitude"]),
        float(user["longitude"]),
        user["city"],
        appliances=appliances,
    )
    return {"forecast": forecast, "custom_rules": custom_rules}


@app.post("/api/schedule/rules")
def add_schedule_rule(
    req: ScheduleRuleCreateRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO schedule_rules (user_id, rule_date, appliance_name, action_text, rule_type, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (
                user["id"],
                req.rule_date,
                req.appliance_name.strip(),
                req.action_text.strip(),
                req.rule_type,
                now_ist_iso(),
            ),
        )
        row = conn.execute(
            "SELECT * FROM schedule_rules WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
    return {"rule": dict(row)}


@app.delete("/api/schedule/rules/{rule_id}")
def delete_schedule_rule(
    rule_id: int, user: dict = Depends(get_current_user)
) -> dict[str, bool]:
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM schedule_rules WHERE id = ? AND user_id = ?",
            (rule_id, user["id"]),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Rule not found")
    return {"deleted": True}


@app.get("/api/alerts")
def list_alerts(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    _evaluate_slab_guard_alert(user)
    with get_db() as conn:
        alerts = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM alerts WHERE user_id = ? ORDER BY is_resolved ASC, id DESC",
                (user["id"],),
            ).fetchall()
        ]
        sms_logs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM sms_notifications WHERE user_id = ? ORDER BY id DESC LIMIT 25",
                (user["id"],),
            ).fetchall()
        ]
    _, bills, appliances = _fetch_user_bundle(user["id"])
    telemetry_summary = _compute_telemetry_summary(user, bills)
    provider_status = get_sms_provider_status()
    low_v, high_v, spike_w = _resolve_alert_thresholds(user)
    return {
        "alerts": alerts,
        "sms_logs": sms_logs,
        "sms_status": {
            **provider_status,
            "phone_number": user.get("phone_number", ""),
            "sms_alerts_enabled": bool(user.get("phone_number", "").strip())
            and bool(user.get("sms_alerts_enabled", 1)),
            "voltage_high_limit": high_v,
            "voltage_low_limit": low_v,
            "watts_spike_limit": spike_w,
        },
        "telemetry": telemetry_summary,
        "appliance_count": len(appliances),
    }


@app.post("/api/alerts/test-sms")
async def send_test_sms(
    req: TestSmsRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    if not (user.get("phone_number") or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Add your mobile number in Settings before sending an SMS alert.",
        )
    _, bills, appliances = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(user, bills)
    latest = summary.get("latest") or {}
    v_now = float(latest.get("voltage") or 230.0)
    w_now = float(latest.get("watts") or 0.0)
    top_app = appliances[0] if appliances else None
    app_hint = (
        f" Top load: {top_app['name']} ({float(top_app['watts']):.0f}W)."
        if top_app
        else ""
    )
    msg = (req.message or "").strip() or (
        f"WattWise SMS Alert Test ({user['home_name']}): Voltage {v_now:.1f}V, "
        f"Live draw {w_now:.0f}W.{app_hint}"
    )
    res = await send_sms_notification(
        user, "test_sms", msg, alert_id=None, force=True
    )
    return res


@app.post("/api/alerts/simulate-voltage")
async def simulate_voltage_alert(
    req: SimulateVoltageAlertRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    _, bills, appliances = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(user, bills)
    latest = summary.get("latest") or {}
    watts = (
        float(req.watts)
        if req.watts is not None
        else float(latest.get("watts") or 1650.0)
    )
    kwh_total = float(latest.get("kwh_total") or 0.0)
    current_a = round(watts / max(req.voltage * 0.95, 1.0), 2)
    ts = now_ist_iso()

    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO telemetry (
                user_id, timestamp, watts, voltage, current, pf, kwh_total,
                is_simulated, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, 0.95, ?, 1, 'simulator', ?)
            """,
            (user["id"], ts, watts, req.voltage, current_a, kwh_total, ts),
        )
        reading_id = cur.lastrowid

    updated_summary = _compute_telemetry_summary(user, bills)
    sms_results = await _evaluate_voltage_and_usage_alerts(
        user, watts, req.voltage, True, updated_summary, appliances
    )
    await ws_manager.broadcast_to_user(
        user["id"],
        {
            "type": "telemetry_update",
            "summary": updated_summary,
            "sms_notifications": sms_results,
        },
    )
    return {
        "reading_id": reading_id,
        "voltage": req.voltage,
        "watts": watts,
        "sms_notifications": sms_results,
    }


@app.post("/api/alerts/{alert_id}/resolve")
def resolve_alert(
    alert_id: int, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    with get_db() as conn:
        cur = conn.execute(
            """
            UPDATE alerts
            SET is_resolved = 1, resolved_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (now_ist_iso(), alert_id, user["id"]),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found")
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return {"alert": dict(row)}


@app.get("/api/coach/history")
def get_coach_history(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    with get_db() as conn:
        messages = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM coach_messages WHERE user_id = ? ORDER BY id ASC",
                (user["id"],),
            ).fetchall()
        ]
    return {"messages": messages, "gemini_configured": bool(settings.GEMINI_API_KEY)}


@app.post("/api/coach/chat")
async def coach_chat(
    req: CoachChatRequest, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    calibration = calibrate_appliances(appliances, bills, slabs)
    tips = generate_rule_based_tips(
        prediction["predicted_units"], user["target_units"], appliances, slabs
    )
    telemetry_summary = _compute_telemetry_summary(user, bills)

    with get_db() as conn:
        history = [
            dict(r)
            for r in conn.execute(
                "SELECT role, content FROM coach_messages WHERE user_id = ? ORDER BY id DESC LIMIT 8",
                (user["id"],),
            ).fetchall()
        ]
        history.reverse()

    context = {
        "home": {
            "home_name": user["home_name"],
            "city": user["city"],
            "cycle_days": user["cycle_days"],
            "monthly_budget_target": user["monthly_budget_target"],
            "target_units": user["target_units"],
        },
        "bills_summary": [
            {
                "start_date": b["start_date"],
                "end_date": b["end_date"],
                "units": b["units"],
                "billing_days": b["billing_days"],
                "amount": b["amount"],
                "daily_avg": compute_bill_daily_avg(b),
            }
            for b in bills[:6]
        ],
        "prediction": prediction,
        "calibrated_appliances": calibration,
        "rule_based_tips": tips,
        "slabs": slabs,
        "live_telemetry": {
            "latest": telemetry_summary["latest"],
            "today_daily_units": telemetry_summary["today_daily_units"],
            "daily_status": telemetry_summary["daily_status"],
        },
    }

    ai_resp = ask_ai_coach(req.message, context, history)
    now = now_ist_iso()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO coach_messages (user_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
            (user["id"], req.message, now),
        )
        conn.execute(
            "INSERT INTO coach_messages (user_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
            (user["id"], ai_resp["reply"], now_ist_iso()),
        )

    return ai_resp


@app.delete("/api/coach/history")
def clear_coach_history(user: dict = Depends(get_current_user)) -> dict[str, bool]:
    with get_db() as conn:
        conn.execute("DELETE FROM coach_messages WHERE user_id = ?", (user["id"],))
    return {"cleared": True}


@app.post("/api/ai/insights")
def get_ai_insights(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    calibration = calibrate_appliances(appliances, bills, slabs)
    tips = generate_rule_based_tips(
        prediction["predicted_units"], user["target_units"], appliances, slabs
    )
    telemetry_summary = _compute_telemetry_summary(user, bills)
    context = {
        "home": {
            "home_name": user["home_name"],
            "city": user["city"],
            "cycle_days": user["cycle_days"],
            "target_units": user["target_units"],
        },
        "bills_summary": [
            {
                "start_date": b["start_date"],
                "end_date": b["end_date"],
                "units": b["units"],
                "billing_days": b["billing_days"],
                "amount": b["amount"],
                "daily_avg": compute_bill_daily_avg(b),
            }
            for b in bills[:6]
        ],
        "prediction": prediction,
        "calibrated_appliances": calibration,
        "rule_based_tips": tips,
        "live_telemetry": {
            "latest": telemetry_summary["latest"],
            "today_daily_units": telemetry_summary["today_daily_units"],
            "daily_status": telemetry_summary["daily_status"],
        },
    }
    return generate_ai_insights(context)


@app.post("/api/ai/apply-plan")
def apply_ai_plan_to_schedule(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    tips = generate_rule_based_tips(
        prediction["predicted_units"], user["target_units"], appliances, slabs
    )
    added = 0
    now = now_ist_iso()
    with get_db() as conn:
        for t in tips["tips"][:3]:
            action = f"AI Plan: run {t['hours_off_per_day']} hrs/day less (likely saves {t['likely_units_saved']} u)"
            exists = conn.execute(
                "SELECT id FROM schedule_rules WHERE user_id = ? AND appliance_name = ? AND action_text = ?",
                (user["id"], t["appliance_name"], action),
            ).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO schedule_rules (user_id, rule_date, appliance_name, action_text, rule_type, is_active, created_at)
                    VALUES (?, NULL, ?, ?, 'ai_plan', 1, ?)
                    """,
                    (user["id"], t["appliance_name"], action, now),
                )
                added += 1
    return {"added_rules": added}


@app.get("/api/overview")
async def get_overview(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    slabs, bills, appliances = _fetch_user_bundle(user["id"])
    prediction = compute_prediction(bills, int(user["cycle_days"]), slabs)
    calibration = calibrate_appliances(appliances, bills, slabs)
    tips = generate_rule_based_tips(
        prediction["predicted_units"], user["target_units"], appliances, slabs
    )
    telemetry = _compute_telemetry_summary(user, bills)
    forecast = await fetch_weather_schedule(
        float(user["latitude"]),
        float(user["longitude"]),
        user["city"],
        appliances=appliances,
    )
    with get_db() as conn:
        active_alerts = conn.execute(
            "SELECT COUNT(*) as c FROM alerts WHERE user_id = ? AND is_resolved = 0",
            (user["id"],),
        ).fetchone()["c"]

    return {
        "user": _serialize_user(user),
        "prediction": prediction,
        "calibration": calibration,
        "tips": tips,
        "telemetry": telemetry,
        "bills": [
            {**b, "daily_avg": compute_bill_daily_avg(b)} for b in bills[:6]
        ],
        "slabs": slabs,
        "today_weather": forecast["days"][0] if forecast.get("days") else None,
        "active_alerts_count": active_alerts,
    }


@app.post("/api/sample-data")
async def load_sample_dataset(
    force: bool = Query(default=False),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Populate the Tamil Nadu sample dataset from sample_dataset/*.csv:
    - 7 historical EB bills (sample_bills.csv)
    - 9 household appliances (sample_appliances.csv)
    - 36 daily units (sample_daily_units_36days.csv)
    - 1,440 1-minute SIMULATED readings for 2026-12-18 (sample_1min_telemetry_2026-12-18.csv)
    Leaves tariff_slabs untouched/empty so official TNEB rates are never hardcoded.
    """
    now_dt = datetime.now(IST)
    now_iso = now_dt.isoformat(timespec="seconds")
    sample_dir = Path(__file__).resolve().parents[2] / "sample_dataset"

    sample_bills: list[tuple[str, float, int, float, str, str, str, str]] = []
    bills_csv = sample_dir / "sample_bills.csv"
    if bills_csv.exists():
        with bills_csv.open("r", encoding="utf-8") as bf:
            for row in csv.DictReader(bf):
                bno = (row.get("bill_no") or "").strip()
                avg_d = (row.get("avg_units_per_day") or "").strip()
                sample_bills.append(
                    (
                        f"TNEB-BILL-{bno}",
                        float(row["units_kwh"]),
                        int(float(row["billing_days"])),
                        float(row["amount_inr"]),
                        row["period_start"].strip(),
                        row["period_end"].strip(),
                        "sample_dataset",
                        f"Old EB bill #{bno} ({avg_d}/day)" if avg_d else f"Old EB bill #{bno}",
                    )
                )

    sample_appliances: list[tuple[str, float, int]] = []
    apps_csv = sample_dir / "sample_appliances.csv"
    if apps_csv.exists():
        with apps_csv.open("r", encoding="utf-8") as af:
            for row in csv.DictReader(af):
                ess = 1 if (row.get("essential") or "").strip().lower() in ("yes", "true", "1") else 0
                sample_appliances.append(
                    (
                        row["name"].strip(),
                        float(row["watts"]),
                        ess,
                    )
                )

    min_csv = sample_dir / "sample_1min_telemetry_2026-12-18.csv"
    daily_csv = sample_dir / "sample_daily_units_36days.csv"

    min_rows: list[dict[str, str]] = []
    if min_csv.exists():
        with min_csv.open("r", encoding="utf-8") as mf:
            min_rows = list(csv.DictReader(mf))

    daily_rows: list[dict[str, str]] = []
    if daily_csv.exists():
        with daily_csv.open("r", encoding="utf-8") as df:
            daily_rows = list(csv.DictReader(df))

    telemetry_rows: list[tuple[Any, ...]] = []
    today_date_str = now_dt.strftime("%Y-%m-%d")
    now_hhmm = now_dt.strftime("%H:%M")

    # Map the 1-minute template onto TODAY up to current local IST time so Live Usage aligns with now_dt
    active_min_rows = [
        mr for mr in min_rows if mr["timestamp"].strip()[11:16] <= now_hhmm
    ]
    if not active_min_rows and min_rows:
        active_min_rows = min_rows[:1]

    first_1min_kwh = float(active_min_rows[0]["kwh_total"]) if active_min_rows else 1842.303
    prior_daily = daily_rows[:-1] if len(daily_rows) >= 36 else daily_rows
    prior_sum = sum(float(r["units_kwh"]) for r in prior_daily)
    kwh_cursor = round(first_1min_kwh - prior_sum, 3)

    # Seed anchor reading 1 day before the 35 prior days + today = 36 days ending today
    if prior_daily:
        anchor_dt = (now_dt - timedelta(days=len(prior_daily) + 1)).replace(
            hour=23, minute=55, second=0
        )
        telemetry_rows.append(
            (
                user["id"],
                anchor_dt.isoformat(timespec="seconds"),
                155.0,
                232.0,
                0.69,
                0.96,
                kwh_cursor,
                1,
                "home_history",
                now_iso,
            )
        )

    for offset_idx, r in enumerate(prior_daily):
        days_back = len(prior_daily) - offset_idx
        day_str = (now_dt - timedelta(days=days_back)).strftime("%Y-%m-%d")
        day_kwh = float(r["units_kwh"])
        avg_w = round((day_kwh * 1000.0) / 24.0, 1)
        kwh_cursor = round(kwh_cursor + day_kwh, 3)
        telemetry_rows.append(
            (
                user["id"],
                f"{day_str}T23:55:00+05:30",
                avg_w,
                230.4,
                round(avg_w / 225.0, 2),
                0.96,
                kwh_cursor,
                1,
                "home_history",
                now_iso,
            )
        )

    for mr in active_min_rows:
        w = round(float(mr["watts"]), 1)
        v = round(float(mr["volts"]), 1)
        a = round(float(mr["amps"]), 2)
        k = round(float(mr["kwh_total"]), 3)
        hhmmss = mr["timestamp"].strip()[11:]
        telemetry_rows.append(
            (
                user["id"],
                f"{today_date_str}T{hhmmss}",
                w,
                v,
                a,
                0.96,
                k,
                1,
                "home_meter",
                now_iso,
            )
        )

    with get_db() as conn:
        if force:
            conn.execute("DELETE FROM bills WHERE user_id = ?", (user["id"],))
            conn.execute("DELETE FROM appliances WHERE user_id = ?", (user["id"],))
            conn.execute("DELETE FROM telemetry WHERE user_id = ?", (user["id"],))
            conn.execute("DELETE FROM alerts WHERE user_id = ?", (user["id"],))

        existing_bills = conn.execute(
            "SELECT COUNT(*) as c FROM bills WHERE user_id = ?", (user["id"],)
        ).fetchone()["c"]
        if existing_bills == 0 and sample_bills:
            for inv, units, days, amt, s_dt, e_dt, src, notes in sample_bills:
                conn.execute(
                    """
                    INSERT INTO bills (
                        user_id, invoice_id, units, billing_days, amount,
                        start_date, end_date, source, notes, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (user["id"], inv, units, days, amt, s_dt, e_dt, src, notes, now_iso),
                )

        existing_apps = conn.execute(
            "SELECT COUNT(*) as c FROM appliances WHERE user_id = ?", (user["id"],)
        ).fetchone()["c"]
        if existing_apps == 0 and sample_appliances:
            for name, watts, ess in sample_appliances:
                conn.execute(
                    """
                    INSERT INTO appliances (user_id, name, watts, is_essential, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user["id"], name, watts, ess, now_iso),
                )

        existing_tel = conn.execute(
            "SELECT COUNT(*) as c FROM telemetry WHERE user_id = ?", (user["id"],)
        ).fetchone()["c"]
        if existing_tel == 0 and telemetry_rows:
            conn.executemany(
                """
                INSERT INTO telemetry (
                    user_id, timestamp, watts, voltage, current, pf, kwh_total,
                    is_simulated, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                telemetry_rows,
            )

        existing_alerts = conn.execute(
            "SELECT COUNT(*) as c FROM alerts WHERE user_id = ?", (user["id"],)
        ).fetchone()["c"]
        if existing_alerts == 0:
            conn.execute(
                """
                INSERT INTO alerts (user_id, category, severity, title, message, is_resolved, created_at)
                VALUES (?, 'high_usage', 'warning', ?, ?, 0, ?)
                """,
                (
                    user["id"],
                    "Today is 20% above your usual day",
                    "Evening peak at 7 PM averaged 758 W vs 627 W usual. Check AC and geyser timing.",
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO alerts (user_id, category, severity, title, message, is_resolved, created_at)
                VALUES (?, 'data_gap', 'info', ?, ?, 0, ?)
                """,
                (
                    user["id"],
                    "Sensor data missing from 2 AM to 3 AM",
                    "Brief Wi-Fi offline window; ESP32 LittleFS buffer synced remaining readings.",
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO alerts (user_id, category, severity, title, message, is_resolved, resolved_at, created_at)
                VALUES (?, 'high_usage', 'info', ?, ?, 1, ?, ?)
                """,
                (
                    user["id"],
                    "geyser switched off earlier",
                    "Saved about 0.7 units that day",
                    now_iso,
                    now_iso,
                ),
            )

        conn.execute(
            "UPDATE users SET target_units = COALESCE(target_units, 350) WHERE id = ?",
            (user["id"],),
        )

    updated_user = get_user_by_id(user["id"])
    assert updated_user is not None
    _evaluate_slab_guard_alert(updated_user)
    _, bills, _ = _fetch_user_bundle(user["id"])
    summary = _compute_telemetry_summary(updated_user, bills)
    await ws_manager.broadcast_to_user(
        user["id"], {"type": "telemetry_update", "summary": summary}
    )

    return {
        "loaded": True,
        "bills_inserted": len(sample_bills) if existing_bills == 0 else 0,
        "appliances_inserted": len(sample_appliances) if existing_apps == 0 else 0,
        "telemetry_inserted": len(telemetry_rows) if existing_tel == 0 else 0,
        "note": "Sample dataset loaded (7 bills, 9 appliances, 36 daily units, 1,440 1-min SIMULATED telemetry points). Tariff slabs remain empty — check official TNEB rates in Settings.",
    }


@app.get("/api/search")
def global_search(
    q: str = Query(default="", max_length=120),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Search across the user's appliances, bills, alerts, and app pages."""
    term = q.strip().lower()
    pages = [
        {"title": "Overview", "subtitle": "Predictions, usage & summary", "route": "/"},
        {"title": "Upload bill", "subtitle": "Gemini Vision OCR & manual bill entry", "route": "/upload"},
        {"title": "Prediction & tips", "subtitle": "Forecasting, Slab Guard & rule-based tips", "route": "/predictions"},
        {"title": "Live usage", "subtitle": "WebSocket meter stream & CSV import", "route": "/live"},
        {"title": "Appliances", "subtitle": "Manage appliances & calibrated share", "route": "/appliances"},
        {"title": "Schedule & weather", "subtitle": "Open-Meteo 14-day energy rules", "route": "/schedule"},
        {"title": "Billing & slabs", "subtitle": "Progressive slabs & bill history", "route": "/billing"},
        {"title": "Alerts", "subtitle": "Slab warnings & ±20% anomalies", "route": "/alerts"},
        {"title": "AI Coach", "subtitle": "Chat & what-if bill simulator", "route": "/coach"},
        {"title": "Settings", "subtitle": "Editable TNEB slabs, city & meter key", "route": "/settings"},
    ]

    if not term:
        return {"pages": pages[:6], "appliances": [], "bills": [], "alerts": []}

    matched_pages = [
        p for p in pages if term in p["title"].lower() or term in p["subtitle"].lower()
    ][:5]

    with get_db() as conn:
        like = f"%{term}%"
        appliances = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, name, watts, is_essential
                FROM appliances
                WHERE user_id = ? AND (LOWER(name) LIKE ? OR CAST(watts AS TEXT) LIKE ?)
                LIMIT 5
                """,
                (user["id"], like, like),
            ).fetchall()
        ]
        bills = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, invoice_id, units, amount, start_date, end_date
                FROM bills
                WHERE user_id = ? AND (
                    LOWER(invoice_id) LIKE ? OR start_date LIKE ? OR end_date LIKE ? OR LOWER(notes) LIKE ?
                )
                ORDER BY end_date DESC
                LIMIT 5
                """,
                (user["id"], like, like, like, like),
            ).fetchall()
        ]
        alerts = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, title, category, is_resolved
                FROM alerts
                WHERE user_id = ? AND (LOWER(title) LIKE ? OR LOWER(message) LIKE ?)
                ORDER BY id DESC
                LIMIT 5
                """,
                (user["id"], like, like),
            ).fetchall()
        ]

    return {
        "pages": matched_pages,
        "appliances": appliances,
        "bills": bills,
        "alerts": alerts,
    }


_FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _ASSETS_DIR = _FRONTEND_DIST / "assets"
    if _ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(
            str(_FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
