from datetime import datetime
import math
import random
from typing import Any, Optional

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except (ImportError, OSError):
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestRegressor as _SklearnRandomForestRegressor
    SKLEARN_AVAILABLE = True
except (ImportError, OSError):
    _SklearnRandomForestRegressor = None
    SKLEARN_AVAILABLE = False


class _PureDecisionTreeRegressor:
    """Zero-dependency CART decision tree regressor for lightweight serverless runtimes."""

    def __init__(self, max_depth: int = 6, min_samples_split: int = 2, rng: Optional[random.Random] = None) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.rng = rng or random.Random(42)
        self.tree_: dict[str, Any] = {}

    @staticmethod
    def _variance(vals: list[float]) -> float:
        n = len(vals)
        if n <= 1:
            return 0.0
        mean = sum(vals) / n
        return sum((v - mean) ** 2 for v in vals) / n

    def _build(self, X: list[list[float]], y: list[float], depth: int) -> dict[str, Any]:
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(set(y)) <= 1:
            return {"leaf": True, "value": sum(y) / len(y)}

        n_samples = len(X)
        n_features = len(X[0])
        k_features = max(1, int(math.sqrt(n_features)))
        feat_indices = self.rng.sample(range(n_features), k_features)

        best_mse = float("inf")
        best_feat = None
        best_thresh = None

        for feat in feat_indices:
            vals = sorted({row[feat] for row in X})
            if len(vals) < 2:
                continue
            for i in range(len(vals) - 1):
                thresh = (vals[i] + vals[i + 1]) / 2.0
                y_l = [y[r] for r in range(n_samples) if X[r][feat] <= thresh]
                y_r = [y[r] for r in range(n_samples) if X[r][feat] > thresh]
                if not y_l or not y_r:
                    continue
                mse = (len(y_l) * self._variance(y_l) + len(y_r) * self._variance(y_r)) / n_samples
                if mse < best_mse:
                    best_mse = mse
                    best_feat = feat
                    best_thresh = thresh

        if best_feat is None or best_thresh is None:
            return {"leaf": True, "value": sum(y) / len(y)}

        left_idx = [r for r in range(n_samples) if X[r][best_feat] <= best_thresh]
        right_idx = [r for r in range(n_samples) if X[r][best_feat] > best_thresh]
        return {
            "leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": self._build([X[r] for r in left_idx], [y[r] for r in left_idx], depth + 1),
            "right": self._build([X[r] for r in right_idx], [y[r] for r in right_idx], depth + 1),
        }

    def fit(self, X: list[list[float]], y: list[float]) -> "_PureDecisionTreeRegressor":
        self.tree_ = self._build(X, y, 0)
        return self

    def _predict_row(self, row: list[float], node: dict[str, Any]) -> float:
        if node["leaf"]:
            return float(node["value"])
        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(row, node["left"])
        return self._predict_row(row, node["right"])

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self._predict_row(row, self.tree_) for row in X]


class _PurePythonRandomForestRegressor:
    """Bootstrap-aggregated Random Forest fallback requiring only the Python standard library."""

    def __init__(self, n_estimators: int = 120, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.trees: list[_PureDecisionTreeRegressor] = []

    def fit(self, X: list[list[float]], y: list[float]) -> "_PurePythonRandomForestRegressor":
        rng = random.Random(self.random_state)
        self.trees = []
        n = len(y)
        for _ in range(self.n_estimators):
            idx = [rng.randrange(n) for _ in range(n)]
            tree = _PureDecisionTreeRegressor(max_depth=6, rng=rng)
            tree.fit([X[i] for i in idx], [y[i] for i in idx])
            self.trees.append(tree)
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        tree_preds = [t.predict(X) for t in self.trees]
        return [sum(tp[col] for tp in tree_preds) / len(tree_preds) for col in range(len(X))]


class _NumpyDecisionTreeRegressor:
    """CART decision tree regressor used only when OS policy blocks sklearn .pyd DLLs."""

    def __init__(self, max_depth: int = 6, min_samples_split: int = 2, rng: Any = None) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.rng = rng or np.random.default_rng(42)
        self.tree_: dict[str, Any] = {}

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict[str, Any]:
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.all(y == y[0]):
            return {"leaf": True, "value": float(np.mean(y))}

        n_samples, n_features = X.shape
        k_features = max(1, int(np.sqrt(n_features)))
        feat_indices = self.rng.choice(n_features, size=k_features, replace=False)

        best_mse = float("inf")
        best_feat = None
        best_thresh = None

        for feat in feat_indices:
            vals = np.unique(X[:, feat])
            if len(vals) < 2:
                continue
            thresholds = (vals[:-1] + vals[1:]) / 2.0
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask
                if not np.any(left_mask) or not np.any(right_mask):
                    continue
                y_l, y_r = y[left_mask], y[right_mask]
                mse = (
                    len(y_l) * float(np.var(y_l)) + len(y_r) * float(np.var(y_r))
                ) / n_samples
                if mse < best_mse:
                    best_mse = mse
                    best_feat = int(feat)
                    best_thresh = float(thresh)

        if best_feat is None or best_thresh is None:
            return {"leaf": True, "value": float(np.mean(y))}

        left_mask = X[:, best_feat] <= best_thresh
        return {
            "leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": self._build(X[left_mask], y[left_mask], depth + 1),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X: Any, y: Any) -> "_NumpyDecisionTreeRegressor":
        self.tree_ = self._build(X, y, 0)
        return self

    def _predict_row(self, row: Any, node: dict[str, Any]) -> float:
        if node["leaf"]:
            return float(node["value"])
        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(row, node["left"])
        return self._predict_row(row, node["right"])

    def predict(self, X: Any) -> Any:
        return np.array([self._predict_row(row, self.tree_) for row in X], dtype=float)


class _NumpyRandomForestRegressor:
    """Bootstrap-aggregated Random Forest fallback when sklearn DLLs are blocked by OS policy."""

    def __init__(self, n_estimators: int = 120, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.trees: list[_NumpyDecisionTreeRegressor] = []

    def fit(self, X: Any, y: Any) -> "_NumpyRandomForestRegressor":
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        n = len(y)
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = _NumpyDecisionTreeRegressor(max_depth=6, rng=rng)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X: Any) -> Any:
        preds = np.mean([t.predict(X) for t in self.trees], axis=0)
        return np.asarray(preds, dtype=float)


RandomForestRegressor = (
    _SklearnRandomForestRegressor
    if SKLEARN_AVAILABLE
    else (_NumpyRandomForestRegressor if NUMPY_AVAILABLE else _PurePythonRandomForestRegressor)
)


def compute_bill_daily_avg(bill: dict) -> float:
    days = max(1, int(bill["billing_days"]))
    return round(float(bill["units"]) / days, 4)


def calculate_slab_bill(units: float, slabs: list[dict]) -> dict[str, Any]:
    """
    Calculate progressive electricity bill strictly from the user's editable slab table.
    Never hardcodes any utility rates. Returns slabs_configured=False when slabs are empty.
    """
    if not slabs:
        return {
            "slabs_configured": False,
            "total_amount": None,
            "energy_charges": None,
            "fixed_charges": None,
            "marginal_rate": None,
            "breakdown": [],
            "current_slab": None,
            "next_slab": None,
            "units_to_next_slab": None,
            "slab_crossed": False,
            "slab_warning": False,
            "message": "No tariff slabs configured. Check official TNEB rates and add them in Settings.",
        }

    ordered = sorted(slabs, key=lambda s: int(s["from_unit"]))
    remaining = max(0.0, float(units))
    breakdown = []
    energy_total = 0.0
    fixed_total = 0.0
    prev_upper = 0
    current_slab = None
    next_slab = None
    marginal_rate = float(ordered[0]["rate_per_kwh"])

    for idx, slab in enumerate(ordered):
        from_u = int(slab["from_unit"])
        to_u = int(slab["to_unit"]) if slab.get("to_unit") is not None else None
        rate = float(slab["rate_per_kwh"])
        fixed = float(slab.get("fixed_charge") or 0.0)
        label = slab.get("label") or (
            f"Slab {idx + 1} ({from_u}–{to_u if to_u is not None else '∞'} kWh)"
        )

        # Handle contiguous integer boundaries like 0-100, 101-200 seamlessly
        lower_bound = prev_upper if (from_u > 0 and from_u == prev_upper + 1) else from_u
        if to_u is not None:
            capacity = max(0.0, float(to_u - lower_bound))
            prev_upper = to_u
        else:
            capacity = float("inf")

        used_in_slab = min(remaining, capacity) if remaining > 0 else 0.0
        charge = round(used_in_slab * rate, 2)
        if used_in_slab > 0:
            energy_total += charge
            fixed_total += fixed
            marginal_rate = rate
            current_slab = {
                "index": idx + 1,
                "label": label,
                "from_unit": from_u,
                "to_unit": to_u,
                "rate_per_kwh": rate,
            }
            if idx + 1 < len(ordered):
                ns = ordered[idx + 1]
                next_slab = {
                    "index": idx + 2,
                    "label": ns.get("label")
                    or f"Slab {idx + 2} ({ns['from_unit']}–{ns.get('to_unit') or '∞'} kWh)",
                    "from_unit": int(ns["from_unit"]),
                    "to_unit": int(ns["to_unit"]) if ns.get("to_unit") is not None else None,
                    "rate_per_kwh": float(ns["rate_per_kwh"]),
                }
            else:
                next_slab = None

        pct_filled = (
            round(min(100.0, (used_in_slab / capacity) * 100.0), 1)
            if capacity != float("inf") and capacity > 0
            else (100.0 if used_in_slab > 0 else 0.0)
        )

        breakdown.append(
            {
                "index": idx + 1,
                "label": label,
                "from_unit": from_u,
                "to_unit": to_u,
                "rate_per_kwh": rate,
                "fixed_charge": fixed,
                "capacity_units": None if capacity == float("inf") else capacity,
                "units_used": round(used_in_slab, 2),
                "amount": charge,
                "pct_filled": pct_filled,
            }
        )
        remaining = max(0.0, remaining - used_in_slab)

    # Check if predicted units crossed past the first slab (or any slab boundary)
    # and check distance to next slab boundary
    units_to_next_slab = None
    slab_crossed = False
    slab_warning = False

    if current_slab and current_slab["index"] > 1:
        slab_crossed = True

    if current_slab and current_slab["to_unit"] is not None:
        units_to_next_slab = round(max(0.0, float(current_slab["to_unit"]) - float(units)), 2)
        if next_slab and units_to_next_slab <= max(20.0, 0.1 * float(current_slab["to_unit"])):
            slab_warning = True

    if slab_crossed:
        slab_warning = True

    total_amount = round(energy_total + fixed_total, 2)
    return {
        "slabs_configured": True,
        "total_amount": total_amount,
        "energy_charges": round(energy_total, 2),
        "fixed_charges": round(fixed_total, 2),
        "marginal_rate": marginal_rate,
        "breakdown": breakdown,
        "current_slab": current_slab,
        "next_slab": next_slab,
        "units_to_next_slab": units_to_next_slab,
        "slab_crossed": slab_crossed,
        "slab_warning": slab_warning,
        "message": None,
    }


def _parse_month(date_str: str) -> int:
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").month
    except Exception:
        return 1


def compute_prediction(
    bills: list[dict], days_in_cycle: int, slabs: list[dict]
) -> dict[str, Any]:
    """
    Predict monthly/cycle units and bill amount:
    - 1 bill: daily_avg = units / billing_days
    - 2-3 bills (up to 5): weighted average (0.5 / 0.3 / 0.2 on recent 3 bills)
    - 6+ bills: RandomForestRegressor
    """
    if not bills:
        return {
            "has_prediction": False,
            "bill_count": 0,
            "method": "none",
            "method_label": "No bills uploaded yet",
            "daily_avg": None,
            "days_in_cycle": days_in_cycle,
            "predicted_units": None,
            "bill_calculation": calculate_slab_bill(0.0, slabs),
        }

    # Sort chronologically ascending for ML, descending for weighted average
    bills_asc = sorted(bills, key=lambda b: b["end_date"])
    bills_desc = list(reversed(bills_asc))
    n = len(bills_asc)

    if n == 1:
        method = "single_bill"
        method_label = "Single-bill daily average (units / billing days)"
        daily_avg = compute_bill_daily_avg(bills_desc[0])
    elif n < 6:
        method = "weighted_average"
        recent = bills_desc[:3]
        raw_weights = [0.5, 0.3, 0.2][: len(recent)]
        weight_sum = sum(raw_weights)
        norm_weights = [w / weight_sum for w in raw_weights]
        daily_avg = sum(
            compute_bill_daily_avg(b) * w for b, w in zip(recent, norm_weights)
        )
        weight_str = "/".join(f"{w:.2g}" for w in norm_weights)
        method_label = f"Weighted average ({weight_str}) across latest {len(recent)} bills"
    else:
        method = "random_forest"
        method_label = f"RandomForestRegressor trained on {n} historical bills"
        X = []
        y = []
        prev_avg = compute_bill_daily_avg(bills_asc[0])
        for idx, b in enumerate(bills_asc):
            d_avg = compute_bill_daily_avg(b)
            X.append(
                [
                    int(b["billing_days"]),
                    _parse_month(b["start_date"]),
                    _parse_month(b["end_date"]),
                    idx + 1,
                    prev_avg,
                ]
            )
            y.append(d_avg)
            prev_avg = d_avg

        model = RandomForestRegressor(n_estimators=120, random_state=42)
        now_month = datetime.now().month
        next_row = [[float(days_in_cycle), float(now_month), float(now_month), float(n + 1), float(prev_avg)]]
        if SKLEARN_AVAILABLE or NUMPY_AVAILABLE:
            model.fit(np.array(X, dtype=float), np.array(y, dtype=float))
            daily_avg = float(model.predict(np.array(next_row, dtype=float))[0])
        else:
            X_float = [[float(v) for v in row] for row in X]
            y_float = [float(v) for v in y]
            model.fit(X_float, y_float)
            daily_avg = float(model.predict(next_row)[0])

    daily_avg = round(max(0.0, daily_avg), 3)
    predicted_units = round(daily_avg * days_in_cycle, 2)
    bill_calc = calculate_slab_bill(predicted_units, slabs)

    return {
        "has_prediction": True,
        "bill_count": n,
        "method": method,
        "method_label": method_label,
        "daily_avg": daily_avg,
        "days_in_cycle": days_in_cycle,
        "predicted_units": predicted_units,
        "bill_calculation": bill_calc,
    }


def calibrate_appliances(
    appliances: list[dict], bills: list[dict], slabs: list[dict]
) -> dict[str, Any]:
    """
    Calibrate appliance estimates (name + watts only, no hours) so their sum
    matches the user's real latest bill total.
    """
    if not appliances:
        return {
            "calibrated": False,
            "real_bill_units": None,
            "real_billing_days": None,
            "calibration_factor": None,
            "total_watts": 0.0,
            "items": [],
        }

    total_watts = sum(float(a["watts"]) for a in appliances)
    bills_desc = sorted(bills, key=lambda b: b["end_date"], reverse=True)
    latest_bill = bills_desc[0] if bills_desc else None

    if not latest_bill or total_watts <= 0:
        return {
            "calibrated": False,
            "real_bill_units": None,
            "real_billing_days": None,
            "calibration_factor": None,
            "total_watts": round(total_watts, 1),
            "items": [
                {
                    "id": a["id"],
                    "name": a["name"],
                    "watts": float(a["watts"]),
                    "is_essential": bool(a["is_essential"]),
                    "share_pct": round((float(a["watts"]) / total_watts) * 100.0, 1)
                    if total_watts > 0
                    else 0.0,
                    "calibrated_units": None,
                    "calibrated_daily_units": None,
                    "estimated_rupees": None,
                }
                for a in appliances
            ],
        }

    real_units = float(latest_bill["units"])
    real_days = max(1, int(latest_bill["billing_days"]))
    # Baseline uncalibrated reference: 4h/day across billing_days
    raw_baseline_total = sum(
        (float(a["watts"]) * 4.0 * real_days) / 1000.0 for a in appliances
    )
    calibration_factor = (
        round(real_units / raw_baseline_total, 4) if raw_baseline_total > 0 else 1.0
    )

    bill_calc = calculate_slab_bill(real_units, slabs)
    avg_rate = (
        (bill_calc["total_amount"] / real_units)
        if bill_calc["slabs_configured"] and real_units > 0 and bill_calc["total_amount"] is not None
        else None
    )

    items = []
    for a in appliances:
        watts = float(a["watts"])
        share = watts / total_watts
        cal_units = round(real_units * share, 2)
        cal_daily = round(cal_units / real_days, 3)
        est_rupees = round(cal_units * avg_rate, 2) if avg_rate is not None else None
        items.append(
            {
                "id": a["id"],
                "name": a["name"],
                "watts": watts,
                "is_essential": bool(a["is_essential"]),
                "share_pct": round(share * 100.0, 1),
                "calibrated_units": cal_units,
                "calibrated_daily_units": cal_daily,
                "estimated_rupees": est_rupees,
            }
        )

    items.sort(key=lambda x: x["watts"], reverse=True)
    return {
        "calibrated": True,
        "real_bill_units": real_units,
        "real_billing_days": real_days,
        "calibration_factor": calibration_factor,
        "total_watts": round(total_watts, 1),
        "items": items,
    }


def generate_rule_based_tips(
    predicted_units: Optional[float],
    target_units: Optional[float],
    appliances: list[dict],
    slabs: list[dict],
) -> dict[str, Any]:
    """
    Rule-based (NOT AI) energy saving tips:
    - units_to_cut = predicted - target
    - Rank non-essential appliances by watts, highest first (never suggest turning off essentials)
    - hours_off = min(2, units_to_cut * 1000 / (watts * 30))
    - units_saved = watts * hours_off * 30 / 1000
    - Rupees = units * slab_rate
    """
    if predicted_units is None:
        return {
            "engine": "rule_based",
            "predicted_units": None,
            "target_units": target_units,
            "units_to_cut": 0.0,
            "total_likely_units_saved": 0.0,
            "total_estimated_rupees_saved": None,
            "tips": [],
            "note": "Upload at least one electricity bill to calculate predicted units and saving tips.",
        }

    # Determine sensible default target if user hasn't set one:
    # if slabs exist and predicted crosses a slab, target the slab ceiling; else 85% of predicted
    bill_calc = calculate_slab_bill(predicted_units, slabs)
    effective_target = target_units
    if effective_target is None:
        if bill_calc["slabs_configured"] and bill_calc["breakdown"]:
            # Find highest slab below predicted or first slab limit
            first_to = bill_calc["breakdown"][0].get("to_unit")
            if first_to and predicted_units > first_to:
                # Target previous slab's upper limit or 85% of predicted
                prev_ceiling = None
                for b in bill_calc["breakdown"]:
                    if b.get("to_unit") and b["to_unit"] < predicted_units:
                        prev_ceiling = float(b["to_unit"])
                effective_target = prev_ceiling if prev_ceiling else round(predicted_units * 0.85, 1)
            else:
                effective_target = round(predicted_units * 0.85, 1)
        else:
            effective_target = round(predicted_units * 0.85, 1)

    units_to_cut = round(max(0.0, float(predicted_units) - float(effective_target)), 2)
    marginal_rate = bill_calc.get("marginal_rate")

    non_essentials = sorted(
        [a for a in appliances if not bool(a["is_essential"]) and float(a["watts"]) > 0],
        key=lambda a: float(a["watts"]),
        reverse=True,
    )

    tips = []
    remaining_cut = units_to_cut
    total_units_saved = 0.0
    total_rupees_saved = 0.0

    for app in non_essentials:
        if remaining_cut <= 0.01:
            break
        watts = float(app["watts"])
        hours_off = min(2.0, (remaining_cut * 1000.0) / (watts * 30.0))
        hours_off = round(hours_off, 2)
        if hours_off <= 0:
            continue
        units_saved = round((watts * hours_off * 30.0) / 1000.0, 2)
        rupees_saved = (
            round(units_saved * float(marginal_rate), 2)
            if marginal_rate is not None
            else None
        )

        remaining_cut = max(0.0, round(remaining_cut - units_saved, 2))
        total_units_saved += units_saved
        if rupees_saved is not None:
            total_rupees_saved += rupees_saved

        rupee_phrase = (
            f" (estimated ₹{rupees_saved:,.0f}/month at ₹{marginal_rate:.2f}/kWh)"
            if rupees_saved is not None
            else " (configure official TNEB rates in Settings to estimate ₹ savings)"
        )
        tips.append(
            {
                "appliance_id": app["id"],
                "appliance_name": app["name"],
                "watts": watts,
                "hours_off_per_day": hours_off,
                "likely_units_saved": units_saved,
                "estimated_rupees_saved": rupees_saved,
                "recommendation": (
                    f"Likely save ~{units_saved:.1f} units/month by running {app['name']} "
                    f"({watts:.0f}W) for ~{hours_off:.2f} hrs/day less{rupee_phrase}."
                ),
            }
        )

    return {
        "engine": "rule_based",
        "predicted_units": predicted_units,
        "target_units": round(float(effective_target), 2),
        "units_to_cut": units_to_cut,
        "total_likely_units_saved": round(total_units_saved, 2),
        "total_estimated_rupees_saved": round(total_rupees_saved, 2)
        if marginal_rate is not None
        else None,
        "tips": tips,
        "note": (
            "Essential appliances (e.g., fridge, router) are excluded and never suggested for turn-off. "
            "All savings are likely estimates based on appliance wattage."
        ),
    }


def compute_daily_status(
    today_daily_units: Optional[float], baseline_daily_avg: Optional[float]
) -> dict[str, Any]:
    """Compare today's daily units against bill's daily average using +-20% threshold."""
    if today_daily_units is None or baseline_daily_avg is None or baseline_daily_avg <= 0:
        return {
            "status": "Unknown",
            "pct_diff": None,
            "today_daily_units": today_daily_units,
            "baseline_daily_avg": baseline_daily_avg,
            "threshold_pct": 20,
        }

    pct_diff = round(((today_daily_units - baseline_daily_avg) / baseline_daily_avg) * 100.0, 1)
    if pct_diff > 20.0:
        status = "High"
    elif pct_diff < -20.0:
        status = "Low"
    else:
        status = "Normal"

    return {
        "status": status,
        "pct_diff": pct_diff,
        "today_daily_units": round(today_daily_units, 3),
        "baseline_daily_avg": round(baseline_daily_avg, 3),
        "threshold_pct": 20,
    }
