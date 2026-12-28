"""Team DIU ALTEREGO (DD-2026-16F853E8) controller for Decode the Storm.

Single-file, deterministic, Python 3.9-compatible controller implementing:
- Phase 1: Exact-physics battery safety, non-glide guard, blackout-aware charging,
           deterministic pad-contention prediction.
- Phase 2: Coordinated multi-order route batching with permutation ordering,
           priority/freshness/early-bonus scoring, drone-class matching.
- Phase 3: Wind-compensated clamped navigation, surge-ramp storm prediction,
           tangent-waypoint hazard/NFZ avoidance, NFZ edge delivery.
- Phase 4: Proactive recon scheduling via passive sensor-radius sweep and
           non-perishable relay handoffs with HEAVY->RUNNER->SCOUT draft order.
- Phase 5: Adaptive budget-maximizing fleet drafting with hard self-validation.
- Phase 6: Final action sanitizer and safe Exception fallback.
"""

from __future__ import annotations

import math
from itertools import permutations
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WORK_WEIGHT_FLOOR,
    distance,
    in_nfz,
    in_storm,
    intersects_storm,
    segment_intersects_circle,
)

MAP_SIZE = 1000.0
PRIORITY_WEIGHT = {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}
CLASS_ORDER = {"HEAVY": 0, "RUNNER": 1, "SCOUT": 2}
EPS = 1e-6


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _clamp_coord(val: float) -> float:
    if not math.isfinite(val):
        return 500.0
    return _clamp(val, 0.0, MAP_SIZE)


def _clamp01(val: float) -> float:
    return _clamp(val, 0.0, 1.0)


def _order_freshness_at(order: dict[str, Any], tick: int) -> float:
    if not order.get("perishable", False):
        return 1.0
    decay = float(order.get("decay_rate", 0.0))
    if decay <= 0.0:
        return 1.0
    fl = order.get("first_loaded_tick")
    if fl is None:
        return 1.0
    transit = max(0, int(tick) - int(fl))
    return max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - decay * transit))


def _predict_freshness(order: dict[str, Any], load_tick: int, deliver_tick: int) -> float:
    if not order.get("perishable", False):
        return 1.0
    decay = float(order.get("decay_rate", 0.0))
    if decay <= 0.0:
        return 1.0
    fl = order.get("first_loaded_tick")
    start_t = int(fl) if fl is not None else int(load_tick)
    transit = max(0, int(deliver_tick) - start_t)
    return max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - decay * transit))


def _point_in_nfz_list(x: float, y: float, nfzs: list[dict[str, Any]]) -> bool:
    for z in nfzs:
        if math.hypot(x - z["x"], y - z["y"]) <= z["radius"]:
            return True
    return False


def _segment_hits_nfz_list(
    x1: float, y1: float, x2: float, y2: float, nfzs: list[dict[str, Any]]
) -> bool:
    for z in nfzs:
        if segment_intersects_circle(x1, y1, x2, y2, z["x"], z["y"], z["radius"]):
            return True
    return False


def _simulate_move(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    max_speed: float,
    base_drain: float,
    payload_weight: float,
    wind_vx: float,
    wind_vy: float,
    storms: list[dict[str, Any]],
    active_nfzs: list[dict[str, Any]],
) -> tuple[float, float, float, bool, bool]:
    """Exact mirror of SimulationEngine MOVE physics for one tick.

    Returns (nx, ny, drain, hit_storm, hit_nfz).
    """
    storm_start = in_storm(sx, sy, storms)
    nfz_start = _point_in_nfz_list(sx, sy, active_nfzs)
    eff_speed = (
        max_speed
        * (STORM_SPEED_MULT if storm_start else 1.0)
        * (NFZ_SPEED_MULT if nfz_start else 1.0)
    )
    dx = tx - sx
    dy = ty - sy
    dist_to_t = math.hypot(dx, dy)
    if dist_to_t > EPS:
        step_len = min(dist_to_t, eff_speed)
        ux = dx / dist_to_t
        uy = dy / dist_to_t
        move_dx = ux * step_len + WIND_DRIFT_FACTOR * wind_vx
        move_dy = uy * step_len + WIND_DRIFT_FACTOR * wind_vy
    else:
        move_dx = WIND_DRIFT_FACTOR * wind_vx
        move_dy = WIND_DRIFT_FACTOR * wind_vy

    nx = _clamp_coord(sx + move_dx)
    ny = _clamp_coord(sy + move_dy)
    actual_dist = math.hypot(nx - sx, ny - sy)
    hit_storm = intersects_storm(sx, sy, nx, ny, storms)
    hit_nfz = _segment_hits_nfz_list(sx, sy, nx, ny, active_nfzs)
    mult = STORM_BATTERY_MULT if hit_storm else 1.0
    drain = (
        base_drain
        + DIST_DRAIN_COEFF * actual_dist
        + WEIGHT_DRAIN_COEFF * payload_weight
    ) * mult
    if hit_nfz:
        drain += NFZ_EXTRA_DRAIN
    return nx, ny, drain, hit_storm, hit_nfz


def _wind_compensated_target(
    sx: float,
    sy: float,
    gx: float,
    gy: float,
    eff_speed: float,
    wind_vx: float,
    wind_vy: float,
) -> tuple[float, float]:
    """Compute a clamped target point (tx, ty) that compensates for 0.35 * wind drift."""
    dx = gx - sx
    dy = gy - sy
    d = math.hypot(dx, dy)
    if d <= EPS:
        return _clamp_coord(gx), _clamp_coord(gy)

    drift_x = WIND_DRIFT_FACTOR * wind_vx
    drift_y = WIND_DRIFT_FACTOR * wind_vy

    # Desired displacement before wind is toward goal minus drift.
    # For a single tick step, we aim to cancel wind drift so net motion aligns with (gx - sx, gy - sy).
    want_x = dx - drift_x
    want_y = dy - drift_y
    if d <= eff_speed + math.hypot(drift_x, drift_y) + 2.0:
        # Close enough to try hitting the exact goal point in one step
        return _clamp_coord(sx + want_x), _clamp_coord(sy + want_y)

    # Far away: solve unit vector u such that eff_speed * u + drift aligns with (dx, dy)
    ux_g = dx / d
    uy_g = dy / d
    # Project drift perpendicular to goal direction
    perp_x = -uy_g
    perp_y = ux_g
    drift_perp = drift_x * perp_x + drift_y * perp_y
    if abs(drift_perp) < eff_speed * 0.92:
        along_mag = math.sqrt(max(0.0, eff_speed * eff_speed - drift_perp * drift_perp))
        # Aim vector in drone frame (before wind is added)
        aim_x = along_mag * ux_g - drift_perp * perp_x
        aim_y = along_mag * uy_g - drift_perp * perp_y
    else:
        aim_x = want_x
        aim_y = want_y

    aim_len = math.hypot(aim_x, aim_y)
    if aim_len <= EPS:
        return _clamp_coord(gx), _clamp_coord(gy)

    # Project along aim direction to a safe distance (keeping target in [0, MAP_SIZE])
    step_scale = max(eff_speed, min(d, eff_speed * 1.5))
    tx = sx + (aim_x / aim_len) * step_scale
    ty = sy + (aim_y / aim_len) * step_scale
    return _clamp_coord(tx), _clamp_coord(ty)


def _tangent_points(
    sx: float,
    sy: float,
    cx: float,
    cy: float,
    radius: float,
    clearance: float = 6.0,
) -> list[tuple[float, float]]:
    """Generate left and right tangent waypoints around a circular hazard."""
    r = radius + clearance
    dx = cx - sx
    dy = cy - sy
    d = math.hypot(dx, dy)
    if d <= EPS:
        return [(_clamp_coord(cx + r), _clamp_coord(cy)), (_clamp_coord(cx - r), _clamp_coord(cy))]
    if d <= r:
        # Already inside/very close: push straight outward radially and tangentially
        ux = -dx / d
        uy = -dy / d
        return [
            (_clamp_coord(sx + ux * (r + 12.0)), _clamp_coord(sy + uy * (r + 12.0))),
            (_clamp_coord(sx - uy * (r + 12.0)), _clamp_coord(sy + ux * (r + 12.0))),
            (_clamp_coord(sx + uy * (r + 12.0)), _clamp_coord(sy - ux * (r + 12.0))),
        ]
    base_ang = math.atan2(dy, dx)
    offset = math.asin(min(1.0, r / d))
    pts: list[tuple[float, float]] = []
    tan_len = math.sqrt(max(0.0, d * d - r * r))
    for sign in (-1.0, 1.0):
        ang = base_ang + sign * offset
        wx = sx + math.cos(ang) * tan_len
        wy = sy + math.sin(ang) * tan_len
        pts.append((_clamp_coord(wx), _clamp_coord(wy)))
    return pts


def _estimate_leg(
    drone_class: str,
    sx: float,
    sy: float,
    gx: float,
    gy: float,
    payload_weight: float,
    wind_vx: float,
    wind_vy: float,
    storms: list[dict[str, Any]],
    active_nfzs: list[dict[str, Any]],
    arrival_radius: float = 0.0,
) -> tuple[int, float, bool]:
    """Estimate (ticks, battery_cost, hit_nfz) for flying from (sx,sy) to within arrival_radius of (gx,gy)."""
    raw_d = math.hypot(gx - sx, gy - sy)
    d = max(0.0, raw_d - arrival_radius)
    if d <= EPS:
        return 0, 0.0, False

    spec = DRONE_SPECS[drone_class]
    max_speed = float(spec["max_speed"])
    base_drain = float(spec["base_drain"])

    storm_hit = intersects_storm(sx, sy, gx, gy, storms) if storms else False
    nfz_hit = _segment_hits_nfz_list(sx, sy, gx, gy, active_nfzs) if active_nfzs else False

    ux = (gx - sx) / raw_d
    uy = (gy - sy) / raw_d
    drift_x = WIND_DRIFT_FACTOR * wind_vx
    drift_y = WIND_DRIFT_FACTOR * wind_vy
    wind_along = drift_x * ux + drift_y * uy
    wind_perp = -drift_x * uy + drift_y * ux
    eff_speed = max_speed * (STORM_SPEED_MULT if storm_hit else 1.0)
    if abs(wind_perp) < eff_speed:
        along_air = math.sqrt(max(0.0, eff_speed * eff_speed - wind_perp * wind_perp))
        net_speed = max(1.0, along_air + wind_along)
    else:
        net_speed = max(1.0, eff_speed + wind_along)
    ticks = max(1, math.ceil(d / net_speed))

    # Engine charges drain on ground actual_dist = min(d, net_speed) after wind drift.
    step_d = min(d, d / ticks)
    per_tick = (
        base_drain
        + DIST_DRAIN_COEFF * step_d
        + WEIGHT_DRAIN_COEFF * payload_weight
    ) * (STORM_BATTERY_MULT if storm_hit else 1.0)

    total = ticks * per_tick
    if nfz_hit:
        # Rough penalty if forced to detour or clip NFZ
        total += NFZ_EXTRA_DRAIN * 2.0
    return ticks, total, nfz_hit


class SkyFleetController:
    """Coordinated fleet controller for Decode the Storm."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.map_size = float(config.get("map_size", MAP_SIZE))
        self.max_ticks = int(config.get("max_ticks", 240))
        self.hub_dock_radius = float(config.get("hub_dock_radius", HUB_DOCK_RADIUS))
        self.delivery_radius = float(config.get("delivery_radius", DELIVERY_RADIUS))
        self.charge_rate = float(config.get("charge_rate", CHARGE_RATE_PER_TICK))
        self.hubs: dict[str, dict[str, Any]] = {h["id"]: dict(h) for h in config["hubs"]}
        self.hub_ids: list[str] = [h["id"] for h in config["hubs"]]
        self.recon_schedule: dict[str, dict[str, Any]] = {
            rz["id"]: dict(rz) for rz in config.get("initial_recon_zones", [])
        }
        self.storm_warn_tick: dict[str, int] = {}
        self.drone_plans: dict[str, dict[str, Any]] = {}
        self.fallback_count: int = 0

    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Adaptive fleet draft emitted in HEAVY -> RUNNER -> SCOUT order."""
        budget = int(config["fleet_budget"])
        max_size = int(config["max_fleet_size"])
        hubs = list(config["hubs"])
        if not hubs or max_size <= 0 or budget < int(DRONE_SPECS["SCOUT"]["cost"]):
            return None

        hub_ids = [h["id"] for h in hubs]
        recon_zones = list(config.get("initial_recon_zones", []))
        total_pads = sum(int(h.get("charge_pads", 1)) for h in hubs)
        min_pads = min(int(h.get("charge_pads", 1)) for h in hubs)

        if len(hubs) >= 2:
            dists = [
                distance(hubs[i]["x"], hubs[i]["y"], hubs[j]["x"], hubs[j]["y"])
                for i in range(len(hubs))
                for j in range(i + 1, len(hubs))
            ]
            avg_hub_dist = sum(dists) / len(dists)
        else:
            avg_hub_dist = 0.0

        c_scout = int(DRONE_SPECS["SCOUT"]["cost"])
        c_runner = int(DRONE_SPECS["RUNNER"]["cost"])
        c_heavy = int(DRONE_SPECS["HEAVY"]["cost"])

        # Draft 1 HEAVY when budget >= 750 unless charging pads are severely bottlenecked
        # (prevents 2 slow HEAVYs from starving total fleet size and speed).
        if budget >= 1350:
            n_heavy = 2
        elif budget >= 750 and not (total_pads <= 5 and min_pads <= 1 and budget <= 1020):
            n_heavy = 1
        else:
            n_heavy = 0

        n_scout = 0
        n_runner = 0
        rem = budget - n_heavy * c_heavy

        if recon_zones and rem >= c_scout:
            n_scout += 1
            rem -= c_scout

        # Build core RUNNER + SCOUT backbone (~3 RUNNERs + fast SCOUT majority)
        target_pattern = ["SCOUT", "RUNNER", "SCOUT", "RUNNER", "SCOUT", "RUNNER", "SCOUT", "SCOUT"]

        idx = 0
        while (n_heavy + n_runner + n_scout) < max_size and idx < 40:
            cls = target_pattern[idx % len(target_pattern)]
            cost = int(DRONE_SPECS[cls]["cost"])
            if rem >= cost and (cls != "RUNNER" or n_runner < 3):
                if cls == "SCOUT":
                    n_scout += 1
                elif cls == "RUNNER":
                    n_runner += 1
                else:
                    n_heavy += 1
                rem -= cost
            elif rem >= c_scout:
                n_scout += 1
                rem -= c_scout
            else:
                break
            idx += 1

        # Fill any remaining budget with SCOUTs up to max_size
        while (n_heavy + n_runner + n_scout) < max_size and rem >= c_scout:
            n_scout += 1
            rem -= c_scout

        # Spend leftover credits (>= 30) on SCOUT->RUNNER upgrade when pads allow or max_size reached
        while rem >= (c_runner - c_scout) and n_scout > (1 if recon_zones else 0) and (
            (n_heavy + n_runner + n_scout) >= max_size
            or (total_pads > 5 and n_runner < 4 and avg_hub_dist < 600.0)
        ):
            n_scout -= 1
            n_runner += 1
            rem -= (c_runner - c_scout)

        if rem >= (c_heavy - c_runner) and (n_heavy + n_runner + n_scout) >= max_size and n_runner > 2:
            n_runner -= 1
            n_heavy += 1
            rem -= (c_heavy - c_runner)

        # Rank hubs by centrality + charging capacity
        cx = sum(float(h["x"]) for h in hubs) / len(hubs)
        cy = sum(float(h["y"]) for h in hubs) / len(hubs)
        ranked_hubs = sorted(
            hubs,
            key=lambda h: (
                -int(h.get("charge_pads", 1)),
                distance(float(h["x"]), float(h["y"]), cx, cy),
                h["id"],
            ),
        )
        ordered_hub_ids = [h["id"] for h in ranked_hubs]

        # Emit strictly in HEAVY -> RUNNER -> SCOUT order for same-tick relay handoffs
        classes: list[str] = (
            ["HEAVY"] * n_heavy + ["RUNNER"] * n_runner + ["SCOUT"] * n_scout
        )
        draft: list[dict[str, str]] = []
        for i, cls in enumerate(classes):
            home = ordered_hub_ids[i % len(ordered_hub_ids)]
            draft.append({"drone_class": cls, "home_hub": home})

        # Hard self-validation guard (invalid draft scores 0 on entire map)
        if not (1 <= len(draft) <= max_size):
            return None
        total_cost = sum(int(DRONE_SPECS[d["drone_class"]]["cost"]) for d in draft)
        if total_cost > budget:
            return None
        valid_hub_set = set(hub_ids)
        if any(d["home_hub"] not in valid_hub_set for d in draft):
            return None
        return draft

    # ------------------------------------------------------------------
    # Environment helpers
    # ------------------------------------------------------------------
    def _update_storm_warn_ticks(self, tick: int, storms: list[dict[str, Any]]) -> None:
        for s in storms:
            sid = s["id"]
            if s.get("surge_status") == "WARNING":
                if sid not in self.storm_warn_tick:
                    self.storm_warn_tick[sid] = tick
            elif s.get("surge_status") == "CALM":
                self.storm_warn_tick.pop(sid, None)

    def _predict_storms(
        self,
        storms: list[dict[str, Any]],
        current_tick: int,
        wind_vx: float,
        wind_vy: float,
        wind_forecast: list[dict[str, Any]],
        steps_ahead: int,
    ) -> list[dict[str, Any]]:
        """Predict storm positions and surge-ramped radii `steps_ahead` ticks forward."""
        out: list[dict[str, Any]] = []
        wf_sorted = sorted(wind_forecast, key=lambda w: w["tick"])
        for s in storms:
            x, y = float(s["x"]), float(s["y"])
            vx, vy = float(s["vx"]), float(s["vy"])
            base_r = float(s.get("base_radius", s["radius"]))
            cur_r = float(s["radius"])
            target_r = float(s.get("target_radius", base_r))
            status = s.get("surge_status", "CALM")
            warn_t = self.storm_warn_tick.get(s["id"])

            wvx, wvy = wind_vx, wind_vy
            r = cur_r
            for k in range(1, steps_ahead + 1):
                t = current_tick + k
                for entry in wf_sorted:
                    if entry["tick"] <= t:
                        wvx, wvy = float(entry["vx"]), float(entry["vy"])
                nx = x + vx + STORM_WIND_COUPLING * wvx
                ny = y + vy + STORM_WIND_COUPLING * wvy
                if nx < 0.0:
                    nx = -nx
                    if vx < 0.0:
                        vx = -vx
                elif nx > self.map_size:
                    nx = 2.0 * self.map_size - nx
                    if vx > 0.0:
                        vx = -vx
                if ny < 0.0:
                    ny = -ny
                    if vy < 0.0:
                        vy = -vy
                elif ny > self.map_size:
                    ny = 2.0 * self.map_size - ny
                    if vy > 0.0:
                        vy = -vy
                x = _clamp_coord(nx)
                y = _clamp_coord(ny)

                if status == "WARNING" and warn_t is not None:
                    surge_start = warn_t + 10
                    if t >= surge_start:
                        ramp = _clamp01((t - surge_start) / 5.0)
                        r = base_r + (target_r - base_r) * ramp
                    else:
                        r = base_r
                elif status == "SURGE":
                    r = max(cur_r, target_r)
                else:
                    r = base_r
            out.append({"id": s["id"], "x": x, "y": y, "vx": vx, "vy": vy, "radius": r})
        return out

    def _effective_nfzs(
        self,
        tick: int,
        nfzs: list[dict[str, Any]],
        include_soon: bool = False,
        horizon: int = 4,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for z in nfzs:
            if z.get("status") == "ACTIVE":
                out.append(z)
            elif include_soon and z.get("status") == "WARNING":
                if int(z.get("start_tick", 9999)) - tick <= horizon:
                    out.append(z)
        return out

    def _hub_at_drone(self, drone: dict[str, Any], hubs: list[dict[str, Any]]) -> dict[str, Any] | None:
        dx, dy = float(drone["x"]), float(drone["y"])
        for h in hubs:
            if distance(dx, dy, float(h["x"]), float(h["y"])) <= self.hub_dock_radius:
                return h
        return None

    def _choose_charging_hub(
        self,
        drone: dict[str, Any],
        hubs: list[dict[str, Any]],
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        pad_demand: dict[str, int],
        tick: int,
    ) -> tuple[dict[str, Any], float, int]:
        """Select best hub to charge/shelter at, returning (hub, est_cost, est_ticks)."""
        dx, dy = float(drone["x"]), float(drone["y"])
        pw = float(drone["payload_weight"])
        dcls = drone["drone_class"]
        bat = float(drone["battery"])

        best_hub = min(hubs, key=lambda h: (distance(dx, dy, float(h["x"]), float(h["y"])), h["id"]))
        best_score = -1e18
        best_cost = 0.0
        best_ticks = 0

        for h in hubs:
            hx, hy = float(h["x"]), float(h["y"])
            ticks, cost, hit_nfz = _estimate_leg(
                dcls, dx, dy, hx, hy, pw, wind_vx, wind_vy, storms, active_nfzs, self.hub_dock_radius - 1.0
            )
            reachable = bat >= cost + 1.5
            pstatus = h.get("power_status", "ONLINE")
            blackout_in = h.get("blackout_in")
            blackout_end = h.get("blackout_end")

            score = -ticks * 4.0 - cost * 0.8
            if not reachable:
                score -= 5000.0
            if hit_nfz:
                score -= 600.0

            if pstatus == "OUTAGE":
                if blackout_end is not None and blackout_end - tick > ticks + 8:
                    score -= 400.0
                else:
                    score -= 120.0
            elif pstatus == "WARNING":
                if blackout_in is not None and blackout_in < ticks + 6:
                    score -= 220.0

            pads = max(1, int(h.get("charge_pads", 1)))
            congestion = pad_demand.get(h["id"], 0)
            if congestion >= pads:
                pen = 45.0 if bat >= cost + 18.0 else 15.0
                score -= pen * (congestion - pads + 1)

            waiting = int(h.get("waiting_orders", 0))
            score += min(waiting, 12) * 3.0

            if score > best_score:
                best_score = score
                best_hub = h
                best_cost = cost
                best_ticks = ticks

        return best_hub, best_cost, best_ticks

    def _safe_reserve(self, drone: dict[str, Any], tick: int) -> float:
        remaining = max(0, self.max_ticks - tick)
        base = 10.0 if drone["drone_class"] != "SCOUT" else 8.5
        if remaining < 40:
            # Smooth linear taper instead of abrupt step drops (prevents RTB oscillation)
            base = 4.0 + (base - 4.0) * (remaining / 40.0)
        return base

    def _min_escape_cost(
        self,
        drone: dict[str, Any],
        hubs: list[dict[str, Any]],
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        prefer_powered: bool = True,
    ) -> tuple[float, dict[str, Any]]:
        dx, dy = float(drone["x"]), float(drone["y"])
        pw = float(drone["payload_weight"])
        dcls = drone["drone_class"]
        best_cost = 1e9
        best_hub = hubs[0]
        for h in hubs:
            if prefer_powered and h.get("power_status") == "OUTAGE":
                continue
            _, cost, _ = _estimate_leg(
                dcls, dx, dy, float(h["x"]), float(h["y"]), pw,
                wind_vx, wind_vy, storms, active_nfzs, self.hub_dock_radius - 1.0,
            )
            if cost < best_cost:
                best_cost = cost
                best_hub = h
        if best_cost >= 1e8 and prefer_powered:
            return self._min_escape_cost(drone, hubs, storms, active_nfzs, wind_vx, wind_vy, prefer_powered=False)
        return best_cost, best_hub

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def _nav_goal_for_delivery(
        self,
        ox: float,
        oy: float,
        sx: float,
        sy: float,
        active_nfzs: list[dict[str, Any]],
    ) -> tuple[float, float, bool]:
        """Return target point inside DELIVERY_RADIUS of (ox, oy), outside active NFZ if possible."""
        safe_r = self.delivery_radius - 1.0
        if not _point_in_nfz_list(ox, oy, active_nfzs):
            # Aim near edge closest to drone to save ticks and battery
            d = distance(sx, sy, ox, oy)
            if d <= safe_r:
                return _clamp_coord(sx), _clamp_coord(sy), True
            ux = (sx - ox) / d
            uy = (sy - oy) / d
            return _clamp_coord(ox + ux * (safe_r * 0.85)), _clamp_coord(oy + uy * (safe_r * 0.85)), True

        # Order center is inside an active NFZ: check points on delivery radius circle
        best_pt: tuple[float, float] | None = None
        best_dist = 1e9
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            px = _clamp_coord(ox + math.cos(ang) * safe_r)
            py = _clamp_coord(oy + math.sin(ang) * safe_r)
            if not _point_in_nfz_list(px, py, active_nfzs):
                dd = distance(sx, sy, px, py)
                if dd < best_dist:
                    best_dist = dd
                    best_pt = (px, py)
        if best_pt is not None:
            return best_pt[0], best_pt[1], True
        return _clamp_coord(ox), _clamp_coord(oy), False

    def _safe_move_action(
        self,
        drone: dict[str, Any],
        gx: float,
        gy: float,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        warn_nfzs: list[dict[str, Any]],
        hubs: list[dict[str, Any]],
        label: str,
        allow_storm: bool = True,
        arrival_radius: float = 0.0,
    ) -> dict[str, Any]:
        """Choose the best wind-compensated, hazard-avoiding, battery-safe MOVE (or safe IDLE)."""
        did = drone["id"]
        sx, sy = float(drone["x"]), float(drone["y"])
        bat = float(drone["battery"])
        pw = float(drone["payload_weight"])
        max_speed = float(drone["max_speed"])
        base_drain = float(DRONE_SPECS[drone["drone_class"]]["base_drain"])

        storm_start = in_storm(sx, sy, storms)
        nfz_start = _point_in_nfz_list(sx, sy, active_nfzs)
        eff_speed = (
            max_speed
            * (STORM_SPEED_MULT if storm_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )

        # If target is already inside arrival_radius, no need to go past center
        raw_gx, raw_gy = gx, gy
        if arrival_radius > 0.5:
            d_goal = distance(sx, sy, gx, gy)
            if d_goal > arrival_radius:
                ux = (sx - gx) / d_goal
                uy = (sy - gy) / d_goal
                gx = _clamp_coord(gx + ux * (arrival_radius * 0.80))
                gy = _clamp_coord(gy + uy * (arrival_radius * 0.80))

        # Candidate waypoints: direct wind-compensated + tangents around blocking hazards
        candidates: list[tuple[float, float]] = [
            _wind_compensated_target(sx, sy, gx, gy, eff_speed, wind_vx, wind_vy),
            (_clamp_coord(gx), _clamp_coord(gy)),
        ]

        # Test direct path for blocking NFZs and storms
        nx0, ny0, _, s_hit0, n_hit0 = _simulate_move(
            sx, sy, candidates[0][0], candidates[0][1],
            max_speed, base_drain, pw, wind_vx, wind_vy, storms, active_nfzs,
        )

        # Add tangent detours for any active or imminent NFZ near path
        for z in active_nfzs:
            if n_hit0 or segment_intersects_circle(sx, sy, gx, gy, z["x"], z["y"], z["radius"] + 12.0):
                for wx, wy in _tangent_points(sx, sy, z["x"], z["y"], z["radius"], clearance=10.0):
                    candidates.append(_wind_compensated_target(sx, sy, wx, wy, eff_speed, wind_vx, wind_vy))
                    candidates.append((wx, wy))

        # If escaping a WARNING NFZ about to activate, add outward tangent
        for z in warn_nfzs:
            if segment_intersects_circle(sx, sy, nx0, ny0, z["x"], z["y"], z["radius"] + 4.0):
                for wx, wy in _tangent_points(sx, sy, z["x"], z["y"], z["radius"], clearance=8.0):
                    candidates.append((wx, wy))

        # Add tangent detours for blocking storms
        for s in storms:
            if s_hit0 or segment_intersects_circle(sx, sy, nx0, ny0, s["x"], s["y"], s["radius"]):
                for wx, wy in _tangent_points(sx, sy, s["x"], s["y"], s["radius"], clearance=6.0):
                    candidates.append(_wind_compensated_target(sx, sy, wx, wy, eff_speed, wind_vx, wind_vy))

        # Deduplicate close candidates
        uniq: list[tuple[float, float]] = []
        for tx, ty in candidates:
            cx, cy = _clamp_coord(tx), _clamp_coord(ty)
            if all(abs(cx - ux) + abs(cy - uy) > 1.5 for ux, uy in uniq):
                uniq.append((cx, cy))

        # Score each candidate move
        start_dist = distance(sx, sy, gx, gy)
        best_choice: tuple[float, float, float] | None = None
        best_score = -1e18

        for tx, ty in uniq:
            nx, ny, drain, s_hit, n_hit = _simulate_move(
                sx, sy, tx, ty,
                max_speed, base_drain, pw, wind_vx, wind_vy, storms, active_nfzs,
            )
            # Hard non-glide battery check!
            if bat + EPS < drain:
                continue

            new_dist = distance(nx, ny, gx, gy)
            progress = start_dist - new_dist
            score = progress * 3.0 - drain * 1.1

            if n_hit:
                score -= 2000.0
            if s_hit:
                if not allow_storm:
                    score -= 120.0
                else:
                    # Penalize extra drain & speed loss naturally, plus modest buffer
                    score -= 18.0
            if not n_hit and _segment_hits_nfz_list(sx, sy, nx, ny, warn_nfzs):
                score -= 15.0

            # Bonus if this single step actually lands inside the hub dock radius (survives even at 0.0 bat!)
            if arrival_radius > 0.5 and distance(nx, ny, raw_gx, raw_gy) <= self.hub_dock_radius:
                score += 120.0

            # Avoid moving out of range of any hub if low battery (non-kamikaze guard)
            if bat - drain < 12.0:
                d_any_hub = min(distance(nx, ny, float(h["x"]), float(h["y"])) for h in hubs)
                if d_any_hub > self.hub_dock_radius and (bat - drain) < d_any_hub * 0.04 + 1.0:
                    score -= 300.0

            if score > best_score:
                best_score = score
                best_choice = (tx, ty, drain)

        if best_choice is not None:
            return {
                "type": "MOVE",
                "drone_id": did,
                "x": round(best_choice[0], 3),
                "y": round(best_choice[1], 3),
                "debug_label": label[:32],
            }

        # No safe MOVE exists: idle (0.0 drain if docked at hub)
        return {"type": "IDLE", "drone_id": did, "debug_label": "safe_idle"}

    # ------------------------------------------------------------------
    # Route generation & scoring (Phase 2)
    # ------------------------------------------------------------------
    def _score_route(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        route_orders: list[dict[str, Any]],
        tick: int,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        hubs: list[dict[str, Any]],
        reserve: float,
    ) -> tuple[float, list[str], float, int] | None:
        """Evaluate delivering `route_orders` from `hub` with `drone`.

        Returns (score, ordered_ids, total_battery, total_ticks) or None if infeasible.
        """
        dcls = drone["drone_class"]
        dx, dy = float(drone["x"]), float(drone["y"])
        hx, hy = float(hub["x"]), float(hub["y"])
        max_bat = float(drone["max_battery"])
        cur_bat = float(drone["battery"])
        max_pay = float(drone["max_payload"])

        total_w = sum(float(o["weight"]) for o in route_orders)
        if total_w > max_pay + EPS:
            return None

        at_pickup = distance(dx, dy, hx, hy) <= self.hub_dock_radius
        if at_pickup:
            to_hub_ticks, to_hub_bat = 0, 0.0
        else:
            to_hub_ticks, to_hub_bat, nfz_p = _estimate_leg(
                dcls, dx, dy, hx, hy, float(drone["payload_weight"]),
                wind_vx, wind_vy, storms, active_nfzs, self.hub_dock_radius - 1.0,
            )
            if nfz_p and cur_bat < to_hub_bat + reserve:
                return None

        load_tick = tick + to_hub_ticks
        depart_tick = load_tick + 1  # 1 tick to LOAD

        # Enumerate delivery order permutations (route size <= 4 -> max 24 perms)
        best_res: tuple[float, list[str], float, int] | None = None
        on_time_slack = 1

        for perm in permutations(route_orders):
            cx, cy = hx, hy
            t_cur = depart_tick
            w_cur = total_w
            bat_trip = 0.0
            total_value = 0.0
            total_work = 0.0
            late_count = 0
            min_fresh = 1.0
            feasible = True

            for o in perm:
                ox, oy = float(o["x"]), float(o["y"])
                leg_ticks, leg_bat, leg_nfz = _estimate_leg(
                    dcls, cx, cy, ox, oy, w_cur,
                    wind_vx, wind_vy, storms, active_nfzs, self.delivery_radius - 1.0,
                )
                if leg_nfz:
                    # Extra buffer for detouring around active NFZ
                    leg_ticks += 3
                    leg_bat += 4.0
                t_arr = t_cur + leg_ticks
                if t_arr >= self.max_ticks:
                    feasible = False
                    break
                if t_arr > int(o["expire_tick"]):
                    feasible = False
                    break

                # Airborne deliver drain (conservative storm check)
                deliv_drain = 0.3 * (STORM_BATTERY_MULT if in_storm(ox, oy, storms) else 1.0)
                bat_trip += leg_bat + deliv_drain
                w_cur = max(0.0, w_cur - float(o["weight"]))
                cx, cy = ox, oy
                t_cur = t_arr + 1  # 1 tick for DELIVER action

                pw = PRIORITY_WEIGHT.get(o["priority"], 1.0)
                base_val = float(o["base_reward"]) * pw
                fresh = _predict_freshness(o, load_tick, t_arr)
                if fresh < min_fresh:
                    min_fresh = fresh
                fresh_val = base_val * fresh
                dl = int(o["deadline_tick"])
                if t_arr <= dl - on_time_slack:
                    pts = fresh_val * 700.0
                    if o["priority"] in ("CRITICAL", "URGENT"):
                        span = max(1, dl - int(o.get("spawn_tick") or 0))
                        slack = _clamp01((dl - t_arr) / span)
                        pts += fresh_val * slack * 60.0
                elif t_arr <= dl:
                    # Borderline on-time: gentle discount for ETA uncertainty
                    pts = fresh_val * 670.0
                else:
                    # Grace window late delivery: discounted so on-time always wins
                    pts = fresh_val * 205.0
                    late_count += 1

                origin = self.hubs.get(o["origin_hub_id"], hub)
                work = (float(o["weight"]) + WORK_WEIGHT_FLOOR) * distance(
                    float(origin["x"]), float(origin["y"]), ox, oy
                )
                total_value += pts
                total_work += work

            if not feasible:
                continue
            # Never piggyback a late order into a multi-order batch
            if len(route_orders) > 1 and late_count > 0:
                continue

            # Nearest hub return after last delivery
            ret_ticks = 999
            ret_bat = 1e9
            for h in hubs:
                rt, rb, r_nfz = _estimate_leg(
                    dcls, cx, cy, float(h["x"]), float(h["y"]), 0.0,
                    wind_vx, wind_vy, storms, active_nfzs, self.hub_dock_radius - 1.0,
                )
                if r_nfz:
                    rb += 4.0
                    rt += 2
                if h.get("power_status") == "OUTAGE":
                    rb += 2.0
                if rb < ret_bat:
                    ret_bat = rb
                    ret_ticks = rt

            trip_total_bat = bat_trip + ret_bat
            # Trip must fit inside max_battery (after charging if docked) or current battery
            if trip_total_bat + reserve > max_bat:
                continue

            # Charge time needed if starting at pickup hub
            need_bat = to_hub_bat + trip_total_bat + reserve
            if cur_bat < need_bat:
                if at_pickup and hub.get("power_status") != "OUTAGE":
                    charge_ticks = math.ceil((need_bat - cur_bat) / self.charge_rate)
                else:
                    # Cannot charge enough before leaving from here
                    if cur_bat < to_hub_bat + trip_total_bat + max(3.0, reserve * 0.5):
                        continue
                    charge_ticks = 0
            else:
                charge_ticks = 0

            total_ticks = to_hub_ticks + charge_ticks + (t_cur - depart_tick) + ret_ticks + 1
            if tick + total_ticks > self.max_ticks + ret_ticks:
                # Allow finishing deliveries even if not returning after tick 240
                if tick + to_hub_ticks + charge_ticks + (t_cur - depart_tick) > self.max_ticks:
                    continue

            # Combined efficiency-aware objective:
            # Direct order value + modest credit for (weight+2)*dist efficiency work
            eff_credit = total_work * 0.14
            # Multi-order batch synergy: modest bonus when all orders are on time & fresh
            batch_bonus = (len(route_orders) - 1) * (75.0 if min_fresh >= 0.85 else 0.0) if late_count == 0 else 0.0
            # Discourage wasting HEAVY drones on light solo trips
            class_penalty = 0.0
            if dcls == "HEAVY" and total_w < 7.0 and len(route_orders) == 1:
                class_penalty = 450.0
            elif dcls == "HEAVY" and total_w >= 8.0:
                class_penalty = -150.0

            denom = max(3.0, total_ticks * 1.15 + (bat_trip + ret_bat) * 0.35)
            score = (total_value + eff_credit + batch_bonus - class_penalty) / denom
            if best_res is None or score > best_res[0]:
                best_res = (
                    score,
                    [o["id"] for o in perm],
                    to_hub_bat + bat_trip + ret_bat,
                    total_ticks,
                )

        return best_res

    def _best_routes_for_drone(
        self,
        drone: dict[str, Any],
        available: list[dict[str, Any]],
        hubs: list[dict[str, Any]],
        tick: int,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
    ) -> list[tuple[float, str, list[str], float, int]]:
        """Generate top candidate (score, hub_id, order_ids, total_bat, total_ticks) for one drone."""
        max_pay = float(drone["max_payload"])
        reserve = self._safe_reserve(drone, tick)
        by_hub: dict[str, list[dict[str, Any]]] = {}
        for o in available:
            if float(o["weight"]) <= max_pay + EPS:
                by_hub.setdefault(o["hub_id"], []).append(o)

        results: list[tuple[float, str, list[str], float, int]] = []
        max_batch = 4 if drone["drone_class"] == "HEAVY" else (3 if drone["drone_class"] == "RUNNER" else 2)

        for hid, orders in by_hub.items():
            hub = self.hubs.get(hid)
            if hub is None:
                continue
            # Sort & cap candidate pool per hub for bounded deterministic runtime
            orders_sorted = sorted(
                orders,
                key=lambda o: (
                    -PRIORITY_WEIGHT.get(o["priority"], 1.0) * float(o["base_reward"]),
                    int(o["deadline_tick"]),
                    o["id"],
                ),
            )[:16]

            # 1. Single orders (top 12)
            for o in orders_sorted[:12]:
                res = self._score_route(
                    drone, hub, [o], tick, wind_vx, wind_vy, storms, active_nfzs, hubs, reserve
                )
                if res is not None:
                    results.append((res[0], hid, res[1], res[2], res[3]))

            # 2. Greedy multi-order batches anchored on top 6 seeds
            if max_batch >= 2 and len(orders_sorted) >= 2:
                for seed in orders_sorted[:6]:
                    batch = [seed]
                    rem_w = max_pay - float(seed["weight"])
                    sx, sy = float(seed["x"]), float(seed["y"])
                    # Pick nearest compatible orders to the seed
                    neighbors = sorted(
                        (o for o in orders_sorted if o["id"] != seed["id"]),
                        key=lambda o: (
                            distance(sx, sy, float(o["x"]), float(o["y"])),
                            int(o["deadline_tick"]),
                            o["id"],
                        ),
                    )
                    for nb in neighbors:
                        if len(batch) >= max_batch:
                            break
                        if float(nb["weight"]) <= rem_w + EPS:
                            cand = batch + [nb]
                            res = self._score_route(
                                drone, hub, cand, tick, wind_vx, wind_vy, storms, active_nfzs, hubs, reserve
                            )
                            if res is not None:
                                results.append((res[0], hid, res[1], res[2], res[3]))
                                batch = cand
                                rem_w -= float(nb["weight"])

        results.sort(key=lambda r: (-r[0], r[1], tuple(r[2])))
        return results[:12]

    # ------------------------------------------------------------------
    # Main decision loop
    # ------------------------------------------------------------------
    def _decide_impl(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        tick = int(state["tick"])
        wind_vx = float(state["wind"]["vx"])
        wind_vy = float(state["wind"]["vy"])
        wind_forecast = state.get("wind_forecast", [])
        storms = state.get("storms", [])
        nfzs = state.get("no_fly_zones", [])
        hubs = state["hubs"]
        hub_map = {h["id"]: h for h in hubs}
        drones = [d for d in state["drones"] if not d["crashed"]]
        orders_list = state["orders"]
        orders = {o["id"]: o for o in orders_list}

        self._update_storm_warn_ticks(tick, storms)
        active_nfzs = self._effective_nfzs(tick, nfzs, include_soon=False)
        warn_nfzs = [z for z in nfzs if z.get("status") == "WARNING" and int(z["start_tick"]) - tick <= 15]
        # Slightly predicted storms for 1-step routing
        pred_storms = self._predict_storms(storms, tick, wind_vx, wind_vy, wind_forecast, steps_ahead=1)

        # Clean up dead drones or invalid/completed plans
        alive_ids = {d["id"] for d in drones}
        for did in list(self.drone_plans.keys()):
            if did not in alive_ids:
                self.drone_plans.pop(did, None)
                continue
            plan = self.drone_plans[did]
            mode = plan.get("mode")
            if mode == "recon":
                zid = plan.get("zone_id")
                if not any(rz["id"] == zid for rz in state.get("recon_zones", [])):
                    rz_info = self.recon_schedule.get(zid)
                    if rz_info is None or tick > int(rz_info["expire_tick"]) or (
                        tick >= int(rz_info["active_tick"]) and not any(rz["id"] == zid for rz in state.get("recon_zones", []))
                    ):
                        self.drone_plans.pop(did, None)
            elif mode == "rtb_charge":
                # Release RTB lock only once drone docks at a hub (or has plenty of battery)
                d_obj = next((dd for dd in drones if dd["id"] == did), None)
                if d_obj is None or self._hub_at_drone(d_obj, hubs) is not None:
                    self.drone_plans.pop(did, None)
            elif mode == "pickup":
                # Keep only orders that are still AVAILABLE at the target hub
                valid_oids = [
                    oid for oid in plan.get("order_ids", [])
                    if oid in orders and orders[oid]["status"] == "AVAILABLE" and orders[oid]["hub_id"] == plan.get("hub_id")
                ]
                if not valid_oids or tick - plan.get("created_tick", tick) > 12:
                    self.drone_plans.pop(did, None)
                else:
                    plan["order_ids"] = valid_oids

        # Track pad demand for charging coordination
        pad_demand: dict[str, int] = {h["id"]: 0 for h in hubs}
        docked_pad_demand: dict[str, int] = {h["id"]: 0 for h in hubs}
        actions_by_drone: dict[str, dict[str, Any]] = {}
        unloaded_this_tick: dict[str, set[str]] = {}  # hub_id -> set of order_ids unloaded by earlier drones

        # --------------------------------------------------------------
        # 1. Determine drones with cargo (deliver / relay / emergency RTB)
        #    and drones that MUST charge / escape low battery
        # --------------------------------------------------------------
        claimed_orders: set[str] = set()
        for d in drones:
            for oid in d["cargo"]:
                claimed_orders.add(oid)

        for d in drones:
            did = d["id"]
            dx, dy = float(d["x"]), float(d["y"])
            bat = float(d["battery"])
            here = self._hub_at_drone(d, hubs)
            reserve = self._safe_reserve(d, tick)

            if not d["cargo"]:
                continue

            # A. Deliver any cargo already within DELIVERY_RADIUS (non-kamikaze guard)
            in_range = [
                orders[oid] for oid in d["cargo"]
                if oid in orders and distance(dx, dy, float(orders[oid]["x"]), float(orders[oid]["y"])) <= self.delivery_radius
            ]
            if in_range:
                # Pick highest priority/soonest deadline
                target_o = max(
                    in_range,
                    key=lambda o: (PRIORITY_WEIGHT.get(o["priority"], 1.0), -int(o["deadline_tick"]), o["id"]),
                )
                deliv_drain = 0.0
                if here is None:
                    mult = STORM_BATTERY_MULT if in_storm(dx, dy, storms) else 1.0
                    deliv_drain = 0.3 * mult
                    if _point_in_nfz_list(dx, dy, active_nfzs):
                        deliv_drain += NFZ_EXTRA_DRAIN
                if bat + EPS >= deliv_drain:
                    actions_by_drone[did] = {
                        "type": "DELIVER",
                        "drone_id": did,
                        "order_id": target_o["id"],
                        "debug_label": f"deliv_{target_o['priority'][:4]}",
                    }
                    continue
                # Else fall through to emergency RTB / IDLE

            # B. Check if drone MUST return to charge right now (every tick check!)
            #    With hysteresis: once locked in rtb_charge, stay committed until docked.
            esc_cost_cur, _ = self._min_escape_cost(d, hubs, storms, active_nfzs, wind_vx, wind_vy)
            esc_cost_pred, _ = self._min_escape_cost(d, hubs, pred_storms, active_nfzs, wind_vx, wind_vy)
            esc_cost = max(esc_cost_cur, esc_cost_pred)
            rtb_locked = self.drone_plans.get(did, {}).get("mode") == "rtb_charge"
            if here is not None and here.get("power_status") != "OUTAGE":
                self.drone_plans.pop(did, None)
                # If docked and battery is too low to complete next cargo delivery + return, charge first
                next_o = min(
                    (orders[oid] for oid in d["cargo"] if oid in orders),
                    key=lambda o: (distance(dx, dy, float(o["x"]), float(o["y"])), int(o["deadline_tick"])),
                    default=None,
                )
                if next_o is not None:
                    _, leg_c, _ = _estimate_leg(
                        d["drone_class"], dx, dy, float(next_o["x"]), float(next_o["y"]),
                        float(d["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                        self.delivery_radius - 1.0,
                    )
                    rem_w = max(0.0, float(d["payload_weight"]) - float(next_o["weight"]))
                    ret_c = min(
                        _estimate_leg(
                            d["drone_class"], float(next_o["x"]), float(next_o["y"]),
                            float(h["x"]), float(h["y"]), rem_w, wind_vx, wind_vy, storms, active_nfzs,
                            self.hub_dock_radius - 1.0,
                        )[1]
                        for h in hubs
                    )
                    if bat < leg_c + ret_c + min(reserve, 5.0) and bat < float(d["max_battery"]) - 1.0:
                        pad_demand[here["id"]] += 1
                        docked_pad_demand[here["id"]] += 1
                        actions_by_drone[did] = {
                            "type": "CHARGE",
                            "drone_id": did,
                            "hub_id": here["id"],
                            "debug_label": "chg_cargo",
                        }
                        continue
            elif rtb_locked or bat < esc_cost + max(5.0, reserve * 0.75) + (
                float(d["payload_weight"]) * 0.6 if in_storm(dx, dy, storms) else 0.0
            ):
                # Airborne and close to escape threshold -> lock RTB until docked!
                # If already locked to a hub, stick with it unless unreachable/much worse
                locked_hid = self.drone_plans.get(did, {}).get("hub_id") if rtb_locked else None
                ch_hub = None
                if locked_hid and locked_hid in hub_map:
                    lh = hub_map[locked_hid]
                    _, lcost, _ = _estimate_leg(
                        d["drone_class"], dx, dy, float(lh["x"]), float(lh["y"]),
                        float(d["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                        self.hub_dock_radius - 1.0,
                    )
                    if bat >= lcost + 0.5:
                        ch_hub = lh
                if ch_hub is None:
                    ch_hub, _, _ = self._choose_charging_hub(d, hubs, storms, active_nfzs, wind_vx, wind_vy, pad_demand, tick)
                self.drone_plans[did] = {"mode": "rtb_charge", "hub_id": ch_hub["id"], "created_tick": tick}
                pad_demand[ch_hub["id"]] += 1
                actions_by_drone[did] = self._safe_move_action(
                    d, float(ch_hub["x"]), float(ch_hub["y"]),
                    wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                    f"rtb_{ch_hub['id']}", allow_storm=True, arrival_radius=self.hub_dock_radius - 1.0,
                )
                continue

            # C. Non-perishable relay unload check if docked at an intermediate hub or executing a relay plan
            plan = self.drone_plans.get(did)
            if plan and plan.get("mode") == "relay":
                relay_hid = plan.get("relay_hub_id")
                relay_oids = [oid for oid in d["cargo"] if oid in orders and not orders[oid].get("perishable", False)]
                if relay_hid and relay_hid in hub_map and relay_oids:
                    if here is not None and here["id"] == relay_hid:
                        unloaded_this_tick.setdefault(here["id"], set()).update(relay_oids)
                        self.drone_plans.pop(did, None)
                        actions_by_drone[did] = {
                            "type": "UNLOAD",
                            "drone_id": did,
                            "hub_id": here["id"],
                            "order_ids": relay_oids,
                            "debug_label": f"relay_drop_{len(relay_oids)}",
                        }
                        continue
                    rh = hub_map[relay_hid]
                    actions_by_drone[did] = self._safe_move_action(
                        d, float(rh["x"]), float(rh["y"]),
                        wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                        f"relay_{relay_hid}", allow_storm=True, arrival_radius=self.hub_dock_radius - 1.0,
                    )
                    continue
                else:
                    self.drone_plans.pop(did, None)

            if here is not None:
                relay_ids: list[str] = []
                for oid in d["cargo"]:
                    o = orders.get(oid)
                    if o is None or o.get("perishable", False):
                        continue
                    d_here = distance(float(here["x"]), float(here["y"]), float(o["x"]), float(o["y"]))
                    if here["id"] != o["origin_hub_id"] and d["drone_class"] == "HEAVY" and d_here > 180.0:
                        has_receiver = any(
                            other["id"] != did
                            and not other["cargo"]
                            and other["drone_class"] in ("SCOUT", "RUNNER")
                            and float(other["max_payload"]) >= float(o["weight"])
                            and self._hub_at_drone(other, hubs) is not None
                            and self._hub_at_drone(other, hubs)["id"] == here["id"]
                            and float(other["battery"]) >= 35.0
                            for other in drones
                        )
                        if has_receiver:
                            relay_ids.append(oid)
                if relay_ids:
                    unloaded_this_tick.setdefault(here["id"], set()).update(relay_ids)
                    actions_by_drone[did] = {
                        "type": "UNLOAD",
                        "drone_id": did,
                        "hub_id": here["id"],
                        "order_ids": relay_ids,
                        "debug_label": "relay_unload",
                    }
                    continue

            # D. Choose next cargo item to deliver (follow planned sequence when valid, else deadline/freshness)
            cargo_orders = [orders[oid] for oid in d["cargo"] if oid in orders]
            if cargo_orders:
                target_o = None
                if plan and plan.get("mode") == "delivering":
                    planned_ids = plan.get("order_ids", [])
                    for poid in planned_ids:
                        if poid in d["cargo"] and poid in orders:
                            target_o = orders[poid]
                            break
                if target_o is None:
                    target_o = min(
                        cargo_orders,
                        key=lambda o: (
                            0 if int(o["deadline_tick"]) - tick <= 12 else 1,
                            -float(o.get("freshness_decay", 0.0)),
                            int(o["deadline_tick"]),
                            distance(dx, dy, float(o["x"]), float(o["y"])),
                            o["id"],
                        ),
                    )
                gx, gy, outside_nfz = self._nav_goal_for_delivery(
                    float(target_o["x"]), float(target_o["y"]), dx, dy, active_nfzs
                )
                if not outside_nfz:
                    # Wait safely outside NFZ or return to nearest hub
                    ch_hub, _, _ = self._choose_charging_hub(d, hubs, pred_storms, active_nfzs, wind_vx, wind_vy, pad_demand, tick)
                    actions_by_drone[did] = self._safe_move_action(
                        d, float(ch_hub["x"]), float(ch_hub["y"]),
                        wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                        "nfz_wait", allow_storm=False, arrival_radius=self.hub_dock_radius - 1.0,
                    )
                    continue

                actions_by_drone[did] = self._safe_move_action(
                    d, gx, gy,
                    wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                    f"drop_{target_o['priority'][:4]}", allow_storm=True, arrival_radius=0.0,
                )

        # --------------------------------------------------------------
        # 2. Recon assignment (Phase 4): assign 1 drone per unscanned zone
        # --------------------------------------------------------------
        active_or_soon_recon = [
            rz for rz in self.recon_schedule.values()
            if tick <= int(rz["expire_tick"])
            and (
                tick < int(rz["active_tick"])
                or any(vr["id"] == rz["id"] for vr in state.get("recon_zones", []))
            )
        ]
        # Track already assigned recon zones
        assigned_zones: set[str] = set()
        for did, plan in self.drone_plans.items():
            if plan.get("mode") == "recon" and did not in actions_by_drone:
                assigned_zones.add(plan["zone_id"])

        for rz in sorted(active_or_soon_recon, key=lambda r: (int(r["active_tick"]), r["id"])):
            zid = rz["id"]
            if zid in assigned_zones:
                continue
            # Only start dispatching when within travel window (active_tick - 30)
            if int(rz["active_tick"]) - tick > 32:
                continue
            candidates = [
                d for d in drones
                if d["id"] not in actions_by_drone
                and not d["cargo"]
                and float(d["battery"]) >= 45.0
                and self.drone_plans.get(d["id"], {}).get("mode") != "recon"
            ]
            if not candidates:
                continue
            # Strongly prefer SCOUT (sensor_radius 160)
            best_d = min(
                candidates,
                key=lambda d: (
                    0 if d["drone_class"] == "SCOUT" else (1 if d["drone_class"] == "RUNNER" else 2),
                    distance(float(d["x"]), float(d["y"]), float(rz["x"]), float(rz["y"])),
                    d["id"],
                ),
            )
            self.drone_plans[best_d["id"]] = {"mode": "recon", "zone_id": zid, "created_tick": tick}
            assigned_zones.add(zid)

        # Execute recon plans
        for d in drones:
            did = d["id"]
            if did in actions_by_drone:
                continue
            plan = self.drone_plans.get(did)
            if not plan or plan.get("mode") != "recon":
                continue
            rz = self.recon_schedule.get(plan["zone_id"])
            if rz is None:
                self.drone_plans.pop(did, None)
                continue
            sr = float(d["sensor_radius"]) - 6.0  # Safe sweep margin
            zx, zy = float(rz["x"]), float(rz["y"])
            dx, dy = float(d["x"]), float(d["y"])
            bat = float(d["battery"])
            esc_cost, _ = self._min_escape_cost(d, hubs, storms, active_nfzs, wind_vx, wind_vy)
            if bat < esc_cost + 8.0:
                # Must abort recon and recharge
                self.drone_plans.pop(did, None)
                continue
            dist_to_z = distance(dx, dy, zx, zy)
            if tick < int(rz["active_tick"]) and dist_to_z <= sr + 10.0:
                # Wait at nearest hub if close enough, else hover/charge
                here = self._hub_at_drone(d, hubs)
                if here is not None and bat < float(d["max_battery"]) - 1.0 and here.get("power_status") != "OUTAGE":
                    pad_demand[here["id"]] += 1
                    docked_pad_demand[here["id"]] += 1
                    actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": here["id"], "debug_label": "recon_chg"}
                else:
                    actions_by_drone[did] = self._safe_move_action(
                        d, zx, zy, wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                        f"recon_{rz['id']}", allow_storm=True, arrival_radius=sr,
                    )
                continue

            actions_by_drone[did] = self._safe_move_action(
                d, zx, zy, wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                f"recon_{rz['id']}", allow_storm=True, arrival_radius=sr,
            )

        # --------------------------------------------------------------
        # 3. Low-battery empty drones: charge or RTB immediately
        # --------------------------------------------------------------
        free_drones: list[dict[str, Any]] = []
        for d in drones:
            did = d["id"]
            if did in actions_by_drone:
                continue
            bat = float(d["battery"])
            here = self._hub_at_drone(d, hubs)
            reserve = self._safe_reserve(d, tick)
            esc_cost, _ = self._min_escape_cost(d, hubs, storms, active_nfzs, wind_vx, wind_vy)

            # Force return if airborne and battery near escape cost (with hysteresis lock)
            rtb_locked = self.drone_plans.get(did, {}).get("mode") == "rtb_charge"
            if here is None and (rtb_locked or bat < esc_cost + reserve + 4.0):
                ch_hub, _, _ = self._choose_charging_hub(d, hubs, pred_storms, active_nfzs, wind_vx, wind_vy, pad_demand, tick)
                self.drone_plans[did] = {"mode": "rtb_charge", "hub_id": ch_hub["id"], "created_tick": tick}
                pad_demand[ch_hub["id"]] += 1
                actions_by_drone[did] = self._safe_move_action(
                    d, float(ch_hub["x"]), float(ch_hub["y"]),
                    wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                    f"chg_rtb_{ch_hub['id']}", allow_storm=True, arrival_radius=self.hub_dock_radius - 1.0,
                )
                continue

            # If docked and critically low, charge before accepting routes
            if here is not None and bat < max(26.0, float(d["max_battery"]) * 0.28) and here.get("power_status") != "OUTAGE":
                pad_demand[here["id"]] += 1
                docked_pad_demand[here["id"]] += 1
                actions_by_drone[did] = {
                    "type": "CHARGE",
                    "drone_id": did,
                    "hub_id": here["id"],
                    "debug_label": "chg_low",
                }
                continue

            free_drones.append(d)

        # --------------------------------------------------------------
        # 4. Coordinated global route assignment (Phase 2)
        # --------------------------------------------------------------
        available_orders = [
            o for o in orders_list
            if o["status"] == "AVAILABLE" and o["id"] not in claimed_orders
            and int(o["expire_tick"]) > tick + 1
        ]

        # Build candidate routes per free drone
        drone_cands: dict[str, list[tuple[float, str, list[str], float, int]]] = {}
        for d in free_drones:
            drone_cands[d["id"]] = self._best_routes_for_drone(
                d, available_orders, hubs, tick, wind_vx, wind_vy, pred_storms, active_nfzs
            )

        assigned_drones: set[str] = set()
        drone_map = {d["id"]: d for d in free_drones}

        # Iteratively pick globally best (drone, route) pair
        for _ in range(len(free_drones)):
            best_pair: tuple[float, str, str, list[str], float, int] | None = None
            for did, cands in drone_cands.items():
                if did in assigned_drones:
                    continue
                for score, hid, oids, t_bat, t_ticks in cands:
                    if any(oid in claimed_orders for oid in oids):
                        continue
                    key = (score, did, hid, oids, t_bat, t_ticks)
                    if best_pair is None or (
                        score > best_pair[0]
                        or (score == best_pair[0] and (did, tuple(oids)) < (best_pair[1], tuple(best_pair[3])))
                    ):
                        best_pair = key
                    break  # cands are pre-sorted best first
            if best_pair is None:
                break

            _, did, hid, oids, t_bat, _ = best_pair
            assigned_drones.add(did)
            claimed_orders.update(oids)
            d = drone_map[did]
            here = self._hub_at_drone(d, hubs)
            hub = hub_map[hid]
            reserve = self._safe_reserve(d, tick)

            if here is not None and here["id"] == hid:
                # Check if we have enough battery to depart right now
                need_bat = min(float(d["max_battery"]), t_bat + reserve)
                if float(d["battery"]) + 0.5 >= need_bat or here.get("power_status") == "OUTAGE":
                    # Only load perishables when ready to depart (which we are!)
                    self.drone_plans[did] = {"mode": "delivering", "hub_id": hid, "order_ids": oids, "created_tick": tick}
                    actions_by_drone[did] = {
                        "type": "LOAD",
                        "drone_id": did,
                        "hub_id": hid,
                        "order_ids": oids,
                        "debug_label": f"load_{len(oids)}",
                    }
                else:
                    # Keep plan and charge up first
                    self.drone_plans[did] = {"mode": "pickup", "hub_id": hid, "order_ids": oids, "created_tick": tick}
                    pad_demand[hid] += 1
                    docked_pad_demand[hid] += 1
                    actions_by_drone[did] = {
                        "type": "CHARGE",
                        "drone_id": did,
                        "hub_id": hid,
                        "debug_label": f"chg_for_{len(oids)}",
                    }
            else:
                self.drone_plans[did] = {"mode": "pickup", "hub_id": hid, "order_ids": oids, "created_tick": tick}
                actions_by_drone[did] = self._safe_move_action(
                    d, float(hub["x"]), float(hub["y"]),
                    wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                    f"to_{hid}_{len(oids)}", allow_storm=True, arrival_radius=self.hub_dock_radius - 1.0,
                )

        # --------------------------------------------------------------
        # 4b. Proactive hub-and-spoke relay for HEAVY drones on long-range maps
        # --------------------------------------------------------------
        if len(hubs) >= 2:
            for d in free_drones:
                did = d["id"]
                if did in actions_by_drone or d["drone_class"] != "HEAVY":
                    continue
                here = self._hub_at_drone(d, hubs)
                if here is None:
                    continue
                hid = here["id"]
                hx, hy = float(here["x"]), float(here["y"])
                max_pay = float(d["max_payload"])
                bat = float(d["battery"])
                reserve = self._safe_reserve(d, tick)

                # Group unclaimed non-perishable orders at `here` by best closer intermediate hub
                by_mid: dict[str, list[dict[str, Any]]] = {}
                for o in available_orders:
                    if o["id"] in claimed_orders or o["hub_id"] != hid or o.get("perishable", False):
                        continue
                    if int(o["deadline_tick"]) - tick < 22:
                        continue
                    d0 = distance(hx, hy, float(o["x"]), float(o["y"]))
                    if d0 < 340.0:
                        continue
                    best_mid = None
                    best_dm = d0 * 0.65
                    for mh in hubs:
                        if mh["id"] == hid or mh.get("power_status") == "OUTAGE":
                            continue
                        dm = distance(float(mh["x"]), float(mh["y"]), float(o["x"]), float(o["y"]))
                        if dm < best_dm:
                            best_dm = dm
                            best_mid = mh["id"]
                    if best_mid is not None:
                        mh_obj = hub_map[best_mid]
                        has_near_runner = any(
                            dd["id"] != did
                            and dd["drone_class"] in ("SCOUT", "RUNNER")
                            and distance(float(dd["x"]), float(dd["y"]), float(mh_obj["x"]), float(mh_obj["y"])) <= 220.0
                            for dd in drones
                        )
                        if has_near_runner:
                            by_mid.setdefault(best_mid, []).append(o)

                best_relay: tuple[float, str, list[str], float] | None = None
                for mid_hid, r_orders in by_mid.items():
                    if len(r_orders) < 2:
                        continue
                    mh = hub_map[mid_hid]
                    r_sorted = sorted(
                        r_orders,
                        key=lambda o: (-PRIORITY_WEIGHT.get(o["priority"], 1.0) * float(o["base_reward"]), int(o["deadline_tick"]), o["id"]),
                    )
                    batch: list[dict[str, Any]] = []
                    w_sum = 0.0
                    for o in r_sorted:
                        ow = float(o["weight"])
                        if w_sum + ow <= max_pay + EPS and len(batch) < 4:
                            batch.append(o)
                            w_sum += ow
                    if len(batch) < 2:
                        continue
                    leg_t, leg_b, leg_nfz = _estimate_leg(
                        "HEAVY", hx, hy, float(mh["x"]), float(mh["y"]), w_sum,
                        wind_vx, wind_vy, pred_storms, active_nfzs, self.hub_dock_radius - 1.0,
                    )
                    if leg_nfz:
                        leg_b += 4.0
                    if leg_b + reserve > float(d["max_battery"]):
                        continue
                    val = sum(PRIORITY_WEIGHT.get(o["priority"], 1.0) * float(o["base_reward"]) for o in batch) / max(3.0, leg_t + 2.0)
                    if best_relay is None or val > best_relay[0]:
                        best_relay = (val, mid_hid, [o["id"] for o in batch], leg_b)

                if best_relay is not None:
                    _, mid_hid, oids, leg_b = best_relay
                    need_bat = min(float(d["max_battery"]), leg_b + reserve)
                    if bat + 0.5 >= need_bat or here.get("power_status") == "OUTAGE":
                        claimed_orders.update(oids)
                        self.drone_plans[did] = {
                            "mode": "relay",
                            "hub_id": hid,
                            "relay_hub_id": mid_hid,
                            "order_ids": oids,
                            "created_tick": tick,
                        }
                        actions_by_drone[did] = {
                            "type": "LOAD",
                            "drone_id": did,
                            "hub_id": hid,
                            "order_ids": oids,
                            "debug_label": f"rload_{len(oids)}",
                        }

        # --------------------------------------------------------------
        # 5. Remaining free drones: proactively reposition, top up (pad-aware), or park
        # --------------------------------------------------------------
        unclaimed_by_hub: dict[str, int] = {h["id"]: 0 for h in hubs}
        for o in available_orders:
            if o["id"] not in claimed_orders and o["hub_id"] in unclaimed_by_hub:
                unclaimed_by_hub[o["hub_id"]] += 1

        drones_at_hub: dict[str, int] = {h["id"]: 0 for h in hubs}
        for dd in drones:
            hh = self._hub_at_drone(dd, hubs)
            if hh is not None:
                drones_at_hub[hh["id"]] += 1

        for d in free_drones:
            did = d["id"]
            if did in actions_by_drone:
                continue
            here = self._hub_at_drone(d, hubs)
            bat = float(d["battery"])
            max_bat = float(d["max_battery"])
            reserve = self._safe_reserve(d, tick)

            if here is not None:
                # Proactive reposition if another hub has unclaimed orders and we have plenty of battery
                if tick < self.max_ticks - 20 and bat >= max_bat * 0.55 and unclaimed_by_hub.get(here["id"], 0) == 0:
                    best_repost = None
                    best_rscore = 0.0
                    for h in hubs:
                        if h["id"] == here["id"]:
                            continue
                        demand = unclaimed_by_hub.get(h["id"], 0)
                        if demand < 4 and not (demand >= 2 and drones_at_hub.get(h["id"], 0) == 0):
                            continue
                        rt, rb, r_nfz = _estimate_leg(
                            d["drone_class"], float(d["x"]), float(d["y"]),
                            float(h["x"]), float(h["y"]), 0.0,
                            wind_vx, wind_vy, pred_storms, active_nfzs, self.hub_dock_radius - 1.0,
                        )
                        if r_nfz or bat < rb + reserve + 12.0:
                            continue
                        rscore = (demand / max(1, drones_at_hub.get(h["id"], 0) + 1)) / max(4.0, rt)
                        if rscore > best_rscore:
                            best_rscore = rscore
                            best_repost = h
                    if best_repost is not None:
                        drones_at_hub[best_repost["id"]] += 1
                        actions_by_drone[did] = self._safe_move_action(
                            d, float(best_repost["x"]), float(best_repost["y"]),
                            wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                            f"repost_{best_repost['id']}", allow_storm=False, arrival_radius=self.hub_dock_radius - 1.0,
                        )
                        continue

                # Top up only if powered, not full, and pads are not already saturated by docked drones
                pads = max(1, int(here.get("charge_pads", 1)))
                if (
                    here.get("power_status") != "OUTAGE"
                    and bat < max_bat - 0.5
                    and (docked_pad_demand[here["id"]] < pads or bat < max_bat * 0.65)
                ):
                    pad_demand[here["id"]] += 1
                    docked_pad_demand[here["id"]] += 1
                    actions_by_drone[did] = {
                        "type": "CHARGE",
                        "drone_id": did,
                        "hub_id": here["id"],
                        "debug_label": "top_up",
                    }
                else:
                    actions_by_drone[did] = {
                        "type": "IDLE",
                        "drone_id": did,
                        "debug_label": "parked",
                    }
            else:
                ch_hub, _, _ = self._choose_charging_hub(d, hubs, pred_storms, active_nfzs, wind_vx, wind_vy, pad_demand, tick)
                pad_demand[ch_hub["id"]] += 1
                actions_by_drone[did] = self._safe_move_action(
                    d, float(ch_hub["x"]), float(ch_hub["y"]),
                    wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                    f"idle_rtb_{ch_hub['id']}", allow_storm=False, arrival_radius=self.hub_dock_radius - 1.0,
                )

        # --------------------------------------------------------------
        # 6. Final action sanity pass + post-MOVE point-of-no-return guard
        # --------------------------------------------------------------
        out: list[dict[str, Any]] = []
        for d in drones:
            did = d["id"]
            act = actions_by_drone.get(did)
            if act is None:
                out.append({"type": "IDLE", "drone_id": did, "debug_label": "idle"})
                continue
            if act["type"] == "MOVE":
                tx = _clamp_coord(float(act["x"]))
                ty = _clamp_coord(float(act["y"]))
                act["x"] = tx
                act["y"] = ty
                lbl = act.get("debug_label", "")
                is_rtb = (
                    lbl.startswith("rtb_")
                    or lbl.startswith("chg_rtb_")
                    or lbl.startswith("idle_rtb_")
                    or lbl == "nfz_wait"
                    or lbl.startswith("fb_")
                )
                if not is_rtb:
                    spec_d = DRONE_SPECS[d["drone_class"]]
                    nx, ny, step_drain, hit_storm, _ = _simulate_move(
                        float(d["x"]),
                        float(d["y"]),
                        tx,
                        ty,
                        float(spec_d["max_speed"]),
                        float(spec_d["base_drain"]),
                        float(d["payload_weight"]),
                        wind_vx,
                        wind_vy,
                        storms,
                        active_nfzs,
                    )
                    rem_bat = float(d["battery"]) - step_drain
                    reserve = self._safe_reserve(d, tick)
                    # Evaluate return cost from the landing point (nx, ny)
                    next_d = {
                        "drone_class": d["drone_class"],
                        "x": nx,
                        "y": ny,
                        "payload_weight": d["payload_weight"],
                    }
                    # Evaluate worst-case return margin at landing (nx, ny),
                    # but pick escape hub from CURRENT (x, y) if rejecting this step!
                    post_esc = 1e18
                    for h in hubs:
                        _, c_cur, _ = _estimate_leg(
                            d["drone_class"], nx, ny, float(h["x"]), float(h["y"]),
                            float(d["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                            self.hub_dock_radius - 1.0,
                        )
                        _, c_pred, _ = _estimate_leg(
                            d["drone_class"], nx, ny, float(h["x"]), float(h["y"]),
                            float(d["payload_weight"]), wind_vx, wind_vy, pred_storms, active_nfzs,
                            self.hub_dock_radius - 1.0,
                        )
                        wc = max(c_cur, c_pred)
                        if wc < post_esc:
                            post_esc = wc
                    storm_risk = hit_storm or in_storm(nx, ny, pred_storms)
                    margin = max(6.0, reserve * 0.75) if storm_risk else 4.0
                    if rem_bat < post_esc + margin:
                        here = self._hub_at_drone(d, hubs)
                        if here is not None:
                            if here.get("power_status") != "OUTAGE" and float(d["battery"]) < float(d["max_battery"]) - 0.5:
                                act = {
                                    "type": "CHARGE",
                                    "drone_id": did,
                                    "hub_id": here["id"],
                                    "debug_label": "ponr_chg",
                                }
                            else:
                                act = {
                                    "type": "IDLE",
                                    "drone_id": did,
                                    "debug_label": "ponr_hold",
                                }
                        else:
                            _, esc_hub = self._min_escape_cost(d, hubs, storms, active_nfzs, wind_vx, wind_vy, prefer_powered=False)
                            self.drone_plans[did] = {"mode": "rtb_charge", "hub_id": esc_hub["id"], "created_tick": tick}
                            act = self._safe_move_action(
                                d, float(esc_hub["x"]), float(esc_hub["y"]),
                                wind_vx, wind_vy, storms, active_nfzs, warn_nfzs, hubs,
                                f"rtb_{esc_hub['id']}", allow_storm=True, arrival_radius=self.hub_dock_radius - 1.0,
                            )
            out.append(act)
        return out

    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            return self._decide_impl(state)
        except Exception:
            self.fallback_count += 1
            safe: list[dict[str, Any]] = []
            hubs = state.get("hubs", [])
            for d in state.get("drones", []):
                if d.get("crashed"):
                    continue
                did = d["id"]
                if hubs:
                    h = min(hubs, key=lambda hh: distance(d["x"], d["y"], hh["x"], hh["y"]))
                    if distance(d["x"], d["y"], h["x"], h["y"]) <= self.hub_dock_radius:
                        safe.append({"type": "CHARGE", "drone_id": did, "hub_id": h["id"], "debug_label": "fb_chg"})
                    else:
                        safe.append({
                            "type": "MOVE",
                            "drone_id": did,
                            "x": _clamp_coord(float(h["x"])),
                            "y": _clamp_coord(float(h["y"])),
                            "debug_label": "fb_rtb",
                        })
                else:
                    safe.append({"type": "IDLE", "drone_id": did, "debug_label": "fb_idle"})
            return safe
