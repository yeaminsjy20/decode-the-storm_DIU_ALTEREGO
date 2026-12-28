"""AETHER-VI: Exact-Physics, Open-VRP & Deterministic Pad-Auction Controller for Decode the Storm.

Team: DIU ALTEREGO (DD-2026-16F853E8)
Single-file, Python 3.9-compatible, 100% deterministic SkyFleetController.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any, Dict, List, Optional, Set, Tuple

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
DELIVERY_RIM = 19.2
HUB_RIM = 24.2
PRIORITY_WEIGHTS: Dict[str, float] = {
    "STANDARD": 1.0,
    "URGENT": 2.0,
    "CRITICAL": 4.0,
}
EFFICIENCY_HALF_SAT = 32.0


def _clamp(val: float, lo: float = 0.0, hi: float = MAP_SIZE) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _point_to_rim(sx: float, sy: float, cx: float, cy: float, rim: float) -> Tuple[float, float]:
    dx = sx - cx
    dy = sy - cy
    d = math.hypot(dx, dy)
    if d <= rim:
        return sx, sy
    scale = rim / d
    return _clamp(cx + dx * scale), _clamp(cy + dy * scale)


def _point_to_rim_biased(
    sx: float,
    sy: float,
    cx: float,
    cy: float,
    rim: float,
    nx_next: Optional[float] = None,
    ny_next: Optional[float] = None,
) -> Tuple[float, float]:
    """Choose a rim point within `rim` of (cx, cy), biased toward next stop."""
    d_cur = math.hypot(sx - cx, sy - cy)
    if d_cur <= rim:
        return sx, sy
    if nx_next is not None and ny_next is not None:
        ux1 = (sx - cx) / d_cur
        uy1 = (sy - cy) / d_cur
        dn = math.hypot(nx_next - cx, ny_next - cy)
        if dn > 1e-6:
            ux2 = (nx_next - cx) / dn
            uy2 = (ny_next - cy) / dn
            bx = 0.72 * ux1 + 0.28 * ux2
            by = 0.72 * uy1 + 0.28 * uy2
            bl = math.hypot(bx, by)
            if bl > 1e-6:
                return _clamp(cx + rim * bx / bl), _clamp(cy + rim * by / bl)
    return _point_to_rim(sx, sy, cx, cy, rim)


def _freshness_at(order: Dict[str, Any], load_tick: int, deliver_tick: int) -> float:
    if not order.get("perishable", False):
        return 1.0
    decay = float(order.get("decay_rate", 0.0))
    if decay <= 0.0:
        return 1.0
    fl = order.get("first_loaded_tick")
    start_t = int(fl) if fl is not None else int(load_tick)
    transit = max(0, int(deliver_tick) - start_t)
    val = 1.0 - decay * transit
    if val < PERISHABLE_MIN_FRESHNESS:
        return PERISHABLE_MIN_FRESHNESS
    if val > 1.0:
        return 1.0
    return val


def _aim_command_for_vector(
    sx: float, sy: float, vx: float, vy: float, eff_speed: float
) -> Tuple[float, float]:
    """Compute a valid in-bounds MOVE target (tx, ty) that yields thrust vector ~(vx, vy)."""
    vlen = math.hypot(vx, vy)
    if vlen <= 1e-6:
        return _clamp(sx), _clamp(sy)
    step = min(vlen, eff_speed)
    ux = vx / vlen
    uy = vy / vlen
    tx = sx + ux * step
    ty = sy + uy * step
    if 0.0 <= tx <= MAP_SIZE and 0.0 <= ty <= MAP_SIZE:
        return tx, ty
    t_max = step
    if ux > 1e-9:
        t_max = min(t_max, (MAP_SIZE - sx) / ux)
    elif ux < -1e-9:
        t_max = min(t_max, (0.0 - sx) / ux)
    if uy > 1e-9:
        t_max = min(t_max, (MAP_SIZE - sy) / uy)
    elif uy < -1e-9:
        t_max = min(t_max, (0.0 - sy) / uy)
    t_max = max(0.0, t_max)
    return _clamp(sx + ux * t_max), _clamp(sy + uy * t_max)


def _simulate_move_step(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    max_speed: float,
    base_drain: float,
    payload_weight: float,
    wind_vx: float,
    wind_vy: float,
    storms: List[Dict[str, Any]],
    active_nfzs: List[Dict[str, Any]],
) -> Tuple[float, float, float, bool, bool]:
    """Exact digital twin of engine.py MOVE step.

    Returns (nx, ny, drain, storm_hit, nfz_hit).
    """
    storm_start = in_storm(sx, sy, storms)
    nfz_start = in_nfz(sx, sy, active_nfzs)
    eff_speed = (
        max_speed
        * (STORM_SPEED_MULT if storm_start else 1.0)
        * (NFZ_SPEED_MULT if nfz_start else 1.0)
    )
    dx = tx - sx
    dy = ty - sy
    d = math.hypot(dx, dy)
    if d > 1e-6:
        step_len = min(d, eff_speed)
        move_dx = (dx / d) * step_len + WIND_DRIFT_FACTOR * wind_vx
        move_dy = (dy / d) * step_len + WIND_DRIFT_FACTOR * wind_vy
    else:
        move_dx = WIND_DRIFT_FACTOR * wind_vx
        move_dy = WIND_DRIFT_FACTOR * wind_vy

    nx = _clamp(sx + move_dx)
    ny = _clamp(sy + move_dy)
    actual_dist = math.hypot(nx - sx, ny - sy)

    storm_hit = intersects_storm(sx, sy, nx, ny, storms)
    nfz_hit = False
    for z in active_nfzs:
        if segment_intersects_circle(sx, sy, nx, ny, z["x"], z["y"], z["radius"]):
            nfz_hit = True
            break

    mult = STORM_BATTERY_MULT if storm_hit else 1.0
    drain = (
        base_drain
        + DIST_DRAIN_COEFF * actual_dist
        + WEIGHT_DRAIN_COEFF * payload_weight
    ) * mult
    if nfz_hit:
        drain += NFZ_EXTRA_DRAIN
    return nx, ny, drain, storm_hit, nfz_hit


def _wind_compensated_target(
    sx: float,
    sy: float,
    gx: float,
    gy: float,
    max_speed: float,
    wind_vx: float,
    wind_vy: float,
    storms: List[Dict[str, Any]],
    active_nfzs: List[Dict[str, Any]],
) -> Tuple[float, float]:
    """Compute exact 1-tick MOVE target (tx, ty) to approach/reach (gx, gy) under wind."""
    storm_start = in_storm(sx, sy, storms)
    nfz_start = in_nfz(sx, sy, active_nfzs)
    eff_speed = (
        max_speed
        * (STORM_SPEED_MULT if storm_start else 1.0)
        * (NFZ_SPEED_MULT if nfz_start else 1.0)
    )
    req_dx = gx - sx - WIND_DRIFT_FACTOR * wind_vx
    req_dy = gy - sy - WIND_DRIFT_FACTOR * wind_vy
    return _aim_command_for_vector(sx, sy, req_dx, req_dy, eff_speed)


class SkyFleetController:
    """AETHER-V Controller: Exact-Physics, Regret-Aware Dispatch, Gantt Charging & Relays."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.map_size = float(config.get("map_size", MAP_SIZE))
        self.max_ticks = int(config.get("max_ticks", 240))
        self.hubs: Dict[str, Dict[str, Any]] = {h["id"]: dict(h) for h in config["hubs"]}
        self.hub_ids: List[str] = sorted(self.hubs.keys())
        self.initial_recon_zones: Dict[str, Dict[str, Any]] = {
            rz["id"]: dict(rz) for rz in config.get("initial_recon_zones", [])
        }
        self.scanned_recon_ids: Set[str] = set()
        self.recon_assignments: Dict[str, str] = {}

        # Persistent per-drone plan state
        self.plans: Dict[str, Dict[str, Any]] = {}

        # Storm surge warning tracker: storm_id -> first_warn_tick
        self.storm_warn_tick: Dict[str, int] = {}

        # Per-tick memoized environment timeline cache
        self._tl_tick: int = -1
        self._wind_tl: List[Tuple[float, float]] = []
        self._storms_tl: List[List[Dict[str, Any]]] = []
        self._cur_pad_calendar: Optional[Dict[str, List[int]]] = None
        self._class_opp_scale: Dict[str, float] = {}

        # Live score & efficiency telemetry
        self.seen_order_ids: Set[str] = set()
        self.seen_order_value_sum: float = 0.0
        self.delivered_ids: Set[str] = set()
        self.est_useful_work: float = 0.0
        self.est_battery_used: float = 0.0
        self.prev_drone_bat: Dict[str, float] = {}
        self.prev_drone_cargo: Dict[str, List[str]] = {}
        self.order_cache: Dict[str, Dict[str, Any]] = {}

    def select_fleet(self, config: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        """Adaptive parametric fleet synthesizer.

        Drafts HEAVY -> RUNNER -> SCOUT order for same-tick UNLOAD->LOAD relays.
        """
        budget = int(config["fleet_budget"])
        max_size = int(config["max_fleet_size"])
        hubs = list(config["hubs"])
        if not hubs or budget < 80 or max_size <= 0:
            return None

        total_pads = sum(int(h["charge_pads"]) for h in hubs)
        n_recon = len(config.get("initial_recon_zones", []))
        biome = None  # Pure geometry & physics drafting — zero hardcoded biome names
        storms = config.get("initial_storms", [])
        wind_fc = config.get("initial_wind_forecast", [])
        avg_wind = 0.0
        if wind_fc:
            avg_wind = sum(math.hypot(float(w["vx"]), float(w["vy"])) for w in wind_fc) / len(wind_fc)

        hub_spread = 450.0
        if len(hubs) >= 2:
            dists = [
                distance(hubs[i]["x"], hubs[i]["y"], hubs[j]["x"], hubs[j]["y"])
                for i in range(len(hubs))
                for j in range(i + 1, len(hubs))
            ]
            hub_spread = sum(dists) / len(dists)

        c_s = int(DRONE_SPECS["SCOUT"]["cost"])    # 80
        c_r = int(DRONE_SPECS["RUNNER"]["cost"])   # 110
        c_h = int(DRONE_SPECS["HEAVY"]["cost"])    # 150

        best_tuple: Optional[Tuple[int, int, int]] = None
        best_score: Any = None

        # Balanced high-speed fleet mix: adaptive 1-3 HEAVY, strong RUNNER backbone, SCOUT for recon/speed
        min_h = 1 if (budget >= c_h + c_s) else 0
        max_h = min(2 if budget < 1100 else 3, max_size, budget // c_h)

        corners = ((0.0, 0.0), (0.0, MAP_SIZE), (MAP_SIZE, 0.0), (MAP_SIZE, MAP_SIZE))
        corner_reach = max(min(distance(cx_k, cy_k, h["x"], h["y"]) for h in hubs) for cx_k, cy_k in corners)
        long_range_factor = 1.0 if (hub_spread > 520.0 or corner_reach > 650.0) else 0.0
        pad_drought_factor = 1.0 if total_pads <= 5 else 0.0
        wind_storm_factor = 1.0 if (avg_wind >= 14.0 or len(storms) >= 2) else 0.0
        recon_bonus = min(2.0, float(n_recon))

        for n_h in range(min_h, max_h + 1):
            rem_after_h = budget - n_h * c_h
            max_r = min(max_size - n_h, rem_after_h // c_r)
            for n_r in range(0, max_r + 1):
                rem_after_r = rem_after_h - n_r * c_r
                n_s = min(max_size - n_h - n_r, rem_after_r // c_s)
                total_n = n_h + n_r + n_s
                if total_n == 0:
                    continue
                if n_recon > 0 and n_s == 0 and budget >= c_h + c_s:
                    continue
                if budget >= 900 and n_s < 2:
                    continue
                spent = n_h * c_h + n_r * c_r + n_s * c_s
                leftover = budget - spent

                pad_ratio = total_n / max(1.0, float(total_pads))
                congestion_pen = max(0.0, pad_ratio - 2.2) * 12.0 * (1.0 + pad_drought_factor)

                heavy_val = (
                    48.0 * min(n_h, 1)
                    + 40.0 * max(0, min(n_h - 1, 1))
                    + 18.0 * max(0, n_h - 2)
                )
                runner_val = (
                    (37.5 + 5.0 * long_range_factor + 3.5 * wind_storm_factor) * min(n_r, 4)
                    + (31.0 + 4.5 * long_range_factor + 2.0 * wind_storm_factor) * max(0, min(n_r - 4, 2))
                    + 16.0 * max(0, n_r - 6)
                )
                scout_val = (
                    (27.5 + 3.5 * recon_bonus + 2.0 * pad_drought_factor) * min(n_s, 3)
                    + (19.0 + 1.5 * recon_bonus) * max(0, min(n_s - 3, 2))
                    + 10.0 * max(0, n_s - 5)
                )
                budget_eff = -0.20 * leftover

                score = heavy_val + runner_val + scout_val - congestion_pen + budget_eff
                cand_key = (round(score, 4), total_n, n_r, n_h)
                if best_tuple is None or cand_key > best_score:
                    best_score = cand_key
                    best_tuple = (n_h, n_r, n_s)

        if best_tuple is None:
            return None

        n_h, n_r, n_s = best_tuple

        cx = sum(h["x"] for h in hubs) / len(hubs)
        cy = sum(h["y"] for h in hubs) / len(hubs)
        hub_order = sorted(
            hubs,
            key=lambda h: (
                -(int(h["charge_pads"]) * 120.0 - distance(h["x"], h["y"], cx, cy) * 0.35),
                h["id"],
            ),
        )
        hub_ids_ranked = [h["id"] for h in hub_order]

        hub_cycle: List[str] = []
        max_p = max(int(h["charge_pads"]) for h in hub_order)
        for level in range(max_p):
            for h in hub_order:
                if int(h["charge_pads"]) > level:
                    hub_cycle.append(h["id"])
        if not hub_cycle:
            hub_cycle = hub_ids_ranked

        draft: List[Dict[str, str]] = []
        idx = 0
        for _ in range(n_h):
            draft.append({"drone_class": "HEAVY", "home_hub": hub_cycle[idx % len(hub_cycle)]})
            idx += 1
        for _ in range(n_r):
            draft.append({"drone_class": "RUNNER", "home_hub": hub_cycle[idx % len(hub_cycle)]})
            idx += 1
        for _ in range(n_s):
            draft.append({"drone_class": "SCOUT", "home_hub": hub_cycle[idx % len(hub_cycle)]})
            idx += 1
        return draft

    # ------------------------------------------------------------------
    # Exact Digital-Twin Physics & Return Rollout
    # ------------------------------------------------------------------

    def _build_tick_cache(self, state: Dict[str, Any], horizon: int = 58) -> None:
        """Precompute memoized wind and wind-coupled storm snapshots for offsets 0..horizon."""
        tick = int(state["tick"])
        self._tl_tick = tick
        # Wind timeline
        wx_cur = float(state["wind"]["vx"])
        wy_cur = float(state["wind"]["vy"])
        fc = state.get("wind_forecast", [])
        fc_idx = 0
        fc_len = len(fc)
        wind_tl: List[Tuple[float, float]] = []
        for off in range(horizon + 1):
            ft = tick + off
            while fc_idx < fc_len and int(fc[fc_idx]["tick"]) <= ft:
                wx_cur = float(fc[fc_idx]["vx"])
                wy_cur = float(fc[fc_idx]["vy"])
                fc_idx += 1
            wind_tl.append((wx_cur, wy_cur))
        self._wind_tl = wind_tl

        # Update surge warning tracker before building storm timeline
        storms_raw = state.get("storms", [])
        for s in storms_raw:
            sid = s["id"]
            st_status = s.get("surge_status", "CALM")
            if st_status == "WARNING":
                if sid not in self.storm_warn_tick:
                    self.storm_warn_tick[sid] = tick
            elif st_status == "CALM":
                self.storm_warn_tick.pop(sid, None)

        # Storm timeline with exact wall reflection and 5-tick surge ramp
        cur_storms: List[Dict[str, Any]] = [
            {
                "id": s["id"],
                "x": float(s["x"]),
                "y": float(s["y"]),
                "vx": float(s["vx"]),
                "vy": float(s["vy"]),
                "radius": float(s["radius"]),
                "base_radius": float(s.get("base_radius", s["radius"])),
                "surge_status": s.get("surge_status", "CALM"),
                "target_radius": float(s.get("target_radius", s["radius"])),
            }
            for s in storms_raw
        ]
        storms_tl: List[List[Dict[str, Any]]] = [cur_storms]
        for off in range(1, horizon + 1):
            wx_p, wy_p = wind_tl[off - 1]
            cur_storms = self._advance_storms_one_tick(cur_storms, wx_p, wy_p, future_tick=tick + off)
            storms_tl.append(cur_storms)
        self._storms_tl = storms_tl

    def _predict_wind(self, state: Dict[str, Any], future_tick: int) -> Tuple[float, float]:
        if self._tl_tick == int(state["tick"]) and self._wind_tl:
            off = future_tick - self._tl_tick
            if 0 <= off < len(self._wind_tl):
                return self._wind_tl[off]
            if off >= len(self._wind_tl):
                return self._wind_tl[-1]
        wx = float(state["wind"]["vx"])
        wy = float(state["wind"]["vy"])
        for entry in state.get("wind_forecast", []):
            if int(entry["tick"]) <= future_tick:
                wx = float(entry["vx"])
                wy = float(entry["vy"])
            else:
                break
        return wx, wy

    def _advance_storms_one_tick(
        self,
        storms: List[Dict[str, Any]],
        wx: float,
        wy: float,
        future_tick: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in storms:
            vx = float(s["vx"])
            vy = float(s["vy"])
            nx = float(s["x"]) + vx + STORM_WIND_COUPLING * wx
            ny = float(s["y"]) + vy + STORM_WIND_COUPLING * wy
            if nx < 0.0:
                nx = -nx
                if vx < 0.0:
                    vx = -vx
            elif nx > MAP_SIZE:
                nx = 2.0 * MAP_SIZE - nx
                if vx > 0.0:
                    vx = -vx
            if ny < 0.0:
                ny = -ny
                if vy < 0.0:
                    vy = -vy
            elif ny > MAP_SIZE:
                ny = 2.0 * MAP_SIZE - ny
                if vy > 0.0:
                    vy = -vy
            # Conservative radius for surging/warning storms in safety rollouts (prevents surge underestimation crashes)
            cur_r = float(s["radius"])
            base_r = float(s.get("base_radius", cur_r))
            target_r = float(s.get("target_radius", cur_r))
            st_status = s.get("surge_status", "CALM")
            rad = max(cur_r, target_r) if st_status in ("SURGE", "WARNING") else cur_r
            out.append({
                "id": s["id"],
                "x": _clamp(nx),
                "y": _clamp(ny),
                "vx": vx,
                "vy": vy,
                "radius": rad,
                "base_radius": base_r,
                "surge_status": st_status,
                "target_radius": target_r,
            })
        return out

    def _safe_hub_point(
        self,
        sx: float,
        sy: float,
        hub: Dict[str, Any],
        nfzs: List[Dict[str, Any]],
    ) -> Optional[Tuple[float, float]]:
        """Return a safe dock point within HUB_RIM of hub outside all nfzs, or None if fully blocked."""
        hx, hy = float(hub["x"]), float(hub["y"])
        cand = _point_to_rim(sx, sy, hx, hy, HUB_RIM)
        if not nfzs or not in_nfz(cand[0], cand[1], nfzs):
            return cand

        best_pt: Optional[Tuple[float, float]] = None
        best_d = 1e18
        # Check center + 16 rim points
        pts = [(hx, hy)] + [
            (_clamp(hx + HUB_RIM * math.cos(2.0 * math.pi * i / 16.0)),
             _clamp(hy + HUB_RIM * math.sin(2.0 * math.pi * i / 16.0)))
            for i in range(16)
        ]
        for px, py in pts:
            if distance(px, py, hx, hy) <= HUB_RIM + 1e-6:
                safe = True
                for z in nfzs:
                    if distance(px, py, z["x"], z["y"]) <= float(z["radius"]) + 1.5:
                        safe = False
                        break
                if safe:
                    d = distance(sx, sy, px, py)
                    if d < best_d:
                        best_d = d
                        best_pt = (px, py)
        return best_pt

    def _exact_return_rollout(
        self,
        d_class: str,
        sx: float,
        sy: float,
        payload_weight: float,
        hub: Dict[str, Any],
        start_tick: int,
        state: Dict[str, Any],
        storms_init: List[Dict[str, Any]],
        avoid_nfzs: List[Dict[str, Any]],
    ) -> Tuple[int, float]:
        """Exact tick-by-tick digital-twin rollout from (sx, sy) to hub dock rim."""
        hx, hy = float(hub["x"]), float(hub["y"])
        if distance(sx, sy, hx, hy) <= HUB_DOCK_RADIUS - 0.5:
            return 0, 0.0

        # If the hub is completely covered by active/imminent NFZs that won't expire soon, mark unreachable
        if avoid_nfzs and self._safe_hub_point(sx, sy, hub, avoid_nfzs) is None:
            return 999, 1e9

        spec = DRONE_SPECS[d_class]
        max_spd = float(spec["max_speed"])
        base_dr = float(spec["base_drain"])

        cx, cy = sx, sy
        cur_storms = storms_init
        total_drain = 0.0
        use_cache = (self._tl_tick == int(state["tick"]) and bool(self._wind_tl) and bool(self._storms_tl))
        base_off = start_tick - self._tl_tick if use_cache else 0
        wx0, wy0 = self._predict_wind(state, start_tick)
        max_steps = 56 if math.hypot(wx0, wy0) >= 26.0 else 40
        for step in range(1, max_steps):
            t_k = start_tick + step - 1
            if use_cache:
                idx_k = base_off + step - 1
                if 0 <= idx_k < len(self._wind_tl):
                    wx, wy = self._wind_tl[idx_k]
                else:
                    wx, wy = self._wind_tl[-1]
                if step > 1 and 0 <= idx_k < len(self._storms_tl):
                    cur_storms = self._storms_tl[idx_k]
            else:
                wx, wy = self._predict_wind(state, t_k)
            step_nfzs = [z for z in avoid_nfzs if int(z.get("end_tick", 9999)) >= t_k] if avoid_nfzs else []
            safe_hpt = self._safe_hub_point(cx, cy, hub, step_nfzs) if step_nfzs else None
            if safe_hpt is not None:
                gx, gy = safe_hpt
            else:
                gx, gy = _point_to_rim(cx, cy, hx, hy, HUB_RIM)
            if step_nfzs and step == 1:
                vwp = self._nfz_visibility_waypoint(cx, cy, gx, gy, step_nfzs)
                if vwp is not None:
                    gx, gy = vwp
            tx, ty = _wind_compensated_target(cx, cy, gx, gy, max_spd, wx, wy, cur_storms, step_nfzs)
            nx, ny, dr, st_hit, nfz_hit = _simulate_move_step(
                cx, cy, tx, ty, max_spd, base_dr, payload_weight, wx, wy, cur_storms, step_nfzs
            )
            # If hitting NFZ or storm, try tangent deflection
            if nfz_hit or st_hit:
                ang = math.atan2(gy - cy, gx - cx)
                best_step = (nx, ny, dr, st_hit, nfz_hit)
                best_c = distance(nx, ny, gx, gy) + dr * 3.5 + (5000.0 if nfz_hit else 0.0)
                for deg in (-70, -35, 35, 70):
                    a = ang + math.radians(deg)
                    wpx = _clamp(cx + max_spd * 1.3 * math.cos(a))
                    wpy = _clamp(cy + max_spd * 1.3 * math.sin(a))
                    tx2, ty2 = _wind_compensated_target(cx, cy, wpx, wpy, max_spd, wx, wy, cur_storms, step_nfzs)
                    nx2, ny2, dr2, st2, nfz2 = _simulate_move_step(
                        cx, cy, tx2, ty2, max_spd, base_dr, payload_weight, wx, wy, cur_storms, step_nfzs
                    )
                    c2 = distance(nx2, ny2, gx, gy) + dr2 * 3.5 + (5000.0 if nfz2 else 0.0)
                    if c2 < best_c:
                        best_c = c2
                        best_step = (nx2, ny2, dr2, st2, nfz2)
                nx, ny, dr, st_hit, _ = best_step

            total_drain += dr + (0.34 if st_hit else 0.08)  # rounding + storm safety
            cx, cy = nx, ny
            if distance(cx, cy, hx, hy) <= HUB_DOCK_RADIUS - 0.3:
                return step, total_drain
            if not use_cache and cur_storms:
                cur_storms = self._advance_storms_one_tick(cur_storms, wx, wy, future_tick=t_k + 1)

        # Fallback if unreachable in max_steps ticks (e.g. upwind storm trap)
        return max_steps, total_drain + 180.0

    def _return_safety_margin(
        self,
        d_class: str,
        state: Dict[str, Any],
        storms: List[Dict[str, Any]],
    ) -> float:
        """Dynamic wind-forecast and storm-surge-aware return safety margin."""
        wx = float(state["wind"]["vx"])
        wy = float(state["wind"]["vy"])
        max_w = math.hypot(wx, wy)
        tick = int(state["tick"])
        for entry in state.get("wind_forecast", []):
            if int(entry["tick"]) <= tick + 20:
                wm = math.hypot(float(entry["vx"]), float(entry["vy"]))
                if wm > max_w:
                    max_w = wm
        base = 5.0 if d_class == "SCOUT" else (7.4 if d_class == "RUNNER" else 10.8)
        gale_scale = 0.48 if d_class == "SCOUT" else (0.65 if d_class == "RUNNER" else 0.80)
        gale_extra = max(0.0, (max_w - 24.0) * gale_scale)
        # Extra buffer if extreme hurricane wind (>= 35) + surging/large storms threaten upwind return
        surge_extra = 0.0
        if max_w >= 35.0 and storms:
            for s in storms:
                r_eff = max(float(s["radius"]), float(s.get("target_radius", s["radius"])))
                if r_eff >= 140.0 or s.get("surge_status") in ("WARNING", "SURGE"):
                    surge_extra = max(surge_extra, 10.0 if d_class == "SCOUT" else (15.0 if d_class == "RUNNER" else 24.0))
        if max_w >= 38.0 and storms:
            surge_extra += 14.0 if d_class == "SCOUT" else (24.0 if d_class == "RUNNER" else 28.0)
        return base + gale_extra + surge_extra

    def _min_exact_return(
        self,
        d_class: str,
        sx: float,
        sy: float,
        payload_weight: float,
        hubs_by_id: Dict[str, Dict[str, Any]],
        start_tick: int,
        state: Dict[str, Any],
        storms_init: List[Dict[str, Any]],
        avoid_nfzs: List[Dict[str, Any]],
    ) -> Tuple[str, int, float]:
        """Find the hub with minimum exact rollout battery drain from (sx, sy) across all hubs."""
        ordered = sorted(hubs_by_id.values(), key=lambda h: (distance(sx, sy, h["x"], h["y"]), h["id"]))
        best_hid = ordered[0]["id"]
        best_t = 999
        best_b = 1e18
        for h in ordered:
            t, b = self._exact_return_rollout(
                d_class, sx, sy, payload_weight, h, start_tick, state, storms_init, avoid_nfzs
            )
            if b < best_b or (abs(b - best_b) < 1e-6 and h["id"] < best_hid):
                best_hid = h["id"]
                best_t = t
                best_b = b
        return best_hid, best_t, best_b

    def _effective_nfzs_for_speed(self, state: Dict[str, Any], max_speed: float) -> List[Dict[str, Any]]:
        """Return ACTIVE NFZs plus WARNING NFZs activating within evacuation lead time."""
        tick = int(state["tick"])
        out: List[Dict[str, Any]] = []
        for z in state.get("no_fly_zones", []):
            if z.get("status") == "ACTIVE":
                out.append(z)
            elif z.get("status") == "WARNING":
                lead = max(4, math.ceil((float(z["radius"]) + 30.0) / max(15.0, max_speed)) + 2)
                if int(z.get("start_tick", 999)) <= tick + lead:
                    z_copy = dict(z)
                    z_copy["status"] = "ACTIVE"
                    out.append(z_copy)
        return out

    def _active_nfzs_only(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [z for z in state.get("no_fly_zones", []) if z.get("status") == "ACTIVE"]

    def _safe_delivery_point(
        self,
        sx: float,
        sy: float,
        ox: float,
        oy: float,
        nfzs: List[Dict[str, Any]],
        nx_next: Optional[float] = None,
        ny_next: Optional[float] = None,
        hubs_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
        max_speed: Optional[float] = None,
        storms: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Tuple[float, float]]:
        # 1. Hub-overlap 0.0-drain delivery check: snap inside both DELIVERY_RIM and HUB_DOCK_RADIUS
        if hubs_by_id:
            for h in hubs_by_id.values():
                hx, hy = float(h["x"]), float(h["y"])
                dh_o = distance(ox, oy, hx, hy)
                if dh_o <= HUB_DOCK_RADIUS + DELIVERY_RIM - 1.2:
                    if dh_o < 1e-6:
                        cand_ov = (_clamp(ox), _clamp(oy))
                    else:
                        step_ov = min(DELIVERY_RIM - 0.4, dh_o * 0.5)
                        ux_h = (hx - ox) / dh_o
                        uy_h = (hy - oy) / dh_o
                        cand_ov = (_clamp(ox + ux_h * step_ov), _clamp(oy + uy_h * step_ov))
                    if (
                        distance(cand_ov[0], cand_ov[1], ox, oy) <= DELIVERY_RIM + 1e-6
                        and distance(cand_ov[0], cand_ov[1], hx, hy) <= HUB_DOCK_RADIUS - 0.5
                        and not in_nfz(cand_ov[0], cand_ov[1], nfzs)
                    ):
                        return cand_ov

        # 2. Exact wind-verified exit-rim overshoot on arrival tick when next stop is known
        d_cur = distance(sx, sy, ox, oy)
        if (
            nx_next is not None
            and ny_next is not None
            and max_speed is not None
            and self._wind_tl
            and d_cur <= max_speed + DELIVERY_RIM - 1.5
        ):
            dn = distance(ox, oy, nx_next, ny_next)
            if dn > 1e-6:
                wx0, wy0 = self._wind_tl[0]
                ux_n = (nx_next - ox) / dn
                uy_n = (ny_next - oy) / dn
                exit_pt = (_clamp(ox + (DELIVERY_RIM - 0.6) * ux_n), _clamp(oy + (DELIVERY_RIM - 0.6) * uy_n))
                if (
                    distance(exit_pt[0], exit_pt[1], ox, oy) <= DELIVERY_RIM
                    and not in_nfz(exit_pt[0], exit_pt[1], nfzs)
                    and (not storms or not in_storm(exit_pt[0], exit_pt[1], storms))
                ):
                    tx_e, ty_e = _wind_compensated_target(sx, sy, exit_pt[0], exit_pt[1], max_speed, wx0, wy0, storms or [], nfzs)
                    nx_e, ny_e, _, st_e, nfz_e = _simulate_move_step(
                        sx, sy, tx_e, ty_e, max_speed, 1.0, 0.0, wx0, wy0, storms or [], nfzs
                    )
                    if (
                        not st_e
                        and not nfz_e
                        and distance(nx_e, ny_e, ox, oy) <= DELIVERY_RADIUS - 0.7
                        and distance(nx_e, ny_e, nx_next, ny_next) + 1.5 < distance(sx, sy, nx_next, ny_next)
                    ):
                        # Also ensure we strictly beat standard rim point toward next stop
                        std_pt = _point_to_rim_biased(sx, sy, ox, oy, DELIVERY_RIM, nx_next, ny_next)
                        if distance(exit_pt[0], exit_pt[1], nx_next, ny_next) < distance(std_pt[0], std_pt[1], nx_next, ny_next) - 3.0:
                            return exit_pt

        cand = _point_to_rim_biased(sx, sy, ox, oy, DELIVERY_RIM, nx_next, ny_next)
        if not in_nfz(cand[0], cand[1], nfzs):
            return cand

        best_pt: Optional[Tuple[float, float]] = None
        best_d = 1e18
        for i in range(16):
            ang = (2.0 * math.pi * i) / 16.0
            px = _clamp(ox + DELIVERY_RIM * math.cos(ang))
            py = _clamp(oy + DELIVERY_RIM * math.sin(ang))
            if distance(px, py, ox, oy) <= DELIVERY_RIM + 1e-6:
                safe = True
                for z in nfzs:
                    if distance(px, py, z["x"], z["y"]) <= z["radius"] + 2.0:
                        safe = False
                        break
                if safe:
                    d = distance(sx, sy, px, py)
                    if d < best_d:
                        best_d = d
                        best_pt = (px, py)
        return best_pt

    def _estimate_leg(
        self,
        d_class: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        payload_weight: float,
        wind_vx: float,
        wind_vy: float,
        storms: List[Dict[str, Any]],
        nfzs: List[Dict[str, Any]],
        stop_rim: float = 0.0,
        conservative: bool = False,
    ) -> Tuple[int, float]:
        """Fast accurate estimate of (ticks, battery_drain) for planning."""
        raw_d = distance(x1, y1, x2, y2)
        d = max(0.0, raw_d - stop_rim)
        if d <= 1e-3:
            return 0, 0.0

        spec = DRONE_SPECS[d_class]
        max_spd = float(spec["max_speed"])
        base_dr = float(spec["base_drain"])

        ux = (x2 - x1) / raw_d
        uy = (y2 - y1) / raw_d
        wind_along = WIND_DRIFT_FACTOR * (wind_vx * ux + wind_vy * uy)
        wind_cross = WIND_DRIFT_FACTOR * abs(wind_vx * (-uy) + wind_vy * ux)
        eff_fwd_cap = math.sqrt(max(9.0, max_spd * max_spd - min(wind_cross * wind_cross, 0.85 * max_spd * max_spd)))
        eff_spd = max(2.5, eff_fwd_cap + wind_along)

        detour_mult = 1.0
        if nfzs:
            for z in nfzs:
                if segment_intersects_circle(x1, y1, x2, y2, z["x"], z["y"], z["radius"] + 4.0):
                    detour_mult = max(detour_mult, 1.28 if conservative else 1.22)
                    break

        storm_pen = 1.0
        if storms:
            pad = 14.0 if conservative else 4.0
            hit_st = False
            for s in storms:
                r_eff = max(float(s["radius"]), float(s.get("target_radius", s["radius"]))) + pad
                if segment_intersects_circle(x1, y1, x2, y2, s["x"], s["y"], r_eff):
                    hit_st = True
                    break
            if hit_st:
                detour_mult = max(detour_mult, 1.22 if conservative else 1.15)
                storm_pen = 1.32 if conservative else 1.18

        eff_d = d * detour_mult
        ticks = max(1, math.ceil(eff_d / eff_spd))
        step_d = eff_d / ticks
        per_tick = (base_dr + DIST_DRAIN_COEFF * step_d + WEIGHT_DRAIN_COEFF * payload_weight) * storm_pen
        extra = (0.25 if conservative else 0.14) * ticks
        return ticks, ticks * per_tick + extra

    def _nearest_hub_cost(
        self,
        d_class: str,
        x: float,
        y: float,
        payload_weight: float,
        hubs_by_id: Dict[str, Dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: List[Dict[str, Any]],
        nfzs: List[Dict[str, Any]],
        require_power: bool = False,
        arrival_tick: int = 0,
        conservative: bool = False,
    ) -> Tuple[Optional[str], int, float]:
        best_hid: Optional[str] = None
        best_ticks = 9999
        best_bat = 1e18
        for hid, h in hubs_by_id.items():
            if require_power:
                if h.get("power_status") == "OUTAGE":
                    be = h.get("blackout_end")
                    if be is None or arrival_tick < int(be):
                        continue
            t, b = self._estimate_leg(
                d_class, x, y, h["x"], h["y"], payload_weight,
                wind_vx, wind_vy, storms, nfzs, stop_rim=HUB_RIM, conservative=conservative,
            )
            if b < best_bat or (abs(b - best_bat) < 1e-6 and (best_hid is None or hid < best_hid)):
                best_hid = hid
                best_ticks = t
                best_bat = b
        return best_hid, best_ticks, best_bat

    def _visibility_waypoint(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        avoid_nfzs: List[Dict[str, Any]],
        storms: Optional[List[Dict[str, Any]]] = None,
        max_speed: float = 32.0,
        allow_storm: bool = True,
    ) -> Optional[Tuple[float, float]]:
        """Joint NFZ (hard exclusion) + Storm (weighted penalty) visibility-graph Dijkstra."""
        pred_storms: List[Dict[str, Any]] = []
        if storms:
            d_sg = distance(sx, sy, gx, gy)
            mid_off = min(max(0, int(0.5 * d_sg / max(12.0, max_speed))), max(0, len(self._storms_tl) - 1)) if self._storms_tl else 0
            pred_storms = self._storms_tl[mid_off] if self._storms_tl else storms

        nfz_blocking = [
            z for z in avoid_nfzs
            if segment_intersects_circle(sx, sy, gx, gy, z["x"], z["y"], float(z["radius"]) + 6.0)
        ] if avoid_nfzs else []
        storm_blocking = [
            s for s in pred_storms
            if segment_intersects_circle(sx, sy, gx, gy, s["x"], s["y"], float(s["radius"]) + 4.0)
        ] if pred_storms else []

        if not nfz_blocking and not storm_blocking:
            return None

        # Node budget capped at <= 48: start (0), goal (1), 8 ring pts per NFZ, 8 per blocking storm
        nodes: List[Tuple[float, float]] = [(sx, sy), (gx, gy)]
        for z in avoid_nfzs:
            if len(nodes) >= 40:
                break
            zx, zy = float(z["x"]), float(z["y"])
            rad = float(z["radius"]) + 16.0
            for i in range(8):
                ang = (2.0 * math.pi * i) / 8.0
                px = _clamp(zx + rad * math.cos(ang), 4.0, MAP_SIZE - 4.0)
                py = _clamp(zy + rad * math.sin(ang), 4.0, MAP_SIZE - 4.0)
                if not any(distance(px, py, z2["x"], z2["y"]) <= float(z2["radius"]) + 5.0 for z2 in avoid_nfzs):
                    nodes.append((px, py))

        for s in storm_blocking:
            if len(nodes) >= 48:
                break
            scx, scy = float(s["x"]), float(s["y"])
            rad = float(s["radius"]) + 12.0
            for i in range(8):
                if len(nodes) >= 48:
                    break
                ang = (2.0 * math.pi * i) / 8.0
                px = _clamp(scx + rad * math.cos(ang), 4.0, MAP_SIZE - 4.0)
                py = _clamp(scy + rad * math.sin(ang), 4.0, MAP_SIZE - 4.0)
                if not any(distance(px, py, z2["x"], z2["y"]) <= float(z2["radius"]) + 5.0 for z2 in avoid_nfzs):
                    nodes.append((px, py))

        n = len(nodes)
        if n <= 2:
            return None

        storm_edge_mult = 1.65 if allow_storm else 3.2

        def seg_cost(ax: float, ay: float, bx: float, by: float) -> float:
            for z in avoid_nfzs:
                if segment_intersects_circle(ax, ay, bx, by, z["x"], z["y"], float(z["radius"]) + 4.0):
                    return 1e18
            w = distance(ax, ay, bx, by)
            if pred_storms:
                for s in pred_storms:
                    if segment_intersects_circle(ax, ay, bx, by, s["x"], s["y"], float(s["radius"]) + 1.5):
                        return w * storm_edge_mult
            return w

        dist_arr = [1e18] * n
        parent = [-1] * n
        dist_arr[0] = 0.0
        pq: List[Tuple[float, int]] = [(0.0, 0)]

        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist_arr[u] + 1e-6:
                continue
            if u == 1:
                break
            ux, uy = nodes[u]
            for v in range(1, n):
                if v == u:
                    continue
                vx, vy = nodes[v]
                raw_w = distance(ux, uy, vx, vy)
                if d_u + raw_w >= dist_arr[v]:
                    continue
                ec = seg_cost(ux, uy, vx, vy)
                if d_u + ec < dist_arr[v]:
                    dist_arr[v] = d_u + ec
                    parent[v] = u
                    heapq.heappush(pq, (d_u + ec, v))

        if parent[1] == -1:
            return None
        cur = 1
        while parent[cur] != 0 and parent[cur] != -1:
            cur = parent[cur]
        return nodes[cur]

    def _nfz_visibility_waypoint(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        avoid_nfzs: List[Dict[str, Any]],
    ) -> Optional[Tuple[float, float]]:
        return self._visibility_waypoint(sx, sy, gx, gy, avoid_nfzs, storms=None)

    def _compute_safe_move(
        self,
        drone: Dict[str, Any],
        gx: float,
        gy: float,
        state: Dict[str, Any],
        active_nfzs: List[Dict[str, Any]],
        avoid_nfzs: List[Dict[str, Any]],
        storms: List[Dict[str, Any]],
        allow_storm_if_better: bool = True,
    ) -> Tuple[float, float, float, float, float]:
        """Compute optimal 1-tick MOVE target (tx, ty) avoiding NFZs and arbitrage-routing storms."""
        sx, sy = float(drone["x"]), float(drone["y"])
        max_spd = float(drone["max_speed"])
        base_dr = float(DRONE_SPECS[drone["drone_class"]]["base_drain"])
        pw = float(drone["payload_weight"])
        wx = float(state["wind"]["vx"])
        wy = float(state["wind"]["vy"])

        # 1. Evacuate safely outward if inside ACTIVE or IMMINENT-WARNING NFZ
        inside_any = any(distance(sx, sy, z["x"], z["y"]) <= float(z["radius"]) + 2.0 for z in avoid_nfzs)
        if inside_any:
            best_evac: Optional[Tuple[float, float, float, float, float]] = None
            best_evac_score = -1e18
            for i in range(12):
                ang = (2.0 * math.pi * i) / 12.0
                out_x = _clamp(sx + (max_spd + 16.0) * math.cos(ang))
                out_y = _clamp(sy + (max_spd + 16.0) * math.sin(ang))
                tx, ty = _wind_compensated_target(sx, sy, out_x, out_y, max_spd, wx, wy, storms, active_nfzs)
                nx, ny, dr, _, nfz_act = _simulate_move_step(sx, sy, tx, ty, max_spd, base_dr, pw, wx, wy, storms, active_nfzs)
                min_clr = min(distance(nx, ny, z["x"], z["y"]) - float(z["radius"]) for z in avoid_nfzs)
                ev_score = min_clr * 10.0 - (2000.0 if nfz_act else 0.0) - 0.05 * distance(nx, ny, gx, gy)
                if ev_score > best_evac_score:
                    best_evac_score = ev_score
                    best_evac = (tx, ty, nx, ny, dr)
            if best_evac is not None:
                return best_evac

        # 2. Direct wind-compensated move
        tx0, ty0 = _wind_compensated_target(sx, sy, gx, gy, max_spd, wx, wy, storms, active_nfzs)
        nx0, ny0, dr0, st0, nfz0 = _simulate_move_step(
            sx, sy, tx0, ty0, max_spd, base_dr, pw, wx, wy, storms, avoid_nfzs
        )
        _, _, _, _, nfz0_act = _simulate_move_step(
            sx, sy, tx0, ty0, max_spd, base_dr, pw, wx, wy, storms, active_nfzs
        )

        near_nfz = False
        for z in avoid_nfzs:
            if distance(nx0, ny0, z["x"], z["y"]) <= float(z["radius"]) + 3.0:
                near_nfz = True
                break

        if not nfz0 and not nfz0_act and not near_nfz and not st0:
            return tx0, ty0, nx0, ny0, dr0

        # 3. NFZ-only hard-exclusion visibility waypoint (aligned with _exact_return_rollout; storms handled by 1-tick tangent+fan)
        vis_wp = self._nfz_visibility_waypoint(sx, sy, gx, gy, avoid_nfzs)
        steer_gx, steer_gy = vis_wp if vis_wp is not None else (gx, gy)

        # 4. Candidate waypoints: visibility waypoint + tangents + 18-angle fan
        candidates: List[Tuple[float, float]] = [(steer_gx, steer_gy)]
        if vis_wp is not None:
            candidates.append((gx, gy))

        obstacles: List[Tuple[float, float, float]] = []
        for z in avoid_nfzs:
            if segment_intersects_circle(sx, sy, steer_gx, steer_gy, z["x"], z["y"], float(z["radius"]) + 10.0):
                obstacles.append((float(z["x"]), float(z["y"]), float(z["radius"]) + 14.0))
        for s in storms:
            if segment_intersects_circle(sx, sy, steer_gx, steer_gy, s["x"], s["y"], float(s["radius"]) + 6.0):
                obstacles.append((float(s["x"]), float(s["y"]), float(s["radius"]) + 10.0))

        for cx, cy, rad in obstacles:
            dx = cx - sx
            dy = cy - sy
            d_obs = math.hypot(dx, dy)
            if d_obs > rad + 1.0:
                base_ang = math.atan2(dy, dx)
                sin_val = min(0.99, rad / d_obs)
                tang_ang = math.asin(sin_val) + 0.10
                tang_dist = math.sqrt(max(1.0, d_obs * d_obs - rad * rad))
                for sign in (-1.0, 1.0):
                    a = base_ang + sign * tang_ang
                    candidates.append((_clamp(sx + tang_dist * math.cos(a)), _clamp(sy + tang_dist * math.sin(a))))
            else:
                ang = math.atan2(steer_gy - sy, steer_gx - sx)
                for off in (-1.4, -0.9, -0.5, 0.5, 0.9, 1.4):
                    candidates.append((_clamp(sx + max_spd * 1.5 * math.cos(ang + off)), _clamp(sy + max_spd * 1.5 * math.sin(ang + off))))

        goal_ang = math.atan2(steer_gy - sy, steer_gx - sx)
        for deg in (-165, -140, -115, -90, -70, -50, -35, -20, -10, 10, 20, 35, 50, 70, 90, 115, 140, 165):
            a = goal_ang + math.radians(deg)
            candidates.append((_clamp(sx + max_spd * 1.4 * math.cos(a)), _clamp(sy + max_spd * 1.4 * math.sin(a))))

        best_choice: Optional[Tuple[float, float, float, float, float]] = None
        best_cost = 1e18
        bat = float(drone["battery"])
        goal_in_storm = in_storm(gx, gy, storms)
        start_in_storm = in_storm(sx, sy, storms)

        for wpx, wpy in candidates:
            tx, ty = _wind_compensated_target(sx, sy, wpx, wpy, max_spd, wx, wy, storms, active_nfzs)
            nx, ny, dr, st_hit, nfz_avoid_hit = _simulate_move_step(
                sx, sy, tx, ty, max_spd, base_dr, pw, wx, wy, storms, avoid_nfzs
            )
            nfz_act_hit = False
            for z in active_nfzs:
                if segment_intersects_circle(sx, sy, nx, ny, z["x"], z["y"], z["radius"]):
                    nfz_act_hit = True
                    break

            rem_d = distance(nx, ny, steer_gx, steer_gy)
            cost = rem_d + dr * 3.8
            if nfz_act_hit:
                cost += 80000.0
            elif nfz_avoid_hit:
                cost += 20000.0
            else:
                for z in avoid_nfzs:
                    if distance(nx, ny, z["x"], z["y"]) <= float(z["radius"]) + 3.0:
                        cost += 2500.0
                        break

            if st_hit and not goal_in_storm:
                if not allow_storm_if_better or bat < 38.0:
                    cost += 280.0
                else:
                    cost += 60.0

            for z in avoid_nfzs:
                if segment_intersects_circle(nx, ny, steer_gx, steer_gy, z["x"], z["y"], float(z["radius"]) + 3.0):
                    cost += 22.0
                    break

            if cost < best_cost:
                best_cost = cost
                best_choice = (tx, ty, nx, ny, dr)

        if best_choice is not None:
            return best_choice
        return tx0, ty0, nx0, ny0, dr0

    # ------------------------------------------------------------------
    # Telemetry & State Maintenance
    # ------------------------------------------------------------------

    def _update_telemetry(self, state: Dict[str, Any]) -> None:
        tick = int(state["tick"])
        for s in state.get("storms", []):
            if s.get("surge_status") == "WARNING":
                if s["id"] not in self.storm_warn_tick:
                    self.storm_warn_tick[s["id"]] = tick
            elif s.get("surge_status") == "CALM":
                self.storm_warn_tick.pop(s["id"], None)

        visible_rz = {rz["id"] for rz in state.get("recon_zones", [])}
        for zid, rz in self.initial_recon_zones.items():
            if tick >= int(rz["active_tick"]) and zid not in visible_rz:
                self.scanned_recon_ids.add(zid)
                self.recon_assignments.pop(zid, None)

        cur_order_ids: Set[str] = set()
        for o in state.get("orders", []):
            oid = o["id"]
            cur_order_ids.add(oid)
            self.order_cache[oid] = o
            if oid not in self.seen_order_ids:
                self.seen_order_ids.add(oid)
                pw = PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                self.seen_order_value_sum += float(o["base_reward"]) * pw

        for d in state.get("drones", []):
            did = d["id"]
            bat = float(d["battery"])
            prev_b = self.prev_drone_bat.get(did)
            if prev_b is not None and bat < prev_b:
                self.est_battery_used += (prev_b - bat)
            self.prev_drone_bat[did] = bat

            prev_cargo = self.prev_drone_cargo.get(did, [])
            cur_cargo = set(d["cargo"])
            for oid in prev_cargo:
                if oid not in cur_cargo and oid not in cur_order_ids and oid not in self.delivered_ids:
                    o_info = self.order_cache.get(oid)
                    if o_info and tick <= int(o_info["expire_tick"]) + 1:
                        self.delivered_ids.add(oid)
                        oh = self.hubs.get(o_info.get("origin_hub_id", o_info["hub_id"]))
                        if oh:
                            td = distance(oh["x"], oh["y"], o_info["x"], o_info["y"])
                            self.est_useful_work += (float(o_info["weight"]) + WORK_WEIGHT_FLOOR) * td
            self.prev_drone_cargo[did] = list(d["cargo"])

    # ------------------------------------------------------------------
    # True Marginal-Score Value Engine
    # ------------------------------------------------------------------

    def _order_marginal_value(
        self,
        order: Dict[str, Any],
        load_tick: int,
        deliver_tick: int,
        est_total_val: float,
    ) -> float:
        if deliver_tick > int(order["expire_tick"]):
            return -100.0
        pw = PRIORITY_WEIGHTS.get(order["priority"], 1.0)
        base_val = float(order["base_reward"]) * pw
        fresh = _freshness_at(order, load_tick, deliver_tick)
        fresh_val = base_val * fresh
        denom = max(3500.0, est_total_val)

        ontime = deliver_tick <= int(order["deadline_tick"])
        if ontime:
            pts = (450.0 + 250.0) * (fresh_val / denom)
            if order["priority"] in ("CRITICAL", "URGENT"):
                span = max(1, int(order["deadline_tick"]) - int(order.get("spawn_tick") or 0))
                slack = max(0.0, min(1.0, (int(order["deadline_tick"]) - deliver_tick) / span))
                pts += 60.0 * (fresh_val * slack / denom)
        else:
            pts = 225.0 * (fresh_val / denom)

        oh = self.hubs.get(order.get("origin_hub_id", order["hub_id"]))
        if oh:
            work = (float(order["weight"]) + WORK_WEIGHT_FLOOR) * distance(
                oh["x"], oh["y"], order["x"], order["y"]
            )
            w0 = max(self.est_useful_work, 55000.0)
            b0 = max(self.est_battery_used, 1400.0)
            dE_dW = 175.0 * (EFFICIENCY_HALF_SAT * b0) / ((w0 + EFFICIENCY_HALF_SAT * b0) ** 2)
            pts += work * dE_dW
            if len(self.delivered_ids) < 52:
                pts += 0.65
        return pts

    def _eval_delivery_sequence(
        self,
        d_class: str,
        start_x: float,
        start_y: float,
        start_tick: int,
        start_bat: float,
        orders_list: List[Dict[str, Any]],
        load_tick: int,
        hubs_by_id: Dict[str, Dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: List[Dict[str, Any]],
        nfzs: List[Dict[str, Any]],
        est_total_val: float,
        is_endgame: bool,
        strict_reserve: bool = True,
        nfz_all: Optional[List[Dict[str, Any]]] = None,
        avail_by_hub: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        pad_slack_by_hub: Optional[Dict[str, int]] = None,
        lam_chg: float = 0.45,
        use_rate_mode: bool = False,
        est_total_orders: int = 160,
    ) -> Optional[Dict[str, Any]]:
        n = len(orders_list)
        if n == 0:
            return None

        # Pre-check if any order dropoff is completely blocked by NFZs
        def _seq_eval(seq: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            cx, cy = start_x, start_y
            cur_t = start_tick
            cur_bat = start_bat
            rem_w = sum(float(o["weight"]) for o in seq)
            total_dv = 0.0
            total_dw = 0.0
            ontime_cnt = 0
            use_cons = strict_reserve and (math.hypot(wind_vx, wind_vy) >= 28.0)
            denom_val = max(3500.0, est_total_val)

            for o in seq:
                lt, lb = self._estimate_leg(
                    d_class, cx, cy, o["x"], o["y"], rem_w,
                    wind_vx, wind_vy, storms, nfzs, stop_rim=DELIVERY_RIM, conservative=use_cons,
                )
                deliv_t = cur_t + lt
                if deliv_t > int(o["expire_tick"]) or deliv_t >= self.max_ticks:
                    return None
                # Pre-check NFZ dropoff window at estimated delivery tick
                if nfz_all:
                    act_at_t = [
                        z for z in nfz_all
                        if int(z.get("start_tick", 0)) <= deliv_t <= int(z.get("end_tick", 9999))
                    ]
                    if act_at_t and self._safe_delivery_point(cx, cy, o["x"], o["y"], act_at_t) is None:
                        return None
                cur_bat -= (lb + 0.4)
                if cur_bat < 0.0:
                    return None
                pw_o = PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                base_val = float(o["base_reward"]) * pw_o
                fresh = _freshness_at(o, load_tick, deliv_t)
                fresh_val = base_val * fresh
                if deliv_t <= int(o["deadline_tick"]):
                    dv = (450.0 + 250.0) * (fresh_val / denom_val)
                    if o["priority"] in ("CRITICAL", "URGENT"):
                        span = max(1, int(o["deadline_tick"]) - int(o.get("spawn_tick") or 0))
                        slack = max(0.0, min(1.0, (int(o["deadline_tick"]) - deliv_t) / span))
                        dv += 60.0 * (fresh_val * slack / denom_val)
                    ontime_cnt += 1
                else:
                    dv = 225.0 * (fresh_val / denom_val)
                total_dv += dv
                oh = self.hubs.get(o.get("origin_hub_id", o["hub_id"]))
                if oh:
                    total_dw += (float(o["weight"]) + WORK_WEIGHT_FLOOR) * distance(
                        oh["x"], oh["y"], o["x"], o["y"]
                    )
                cx, cy = _point_to_rim(cx, cy, o["x"], o["y"], DELIVERY_RIM)
                rem_w = max(0.0, rem_w - float(o["weight"]))
                cur_t = deliv_t + 1

            rem_ticks_after = max(0, self.max_ticks - 1 - cur_t)
            ret_cons = strict_reserve and (math.hypot(wind_vx, wind_vy) >= 32.0)
            ret_hid, ret_t, ret_b = self._nearest_hub_cost(
                d_class, cx, cy, 0.0, hubs_by_id, wind_vx, wind_vy, storms, nfzs,
                require_power=True, arrival_tick=cur_t + 5, conservative=ret_cons,
            )
            if ret_hid is None:
                ret_hid, ret_t, ret_b = self._nearest_hub_cost(
                    d_class, cx, cy, 0.0, hubs_by_id, wind_vx, wind_vy, storms, nfzs,
                    require_power=False, arrival_tick=cur_t + 5, conservative=ret_cons,
                )

            wind_mag = math.hypot(wind_vx, wind_vy)
            gale_res = max(0.0, (wind_mag - 24.0) * (0.45 if d_class == "SCOUT" else (0.55 if d_class == "RUNNER" else 0.75)))
            if strict_reserve:
                reserve = (7.0 if d_class == "SCOUT" else (8.0 if d_class == "RUNNER" else 9.5)) + gale_res
            else:
                reserve = (4.5 if d_class == "SCOUT" else (5.5 if d_class == "RUNNER" else 6.8)) + gale_res * 0.8

            can_return = (cur_bat >= ret_b + reserve)
            can_endgame_survive = is_endgame and (rem_ticks_after <= 20) and (cur_bat >= 1.50 * rem_ticks_after + 4.5)

            if not can_return and not can_endgame_survive:
                return None

            trip_ticks = max(1, cur_t - start_tick)
            eff_ret_t = 0 if (can_endgame_survive and not can_return) else int(0.55 * ret_t)
            total_ticks = max(1, trip_ticks + eff_ret_t)
            bat_used = (start_bat - cur_bat) + (0.0 if (can_endgame_survive and not can_return) else ret_b)

            # Exact finite-difference efficiency score delta matching skyfleet/scoring.py
            w0 = max(self.est_useful_work, 45000.0)
            b0 = max(self.est_battery_used, 1200.0)
            eff_before = w0 / (w0 + EFFICIENCY_HALF_SAT * b0)
            eff_after = (w0 + total_dw) / (w0 + total_dw + EFFICIENCY_HALF_SAT * (b0 + max(0.0, bat_used)))
            dE = 175.0 * (eff_after - eff_before)

            # Coverage ramp bonus ONLY for on-time deliveries when below 30% of estimated total orders
            cov_bonus = 0.0
            if len(self.delivered_ids) < max(48, int(0.30 * est_total_orders)):
                cov_bonus = 0.65 * ontime_cnt

            # Open-path hub continuation credit: prefer tours ending at powered, open-pad, busy hubs
            cont_bonus = 0.0
            if ret_hid and ret_hid in hubs_by_id:
                rh = hubs_by_id[ret_hid]
                if rh.get("power_status") != "OUTAGE":
                    cont_bonus += 0.20
                if self._cur_pad_calendar is not None:
                    w_ret = self._expected_pad_wait(
                        self._cur_pad_calendar,
                        ret_hid,
                        max(1, int(rh["charge_pads"])),
                        max(0, cur_t + ret_t - self._tl_tick),
                        4,
                    )
                    cont_bonus -= min(0.80, 0.18 * w_ret)
                elif pad_slack_by_hub and pad_slack_by_hub.get(ret_hid, 0) > 0:
                    cont_bonus += 0.15
                if avail_by_hub and avail_by_hub.get(ret_hid):
                    cont_bonus += min(0.45, 0.06 * len(avail_by_hub[ret_hid]))

            d_score = total_dv + dE + cov_bonus
            if d_score <= 0.0:
                return None

            if use_rate_mode:
                chg_term = 0.0 if is_endgame else (lam_chg * max(0.0, bat_used) / CHARGE_RATE_PER_TICK)
                metric = (d_score + cont_bonus) / max(8.0, float(total_ticks) + chg_term)
            else:
                opp_rate = (0.175 if d_class == "SCOUT" else (0.155 if d_class == "RUNNER" else 0.128)) * self._class_opp_scale.get(d_class, 1.0)
                metric = d_score + cont_bonus - opp_rate * total_ticks - 0.015 * bat_used

            return {
                "order_ids": [o["id"] for o in seq],
                "points": d_score,
                "dv": total_dv,
                "de": dE,
                "metric": metric,
                "total_ticks": total_ticks,
                "trip_ticks": trip_ticks,
                "bat_used": bat_used,
                "end_bat": cur_bat,
                "ret_bat": ret_b,
                "ret_hub": ret_hid,
                "ontime_cnt": ontime_cnt,
                "finish_tick": cur_t,
            }

        best_eval: Optional[Dict[str, Any]] = None
        if n <= 4:
            for perm in itertools.permutations(orders_list):
                ev = _seq_eval(list(perm))
                if ev is not None and (best_eval is None or ev["metric"] > best_eval["metric"]):
                    best_eval = ev
        else:
            # Multi-seed sequences for k = 5..6: heavy-first, deadline-first, nearest-neighbor + bounded 2-opt
            def _nn_seq(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                rem = list(items)
                out: List[Dict[str, Any]] = []
                cx0, cy0 = start_x, start_y
                while rem:
                    pick = min(rem, key=lambda o: (distance(cx0, cy0, o["x"], o["y"]), int(o["deadline_tick"]), o["id"]))
                    out.append(pick)
                    rem.remove(pick)
                    cx0, cy0 = float(pick["x"]), float(pick["y"])
                return out

            seeds = [
                sorted(orders_list, key=lambda o: (-float(o["weight"]), int(o["deadline_tick"]), o["id"])),
                sorted(orders_list, key=lambda o: (int(o["deadline_tick"]), distance(start_x, start_y, o["x"], o["y"]), o["id"])),
                _nn_seq(orders_list),
            ]
            seen_s: Set[Tuple[str, ...]] = set()
            for seq0 in seeds:
                key0 = tuple(o["id"] for o in seq0)
                if key0 in seen_s:
                    continue
                seen_s.add(key0)
                ev0 = _seq_eval(seq0)
                if ev0 is not None and (best_eval is None or ev0["metric"] > best_eval["metric"]):
                    best_eval = ev0
                # Bounded 2-opt local refinement (<= 25 swaps total)
                cur_seq = list(seq0)
                cur_ev = ev0
                swaps = 0
                for i in range(n - 1):
                    for j in range(i + 1, n):
                        if swaps >= 25:
                            break
                        swaps += 1
                        cand_seq = cur_seq[:i] + list(reversed(cur_seq[i:j + 1])) + cur_seq[j + 1:]
                        k_c = tuple(o["id"] for o in cand_seq)
                        if k_c in seen_s:
                            continue
                        seen_s.add(k_c)
                        ev_c = _seq_eval(cand_seq)
                        if ev_c is not None and (cur_ev is None or ev_c["metric"] > cur_ev["metric"]):
                            cur_ev = ev_c
                            cur_seq = cand_seq
                            if best_eval is None or ev_c["metric"] > best_eval["metric"]:
                                best_eval = ev_c
        return best_eval

    def _verify_tour_exact_rollout(
        self,
        d_class: str,
        sx: float,
        sy: float,
        cur_bat: float,
        order_objs: List[Dict[str, Any]],
        start_tick: int,
        hubs_by_id: Dict[str, Dict[str, Any]],
        state: Dict[str, Any],
        avoid_nfzs: List[Dict[str, Any]],
    ) -> Tuple[bool, float]:
        """Exact digital-twin pre-departure gate: simulate tour legs + exact return rollout.

        Returns (is_feasible_with_cur_bat, exact_required_battery).
        """
        if not order_objs:
            return True, 0.0
        spec = DRONE_SPECS[d_class]
        max_spd = float(spec["max_speed"])
        base_dr = float(spec["base_drain"])
        rem_w = sum(float(o["weight"]) for o in order_objs)
        cx, cy = sx, sy
        t_cur = start_tick
        total_dr = 0.0
        use_tl = (self._tl_tick == int(state["tick"]) and bool(self._wind_tl) and bool(self._storms_tl))
        tl_len = len(self._wind_tl) if use_tl else 0
        st_len = len(self._storms_tl) if use_tl else 0

        for o in order_objs:
            ox, oy = float(o["x"]), float(o["y"])
            gx, gy = _point_to_rim(cx, cy, ox, oy, DELIVERY_RIM)
            steps = 0
            while distance(cx, cy, ox, oy) > DELIVERY_RADIUS - 0.5 and steps < 28:
                off = max(0, t_cur - self._tl_tick) if use_tl else 0
                wx_k, wy_k = self._wind_tl[min(off, tl_len - 1)] if use_tl else (float(state["wind"]["vx"]), float(state["wind"]["vy"]))
                st_k = self._storms_tl[min(off, st_len - 1)] if use_tl else state.get("storms", [])
                tx_k, ty_k = _wind_compensated_target(cx, cy, gx, gy, max_spd, wx_k, wy_k, st_k, avoid_nfzs)
                nx_k, ny_k, dr_k, st_h, _ = _simulate_move_step(
                    cx, cy, tx_k, ty_k, max_spd, base_dr, rem_w, wx_k, wy_k, st_k, avoid_nfzs
                )
                total_dr += dr_k + (0.28 if st_h else 0.05)
                cx, cy = nx_k, ny_k
                t_cur += 1
                steps += 1
                if t_cur >= self.max_ticks:
                    break
            # Airborne delivery drain (unless docked)
            if not any(distance(cx, cy, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs_by_id.values()):
                off = max(0, t_cur - self._tl_tick) if use_tl else 0
                st_k = self._storms_tl[min(off, st_len - 1)] if use_tl else state.get("storms", [])
                total_dr += 0.3 * (STORM_BATTERY_MULT if in_storm(cx, cy, st_k) else 1.0)
            rem_w = max(0.0, rem_w - float(o["weight"]))
            t_cur += 1

        # Exact return rollout from final delivery point with 0 payload
        off_end = max(0, t_cur - self._tl_tick) if use_tl else 0
        st_end = self._storms_tl[min(off_end, st_len - 1)] if use_tl else state.get("storms", [])
        _, _, ret_b = self._min_exact_return(
            d_class, cx, cy, 0.0, hubs_by_id, t_cur, state, st_end, avoid_nfzs
        )
        margin = self._return_safety_margin(d_class, state, st_end)
        req_bat = total_dr + ret_b + margin
        return (cur_bat >= req_bat), req_bat

    def _exact_endgame_hover_safe(
        self,
        d_class: str,
        sx: float,
        sy: float,
        start_tick: int,
        start_bat: float,
        active_nfzs: List[Dict[str, Any]],
        state: Dict[str, Any],
    ) -> bool:
        """Exact tick-by-tick survival rollout from start_tick through max_ticks - 1.

        Returns True iff the drone can safely hover (stepping out of storms if helpful)
        with >= 2.5 battery margin at every tick and 0 NFZ violations.
        """
        if start_tick >= self.max_ticks:
            return start_bat >= 2.5
        if self.max_ticks - start_tick > 36:
            return False
        cx, cy = sx, sy
        bat = start_bat
        use_tl = (self._tl_tick == int(state["tick"]) and bool(self._storms_tl))
        st_len = len(self._storms_tl) if use_tl else 0
        wx_len = len(self._wind_tl) if use_tl else 0
        spec = DRONE_SPECS[d_class]
        max_spd = float(spec["max_speed"])
        base_dr = float(spec["base_drain"])

        for tk in range(start_tick, self.max_ticks):
            off = max(0, tk - self._tl_tick) if use_tl else 0
            st_k = self._storms_tl[min(off, st_len - 1)] if use_tl else state.get("storms", [])
            nfz_k = [z for z in active_nfzs if int(z.get("end_tick", 9999)) >= tk]
            if in_nfz(cx, cy, nfz_k):
                return False
            in_st_k = in_storm(cx, cy, st_k)
            if in_st_k and wx_len > 0:
                wx_k, wy_k = self._wind_tl[min(off, wx_len - 1)]
                # Try 1-tick step outward from nearest storm if cheaper than staying inside
                s0 = min(st_k, key=lambda s: distance(cx, cy, s["x"], s["y"]) - float(s["radius"]))
                ang = math.atan2(cy - float(s0["y"]), cx - float(s0["x"]))
                gx = _clamp(cx + (max_spd + 10.0) * math.cos(ang))
                gy = _clamp(cy + (max_spd + 10.0) * math.sin(ang))
                tx, ty = _wind_compensated_target(cx, cy, gx, gy, max_spd, wx_k, wy_k, st_k, nfz_k)
                nx, ny, dr_m, _, nfz_m = _simulate_move_step(cx, cy, tx, ty, max_spd, base_dr, 0.0, wx_k, wy_k, st_k, nfz_k)
                if not nfz_m and not in_storm(nx, ny, st_k) and bat - dr_m >= 2.5 + 0.65 * (self.max_ticks - 1 - tk):
                    bat -= dr_m
                    cx, cy = nx, ny
                    continue
            hov_dr = HOVER_DRAIN * (STORM_BATTERY_MULT if in_st_k else 1.0)
            bat -= hov_dr
            if bat < 2.5:
                return False
        return True

    # ------------------------------------------------------------------
    # Recon Planner
    # ------------------------------------------------------------------

    def _plan_recon(
        self,
        state: Dict[str, Any],
        drones: List[Dict[str, Any]],
        hubs_by_id: Dict[str, Dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        tick = int(state["tick"])
        assigned_drones: Dict[str, Dict[str, Any]] = {}

        unscanned = [
            rz for zid, rz in sorted(self.initial_recon_zones.items())
            if zid not in self.scanned_recon_ids and tick <= int(rz["expire_tick"])
        ]
        if not unscanned:
            return assigned_drones

        used_drones: Set[str] = set()
        for rz in unscanned:
            zid = rz["id"]
            act_t = int(rz["active_tick"])
            prev_did = self.recon_assignments.get(zid)
            candidates: List[Tuple[float, str, Dict[str, Any]]] = []

            for d in drones:
                if d["crashed"] or d["id"] in used_drones:
                    continue
                if d["cargo"]:
                    # Allow loaded SCOUT/RUNNER to sweep active/imminent recon zones en route
                    if d["drone_class"] in ("SCOUT", "RUNNER") and tick + 6 >= act_t:
                        sr_chk = float(d["sensor_radius"])
                        if distance(d["x"], d["y"], rz["x"], rz["y"]) <= sr_chk + 110.0:
                            pass
                        else:
                            continue
                    else:
                        continue
                nfzs_d = self._effective_nfzs_for_speed(state, float(d["max_speed"]))
                sr = float(d["sensor_radius"])
                rim = max(10.0, sr - 3.0)
                lt, lb = self._estimate_leg(
                    d["drone_class"], d["x"], d["y"], rz["x"], rz["y"],
                    float(d["payload_weight"]), wind_vx, wind_vy, storms, nfzs_d, stop_rim=rim, conservative=True,
                )
                if tick + lt + 2 < act_t:
                    continue
                rx, ry = _point_to_rim(d["x"], d["y"], rz["x"], rz["y"], rim)
                _, _, ret_b = self._nearest_hub_cost(
                    d["drone_class"], rx, ry, float(d["payload_weight"]),
                    hubs_by_id, wind_vx, wind_vy, storms, nfzs_d, require_power=False, conservative=True,
                )
                if float(d["battery"]) < lb + ret_b + 10.0:
                    continue

                class_bonus = -18.0 if d["drone_class"] == "SCOUT" else (0.0 if d["drone_class"] == "RUNNER" else 20.0)
                enroute_bonus = -12.0 if d["cargo"] else 0.0
                hyst_bonus = -8.0 if d["id"] == prev_did else 0.0
                cost = lt + class_bonus + enroute_bonus + hyst_bonus
                candidates.append((cost, d["id"], d))

            if candidates:
                candidates.sort(key=lambda x: (x[0], x[1]))
                _, chosen_did, _ = candidates[0]
                self.recon_assignments[zid] = chosen_did
                assigned_drones[chosen_did] = rz
                used_drones.add(chosen_did)

        return assigned_drones

    # ------------------------------------------------------------------
    # Hub-and-Spoke Relay Opportunity Finder
    # ------------------------------------------------------------------

    def _find_relay_batch(
        self,
        drone: Dict[str, Any],
        hub_id: str,
        available_at_hub: List[Dict[str, Any]],
        reserved_orders: Set[str],
        state: Dict[str, Any],
        hubs_by_id: Dict[str, Dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: List[Dict[str, Any]],
        nfzs: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if drone["drone_class"] not in ("HEAVY", "RUNNER"):
            return None
        if len(hubs_by_id) < 2:
            return None
        tick = int(state["tick"])
        if tick > self.max_ticks - 38:
            return None

        h_orig = hubs_by_id[hub_id]
        max_p = float(drone["max_payload"])
        best_relay: Optional[Dict[str, Any]] = None
        best_score = 0.0

        for target_hid, h_mid in hubs_by_id.items():
            if target_hid == hub_id:
                continue
            shuttle_t, shuttle_b = self._estimate_leg(
                drone["drone_class"], h_orig["x"], h_orig["y"], h_mid["x"], h_mid["y"],
                max_p * 0.75, wind_vx, wind_vy, storms, nfzs, stop_rim=HUB_RIM, conservative=True,
            )
            if float(drone["battery"]) < shuttle_b + 12.0:
                continue

            cands: List[Tuple[float, Dict[str, Any]]] = []
            for o in available_at_hub:
                if o["id"] in reserved_orders:
                    continue
                if o.get("perishable", False) and float(o.get("decay_rate", 0.0)) > 0.015:
                    continue
                if float(o["weight"]) > max_p:
                    continue
                d_orig = distance(h_orig["x"], h_orig["y"], o["x"], o["y"])
                d_mid = distance(h_mid["x"], h_mid["y"], o["x"], o["y"])
                if d_orig < 370.0 or d_mid > 0.68 * d_orig:
                    continue
                est_deliv_t = max(2, math.ceil(d_mid / 30.0))
                if tick + shuttle_t + 2 + est_deliv_t > int(o["deadline_tick"]):
                    continue
                val = float(o["base_reward"]) * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                cands.append((val * (d_orig - d_mid) / max(1.0, float(o["weight"])), o))

            if len(cands) < 2:
                continue

            cands.sort(key=lambda x: (-x[0], x[1]["id"]))
            picked: List[Dict[str, Any]] = []
            w_sum = 0.0
            for _, o in cands:
                if w_sum + float(o["weight"]) <= max_p + 1e-6:
                    picked.append(o)
                    w_sum += float(o["weight"])
                    if len(picked) >= 4:
                        break

            if len(picked) >= 2:
                total_saved = sum(
                    distance(h_orig["x"], h_orig["y"], o["x"], o["y"])
                    - distance(h_mid["x"], h_mid["y"], o["x"], o["y"])
                    for o in picked
                )
                score = total_saved / max(1.0, float(shuttle_t))
                if score > 24.0 and score > best_score:
                    best_score = score
                    best_relay = {
                        "target_hub": target_hid,
                        "order_ids": [o["id"] for o in picked],
                        "shuttle_t": shuttle_t,
                        "shuttle_b": shuttle_b,
                        "score": score,
                    }

        return best_relay

    # ------------------------------------------------------------------
    # Gantt Charging Hub Selector (Exact-Rollout Safe!)
    # ------------------------------------------------------------------

    def _reserve_pad_slots(
        self,
        pad_calendar: Dict[str, List[int]],
        hub_id: str,
        start_offset: int,
        duration: int,
    ) -> None:
        slots = pad_calendar.get(hub_id)
        if slots is None:
            return
        s0 = max(0, min(29, int(start_offset)))
        s1 = max(s0 + 1, min(30, s0 + max(1, int(duration))))
        for t in range(s0, s1):
            slots[t] += 1

    def _expected_pad_wait(
        self,
        pad_calendar: Dict[str, List[int]],
        hub_id: str,
        pads: int,
        arr_offset: int,
        need_ticks: int,
    ) -> float:
        slots = pad_calendar.get(hub_id)
        if slots is None:
            return 0.0
        s0 = max(0, min(29, int(arr_offset)))
        s1 = min(30, s0 + max(1, int(need_ticks)))
        wait = 0.0
        for t in range(s0, s1):
            if slots[t] >= pads:
                wait += 1.0 + 0.5 * (slots[t] - pads)
        return wait

    def _choose_charge_hub(
        self,
        drone: Dict[str, Any],
        hubs_by_id: Dict[str, Dict[str, Any]],
        pad_calendar: Dict[str, List[int]],
        avail_by_hub: Dict[str, List[Dict[str, Any]]],
        state: Dict[str, Any],
        storms: List[Dict[str, Any]],
        avoid_nfzs: List[Dict[str, Any]],
        tick: int,
    ) -> str:
        sx, sy = float(drone["x"]), float(drone["y"])
        bat = float(drone["battery"])
        max_bat = float(drone["max_battery"])
        max_p = float(drone["max_payload"])
        pw = float(drone["payload_weight"])
        d_class = drone["drone_class"]

        # Prevent mid-flight RTB hub ping-pong: stay locked on committed CHARGE hub if online & safely reachable
        prev_pl = self.plans.get(drone["id"])
        if prev_pl and prev_pl.get("mode") == "CHARGE" and prev_pl.get("hub_id") in hubs_by_id:
            phid = prev_pl["hub_id"]
            ph = hubs_by_id[phid]
            if not (avoid_nfzs and self._safe_hub_point(sx, sy, ph, avoid_nfzs) is None):
                plt, plb = self._exact_return_rollout(d_class, sx, sy, pw, ph, tick, state, storms, avoid_nfzs)
                pstat = ph.get("power_status", "ONLINE")
                if pstat == "ONLINE" and bat >= plb + 4.5:
                    return phid

        best_hid: Optional[str] = None
        best_score = 1e18

        # Also track absolute minimum-drain hub for emergency fallback
        min_drain_hid: Optional[str] = None
        min_drain_val = 1e18

        for hid, h in hubs_by_id.items():
            # Skip hubs completely covered by active/imminent NFZs if another hub is reachable
            if avoid_nfzs and self._safe_hub_point(sx, sy, h, avoid_nfzs) is None:
                continue

            lt, lb = self._exact_return_rollout(
                d_class, sx, sy, pw, h, tick, state, storms, avoid_nfzs
            )
            if lb < min_drain_val or (abs(lb - min_drain_val) < 1e-6 and (min_drain_hid is None or hid < min_drain_hid)):
                min_drain_val = lb
                min_drain_hid = hid

            if bat < lb + 4.5:
                continue

            arr_t = tick + lt
            pads = max(1, int(h["charge_pads"]))
            need_chg = max(1, math.ceil(max(0.0, 0.85 * max_bat - max(0.0, bat - lb)) / CHARGE_RATE_PER_TICK))
            pstatus = h.get("power_status", "ONLINE")
            blackout_pen = 0.0
            if pstatus == "OUTAGE":
                be = h.get("blackout_end")
                wait_out = max(0, (int(be) - arr_t)) if be is not None else 25
                blackout_pen = 45.0 + wait_out * 2.5
            elif pstatus == "WARNING":
                bin_t = h.get("blackout_in")
                if bin_t is not None and lt + 4 >= int(bin_t):
                    be = h.get("blackout_end")
                    dur = max(10, (int(be) - (tick + int(bin_t)))) if be is not None else 25
                    blackout_pen = 24.0 + dur * 1.2

            exp_wait = self._expected_pad_wait(pad_calendar, hid, pads, lt, need_chg)
            queue_pen = min(20.0, exp_wait * 1.40)

            # Weight waiting orders by class compatibility & priority!
            compat_val = 0.0
            for o in avail_by_hub.get(hid, []):
                ow = float(o["weight"])
                if ow <= max_p + 1e-6:
                    pw_o = PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                    if d_class == "HEAVY" and ow > 7.5:
                        pw_o *= 1.8
                    elif d_class == "RUNNER" and ow > 4.0:
                        pw_o *= 1.3
                    compat_val += pw_o
            order_bonus = min(7.5, compat_val * 0.65)
            prev_pl = self.plans.get(drone["id"])
            hyst_bonus = 12.0 if (prev_pl and prev_pl.get("mode") == "CHARGE" and prev_pl.get("hub_id") == hid) else 0.0

            score = lt * 1.3 + lb * 0.28 + blackout_pen + queue_pen - order_bonus - hyst_bonus
            if score < best_score or (abs(score - best_score) < 1e-6 and (best_hid is None or hid < best_hid)):
                best_score = score
                best_hid = hid

        if best_hid is not None:
            return best_hid
        return min_drain_hid if min_drain_hid is not None else self.hub_ids[0]

    # ------------------------------------------------------------------
    # Main Decision Loop
    # ------------------------------------------------------------------

    def decide(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            return self._decide_core(state)
        except Exception:
            return self._safe_fallback(state)

    def _safe_fallback(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = []
        hubs = state.get("hubs", [])
        for d in state.get("drones", []):
            if d.get("crashed"):
                continue
            did = d["id"]
            if not hubs:
                actions.append({"type": "IDLE", "drone_id": did, "debug_label": "fb_idle"})
                continue
            nh = min(hubs, key=lambda h: distance(d["x"], d["y"], h["x"], h["y"]))
            if distance(d["x"], d["y"], nh["x"], nh["y"]) <= HUB_DOCK_RADIUS:
                if float(d["battery"]) < float(d["max_battery"]) - 1.0 and nh.get("power_status") != "OUTAGE":
                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": nh["id"], "debug_label": "fb_chg"})
                else:
                    actions.append({"type": "IDLE", "drone_id": did, "debug_label": "fb_dock"})
            else:
                actions.append({
                    "type": "MOVE", "drone_id": did,
                    "x": _clamp(float(nh["x"])), "y": _clamp(float(nh["y"])),
                    "debug_label": "fb_rtb",
                })
        return actions

    def _decide_core(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        self._update_telemetry(state)
        self._build_tick_cache(state)

        tick = int(state["tick"])
        is_endgame = tick >= self.max_ticks - 30
        wx = float(state["wind"]["vx"])
        wy = float(state["wind"]["vy"])
        storms = state.get("storms", [])
        active_nfzs = self._active_nfzs_only(state)

        hubs_by_id: Dict[str, Dict[str, Any]] = {h["id"]: h for h in state["hubs"]}
        drones: List[Dict[str, Any]] = state["drones"]
        orders_by_id: Dict[str, Dict[str, Any]] = {o["id"]: o for o in state["orders"]}
        available_orders: List[Dict[str, Any]] = [o for o in state["orders"] if o["status"] == "AVAILABLE"]

        est_total_val = max(self.seen_order_value_sum, 4800.0)
        if tick > 10 and tick < self.max_ticks - 20:
            est_total_val = max(est_total_val, self.seen_order_value_sum * (self.max_ticks / max(20.0, float(tick) + 15.0)))
        # Keep est_total_val grounded on seen orders (add gentle hidden buffer so recon maps stay calibrated)
        avg_ord_val = self.seen_order_value_sum / max(1, len(self.seen_order_ids)) if self.seen_order_ids else 140.0
        unscanned_hidden = sum(
            int(rz.get("hidden_order_count", 0))
            for zid, rz in self.initial_recon_zones.items()
            if zid not in self.scanned_recon_ids and tick <= int(rz["expire_tick"])
        )
        est_total_orders = max(len(self.seen_order_ids) + unscanned_hidden, 160)
        nfz_all = state.get("no_fly_zones", [])
        online_pads = sum(int(h["charge_pads"]) for h in hubs_by_id.values() if h.get("power_status") != "OUTAGE")
        alive_drones = sum(1 for d0 in drones if not d0["crashed"])
        pad_ratio_live = alive_drones / max(1.0, float(online_pads))
        lam_chg = max(0.35, min(0.85, 0.25 + 0.18 * pad_ratio_live))
        pad_slack_by_hub = {hid: int(h["charge_pads"]) for hid, h in hubs_by_id.items() if h.get("power_status") != "OUTAGE"}
        # Dynamic class-busy opportunity cost scaling + smooth endgame taper
        busy_frac_cls: Dict[str, float] = {}
        for cls_k in ("SCOUT", "RUNNER", "HEAVY"):
            grp = [d0 for d0 in drones if not d0["crashed"] and d0["drone_class"] == cls_k]
            if grp:
                busy_cnt = sum(
                    1 for d0 in grp
                    if d0["cargo"] or all(distance(d0["x"], d0["y"], h0["x"], h0["y"]) > HUB_DOCK_RADIUS for h0 in hubs_by_id.values())
                )
                busy_frac_cls[cls_k] = busy_cnt / len(grp)
            else:
                busy_frac_cls[cls_k] = 0.5
        end_opp_taper = max(0.45, min(1.0, (self.max_ticks - 1 - tick) / 35.0))
        self._class_opp_scale = {c_k: (0.55 + 0.45 * busy_frac_cls[c_k]) * end_opp_taper for c_k in busy_frac_cls}

        avail_by_hub: Dict[str, List[Dict[str, Any]]] = {hid: [] for hid in hubs_by_id}
        for o in available_orders:
            hid = o["hub_id"]
            if hid in avail_by_hub:
                avail_by_hub[hid].append(o)
        waiting_by_hub: Dict[str, int] = {hid: len(lst) for hid, lst in avail_by_hub.items()}

        # 30-tick Gantt charging pad reservation calendar per hub
        pad_calendar: Dict[str, List[int]] = {hid: [0] * 30 for hid in hubs_by_id}
        self._cur_pad_calendar = pad_calendar
        for d in drones:
            if d["crashed"]:
                continue
            pl = self.plans.get(d["id"])
            if pl and pl.get("mode") == "CHARGE" and pl.get("hub_id") in pad_calendar:
                th = hubs_by_id[pl["hub_id"]]
                d_to_h = max(0.0, distance(d["x"], d["y"], th["x"], th["y"]) - HUB_RIM)
                arr_off = math.ceil(d_to_h / max(15.0, float(d["max_speed"])))
                chg_dur = max(1, math.ceil(max(0.0, float(d["max_battery"]) - float(d["battery"])) / CHARGE_RATE_PER_TICK))
                self._reserve_pad_slots(pad_calendar, pl["hub_id"], arr_off, chg_dur)
            elif d.get("status") in ("CHARGING", "WAITING_PAD"):
                for hid_c, hc in hubs_by_id.items():
                    if distance(d["x"], d["y"], hc["x"], hc["y"]) <= HUB_DOCK_RADIUS:
                        chg_dur = max(1, math.ceil(max(0.0, float(d["max_battery"]) - float(d["battery"])) / CHARGE_RATE_PER_TICK))
                        self._reserve_pad_slots(pad_calendar, hid_c, 0, chg_dur)
                        break

        def docked_hub(drone: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            for h in hubs_by_id.values():
                if distance(drone["x"], drone["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS:
                    return h
            return None

        # Step 1: Plan Recon Assignments
        recon_by_drone = self._plan_recon(state, drones, hubs_by_id, wx, wy, storms)

        # Step 2: Same-tick UNLOAD tracking
        same_tick_unloaded_at_hub: Dict[str, List[Dict[str, Any]]] = {hid: [] for hid in hubs_by_id}

        # Step 3: Reserve orders from valid PICKUP plans (hysteresis)
        reserved_orders: Set[str] = set()
        for d in drones:
            if d["crashed"]:
                self.plans.pop(d["id"], None)
                continue
            did = d["id"]
            pl = self.plans.get(did)
            if pl and pl.get("mode") == "PICKUP":
                thid = pl.get("hub_id")
                oids = [
                    oid for oid in pl.get("order_ids", [])
                    if oid in orders_by_id
                    and orders_by_id[oid]["status"] == "AVAILABLE"
                    and orders_by_id[oid]["hub_id"] == thid
                    and tick + 2 <= int(orders_by_id[oid]["expire_tick"])
                ]
                max_age = 10 if (len(oids) >= 2 or any(orders_by_id[oid]["priority"] in ("CRITICAL", "URGENT") for oid in oids)) else 3
                if oids and (tick - int(pl.get("created_tick", 0)) <= max_age):
                    pl["order_ids"] = oids
                    for oid in oids:
                        reserved_orders.add(oid)
                else:
                    self.plans.pop(did, None)

        # Step 4: Global Regret-Aware Dispatch for free drones (docked + airborne ready drones)
        free_drones: List[Dict[str, Any]] = []
        for d in drones:
            if d["crashed"] or d["cargo"] or d["id"] in recon_by_drone:
                continue
            did = d["id"]
            dh = docked_hub(d)
            pl = self.plans.get(did)
            if pl and pl.get("mode") == "PICKUP" and (dh is None or dh["id"] != pl.get("hub_id")):
                continue
            if dh is None:
                nfzs_d = self._effective_nfzs_for_speed(state, float(d["max_speed"]))
                _, _, ex_ret_b = self._min_exact_return(
                    d["drone_class"], float(d["x"]), float(d["y"]), 0.0,
                    hubs_by_id, tick, state, storms, nfzs_d,
                )
                if float(d["battery"]) < ex_ret_b + 8.0:
                    continue
            free_drones.append(d)

        def build_candidates_for_drone(drone: Dict[str, Any], cur_reserved: Set[str]) -> List[Dict[str, Any]]:
            d_class = drone["drone_class"]
            max_p = float(drone["max_payload"])
            bat = float(drone["battery"])
            dh = docked_hub(drone)
            nfzs_d = self._effective_nfzs_for_speed(state, float(drone["max_speed"]))
            cands: List[Dict[str, Any]] = []

            for hid, h in hubs_by_id.items():
                h_orders = [
                    o for o in avail_by_hub[hid]
                    if o["id"] not in cur_reserved and float(o["weight"]) <= max_p + 1e-6
                ]
                if not h_orders:
                    continue

                if dh is not None and dh["id"] == hid:
                    to_hub_t, to_hub_b = 0, 0.0
                else:
                    to_hub_t, to_hub_b = self._estimate_leg(
                        d_class, drone["x"], drone["y"], h["x"], h["y"], 0.0,
                        wx, wy, storms, nfzs_d, stop_rim=HUB_RIM, conservative=True,
                    )
                    if bat < to_hub_b + 8.0:
                        continue

                scored_seeds: List[Tuple[float, Dict[str, Any]]] = []
                for o in h_orders:
                    d_ho = distance(h["x"], h["y"], o["x"], o["y"])
                    est_arr = tick + to_hub_t + 1 + max(1, math.ceil(max(0.0, d_ho - DELIVERY_RIM) / float(drone["max_speed"])))
                    if est_arr > int(o["expire_tick"]):
                        continue
                    mv = self._order_marginal_value(o, tick + to_hub_t, est_arr, est_total_val)
                    w = float(o["weight"])
                    scarcity = 1.0
                    if w > 7.5:
                        scarcity = 2.20
                    elif w > 4.0 and d_class == "RUNNER":
                        scarcity = 1.45
                    elif w <= 4.0 and d_class == "SCOUT" and (o.get("perishable") or o["priority"] == "CRITICAL"):
                        scarcity = 1.25
                    elif w <= 4.0 and d_class == "HEAVY":
                        scarcity = 0.65
                    elif w <= 7.5 and d_class == "HEAVY":
                        scarcity = 0.85
                    if o["priority"] == "CRITICAL" and est_arr <= int(o["deadline_tick"]):
                        slack_t = int(o["deadline_tick"]) - est_arr
                        if slack_t <= 14:
                            scarcity *= 1.32
                        else:
                            scarcity *= 1.15
                    scored_seeds.append((mv * scarcity / max(4.0, d_ho / float(drone["max_speed"]) + 2.0), o))

                if not scored_seeds:
                    continue
                scored_seeds.sort(key=lambda x: (-x[0], x[1]["id"]))
                top_seeds = [o for _, o in scored_seeds[:10]]

                can_charge_here = (dh is not None and dh["id"] == hid and h.get("power_status") != "OUTAGE")
                eval_bat = bat - to_hub_b
                cone = 1.65 if d_class == "HEAVY" else (1.40 if d_class == "RUNNER" else 1.05)
                pair_lim = 480.0 if d_class == "HEAVY" else (390.0 if d_class == "RUNNER" else 300.0)
                req_margin = 9.5 + max(0.0, (math.hypot(wx, wy) - 22.0) * 0.65)

                seen_sets: Set[Tuple[str, ...]] = set()
                for seed in top_seeds:
                    sx_h, sy_h = h["x"], h["y"]
                    seed_ang = math.atan2(seed["y"] - sy_h, seed["x"] - sx_h)
                    companions: List[Tuple[float, Dict[str, Any]]] = []
                    for _, o2 in scored_seeds:
                        if o2["id"] == seed["id"]:
                            continue
                        if float(seed["weight"]) + float(o2["weight"]) > max_p + 1e-6:
                            continue
                        ang2 = math.atan2(o2["y"] - sy_h, o2["x"] - sx_h)
                        ang_diff = abs((ang2 - seed_ang + math.pi) % (2.0 * math.pi) - math.pi)
                        d_pair = distance(seed["x"], seed["y"], o2["x"], o2["y"])
                        if ang_diff <= cone or d_pair <= pair_lim:
                            prio_bonus = -55.0 if o2["priority"] == "CRITICAL" else (-22.0 if o2["priority"] == "URGENT" else 0.0)
                            companions.append((d_pair + ang_diff * 95.0 + prio_bonus, o2))
                    companions.sort(key=lambda x: (x[0], x[1]["id"]))

                    # Multi-stop Open-VRP batch generator: k = 1..6 (HEAVY), 1..4 (RUNNER), 1..3 (SCOUT)
                    max_k = 6 if d_class == "HEAVY" else (4 if d_class == "RUNNER" else 3)
                    test_batches: List[List[Dict[str, Any]]] = [[seed]]
                    for _, o2 in companions[:6]:
                        test_batches.append([seed, o2])
                    cur_b = [seed]
                    cur_w = float(seed["weight"])
                    for _, o2 in companions:
                        if cur_w + float(o2["weight"]) <= max_p + 1e-6 and len(cur_b) < max_k:
                            cur_b = cur_b + [o2]
                            cur_w += float(o2["weight"])
                            if len(cur_b) >= 3:
                                test_batches.append(list(cur_b))
                    if len(companions) >= 3:
                        cur_b2 = [seed, companions[1][1]]
                        cur_w2 = float(seed["weight"]) + float(companions[1][1]["weight"])
                        for _, o3 in companions[2:]:
                            if cur_w2 + float(o3["weight"]) <= max_p + 1e-6 and len(cur_b2) < max_k:
                                cur_b2 = cur_b2 + [o3]
                                cur_w2 += float(o3["weight"])
                                test_batches.append(list(cur_b2))

                    for tb in test_batches:
                        key = tuple(sorted(o["id"] for o in tb))
                        if key in seen_sets:
                            continue
                        seen_sets.add(key)

                        ev = self._eval_delivery_sequence(
                            d_class, h["x"], h["y"], tick + to_hub_t + 1, eval_bat,
                            tb, tick + to_hub_t, hubs_by_id, wx, wy, storms, nfzs_d,
                            est_total_val, is_endgame, strict_reserve=True,
                            nfz_all=nfz_all, avail_by_hub=avail_by_hub,
                            pad_slack_by_hub=pad_slack_by_hub, lam_chg=lam_chg,
                            use_rate_mode=getattr(self, "_use_rate_mode", False),
                            est_total_orders=est_total_orders,
                        )
                        charge_ticks = 0
                        if ev is None and can_charge_here and bat < float(drone["max_battery"]) - 2.0:
                            ev_full = self._eval_delivery_sequence(
                                d_class, h["x"], h["y"], tick + 1, float(drone["max_battery"]),
                                tb, tick, hubs_by_id, wx, wy, storms, nfzs_d,
                                est_total_val, is_endgame, strict_reserve=True,
                                nfz_all=nfz_all, avail_by_hub=avail_by_hub,
                                pad_slack_by_hub=pad_slack_by_hub, lam_chg=lam_chg,
                                use_rate_mode=getattr(self, "_use_rate_mode", False),
                                est_total_orders=est_total_orders,
                            )
                            if ev_full is not None:
                                req_bat = min(float(drone["max_battery"]), ev_full["bat_used"] + req_margin)
                                if req_bat > bat:
                                    charge_ticks = math.ceil((req_bat - bat) / CHARGE_RATE_PER_TICK)
                                    ev = self._eval_delivery_sequence(
                                        d_class, h["x"], h["y"], tick + charge_ticks + 1,
                                        min(float(drone["max_battery"]), bat + charge_ticks * CHARGE_RATE_PER_TICK),
                                        tb, tick + charge_ticks, hubs_by_id, wx, wy, storms, nfzs_d,
                                        est_total_val, is_endgame, strict_reserve=True,
                                        nfz_all=nfz_all, avail_by_hub=avail_by_hub,
                                        pad_slack_by_hub=pad_slack_by_hub, lam_chg=lam_chg,
                                        use_rate_mode=getattr(self, "_use_rate_mode", False),
                                        est_total_orders=est_total_orders,
                                    )

                        if ev is None:
                            continue

                        heavy_cnt = sum(1 for o in tb if float(o["weight"]) > 7.5)
                        crit_ontime_cnt = sum(
                            1 for o in tb if o["priority"] == "CRITICAL" and ev["finish_tick"] - 1 <= int(o["deadline_tick"])
                        )
                        heavy_bonus = (1.0 + 0.45 * heavy_cnt) * (1.0 + 0.16 * crit_ontime_cnt)
                        if d_class == "HEAVY" and heavy_cnt == 0:
                            if all(float(o["weight"]) <= 4.0 for o in tb):
                                heavy_bonus *= 0.65
                            elif any(float(o0["weight"]) > 7.5 and o0["id"] not in cur_reserved for o0 in available_orders):
                                heavy_bonus *= 0.80

                        chg_w = 0.70 if len(tb) >= 2 else 1.25
                        tot_bat = ev["bat_used"] + to_hub_b
                        eff_ticks = ev["total_ticks"] + to_hub_t + charge_ticks * chg_w + 1
                        if getattr(self, "_use_rate_mode", False):
                            chg_term = 0.0 if is_endgame else (lam_chg * max(0.0, tot_bat) / CHARGE_RATE_PER_TICK)
                            score = (ev["points"] * heavy_bonus) / max(8.0, float(eff_ticks) + chg_term)
                            if score <= 0.0:
                                continue
                        else:
                            opp_rate = (0.175 if d_class == "SCOUT" else (0.155 if d_class == "RUNNER" else 0.128)) * self._class_opp_scale.get(d_class, 1.0)
                            score = (ev["points"] * heavy_bonus) - opp_rate * eff_ticks - 0.015 * tot_bat
                            if score <= 0.0:
                                continue
                        cands.append(
                            {
                                "hub_id": hid,
                                "order_ids": ev["order_ids"],
                                "score": score,
                                "points": ev["points"],
                                "charge_ticks": charge_ticks,
                                "req_bat": min(float(drone["max_battery"]), ev["bat_used"] + req_margin),
                            }
                        )

            # First-class bulk relay candidate for docked HEAVY/RUNNER drones
            if dh is not None and d_class in ("HEAVY", "RUNNER") and bat >= 0.55 * float(drone["max_battery"]):
                rly = self._find_relay_batch(
                    drone, dh["id"], avail_by_hub.get(dh["id"], []), cur_reserved,
                    state, hubs_by_id, wx, wy, storms, nfzs_d,
                )
                if rly is not None and len(rly["order_ids"]) >= 2:
                    est_rly_pts = 0.0
                    for oid_r in rly["order_ids"]:
                        o_r = orders_by_id.get(oid_r)
                        if o_r:
                            pw_r = PRIORITY_WEIGHTS.get(o_r["priority"], 1.0)
                            est_rly_pts += 0.35 * (450.0 + 250.0) * (float(o_r["base_reward"]) * pw_r / max(3500.0, est_total_val))
                    opp_r = 0.155 if d_class == "RUNNER" else 0.128
                    rly_sc = est_rly_pts - opp_r * (rly["shuttle_t"] + 2)
                    if rly_sc > 0.1:
                        cands.append(
                            {
                                "hub_id": dh["id"],
                                "order_ids": list(rly["order_ids"]),
                                "score": rly_sc,
                                "points": est_rly_pts,
                                "charge_ticks": 0,
                                "req_bat": rly["shuttle_b"] + 10.0,
                                "relay_target": rly["target_hub"],
                            }
                        )

            cands.sort(key=lambda c: (-c["score"], c["hub_id"], c["order_ids"][0]))
            return cands

        # Regret-2 iterative assignment across free drones
        unassigned = list(free_drones)
        drone_assignments: Dict[str, Dict[str, Any]] = {}
        for _ in range(len(unassigned)):
            best_pick: Optional[Tuple[float, float, str, Dict[str, Any]]] = None
            for d in unassigned:
                cands = build_candidates_for_drone(d, reserved_orders)
                if not cands:
                    continue
                top1 = cands[0]
                top2_score = cands[1]["score"] if len(cands) > 1 else 0.0
                regret = top1["score"] - top2_score
                prio = top1["score"] + 0.45 * regret
                if best_pick is None or (prio, top1["score"], d["id"]) > (best_pick[0], best_pick[1], best_pick[2]):
                    best_pick = (prio, top1["score"], d["id"], top1)

            if best_pick is None:
                break
            _, _, chosen_did, chosen_cand = best_pick
            drone_assignments[chosen_did] = chosen_cand
            if chosen_cand["charge_ticks"] <= (3 if len(chosen_cand["order_ids"]) >= 2 else 2):
                for oid in chosen_cand["order_ids"]:
                    reserved_orders.add(oid)
            unassigned = [d for d in unassigned if d["id"] != chosen_did]

        # Step 5: Generate per-drone actions in exact draft order (HEAVY -> RUNNER -> SCOUT)
        actions: List[Dict[str, Any]] = []
        claimed_loads: Set[str] = set()
        charge_reqs_at_hub: Dict[str, int] = {hid: 0 for hid in hubs_by_id}

        for d in drones:
            if d["crashed"]:
                continue
            did = d["id"]
            d_class = d["drone_class"]
            sx, sy = float(d["x"]), float(d["y"])
            bat = float(d["battery"])
            max_bat = float(d["max_battery"])
            pw = float(d["payload_weight"])
            dh = docked_hub(d)
            pl = self.plans.get(did)
            avoid_nfzs = self._effective_nfzs_for_speed(state, float(d["max_speed"]))

            def emit_shielded_move(tx: float, ty: float, sim_nx: float, sim_ny: float, sim_dr: float, lbl: str) -> None:
                # Never MOVE out of a hub if currently inside an ACTIVE NFZ (staying docked = 0 violations!)
                if dh is not None and in_nfz(sx, sy, active_nfzs):
                    if dh.get("power_status") != "OUTAGE" and bat < max_bat - 0.5:
                        self._reserve_pad_slots(pad_calendar, dh["id"], 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                        charge_reqs_at_hub[dh["id"]] += 1
                        actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": "nfz_shlt_chg"})
                    else:
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": "nfz_shlt_dock"})
                    return
                lands_at_hub = any(distance(sim_nx, sim_ny, h["x"], h["y"]) <= HUB_DOCK_RADIUS - 0.5 for h in hubs_by_id.values())
                # Strict battery shield: allow safe landing when bat > sim_dr + 1e-4; otherwise shield against crash!
                would_crash = (bat <= sim_dr + 0.002) if lands_at_hub else (bat <= sim_dr + 0.12)
                if would_crash:
                    if dh is not None:
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": "shld_dock"})
                        return
                    hov_dr = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm(sx, sy, storms) else 1.0)
                    if in_nfz(sx, sy, active_nfzs):
                        hov_dr += NFZ_EXTRA_DRAIN
                    if (tick >= self.max_ticks - 4 or bat <= sim_dr + 0.002) and bat > hov_dr + 0.05:
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": "shld_hov"})
                        return
                actions.append({"type": "MOVE", "drone_id": did, "x": tx, "y": ty, "debug_label": lbl})

            # ---- 0. DOCKED-IN-ACTIVE-NFZ SHELTER ----
            if dh is not None and in_nfz(sx, sy, active_nfzs):
                if dh.get("power_status") != "OUTAGE" and bat < max_bat - 0.5:
                    self._reserve_pad_slots(pad_calendar, dh["id"], 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                    charge_reqs_at_hub[dh["id"]] += 1
                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": "nfz_dock_chg"})
                else:
                    actions.append({"type": "IDLE", "drone_id": did, "debug_label": "nfz_dock_wait"})
                continue

            # ---- A. CARRYING CARGO ----
            if d["cargo"]:
                # 1. RELAY mode
                if pl and pl.get("mode") == "RELAY":
                    thid = pl.get("target_hub")
                    if dh is not None and dh["id"] == thid:
                        unload_ids = [oid for oid in d["cargo"] if oid in orders_by_id]
                        if unload_ids:
                            for oid in unload_ids:
                                o_copy = dict(orders_by_id[oid])
                                o_copy["hub_id"] = thid
                                o_copy["status"] = "AVAILABLE"
                                same_tick_unloaded_at_hub[thid].append(o_copy)
                            self.plans.pop(did, None)
                            actions.append({
                                "type": "UNLOAD", "drone_id": did, "hub_id": thid,
                                "order_ids": unload_ids, "debug_label": f"rly_unl_{len(unload_ids)}",
                            })
                            continue
                    th = hubs_by_id.get(thid)
                    if th is not None:
                        hpt = self._safe_hub_point(sx, sy, th, avoid_nfzs)
                        gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, th["x"], th["y"], HUB_RIM)
                        tx, ty, snx, sny, sdr = self._compute_safe_move(d, gx, gy, state, active_nfzs, avoid_nfzs, storms)
                        storms_next = self._storms_tl[1] if len(self._storms_tl) > 1 else storms
                        min_hid_r, _, ex_ret_r = self._min_exact_return(
                            d_class, snx, sny, pw, hubs_by_id, tick + 1, state, storms_next, avoid_nfzs
                        )
                        min_m_r = self._return_safety_margin(d_class, state, storms)
                        if bat - sdr < ex_ret_r + min_m_r:
                            _, ret_min_r = self._exact_return_rollout(
                                d_class, sx, sy, pw, hubs_by_id[min_hid_r], tick, state, storms, avoid_nfzs
                            )
                            if bat >= ret_min_r + 0.25:
                                cur_hid_r = min_hid_r
                            else:
                                cur_hid_r, _, _ = self._min_exact_return(
                                    d_class, sx, sy, pw, hubs_by_id, tick, state, storms, avoid_nfzs
                                )
                            if dh is not None and dh["id"] == cur_hid_r:
                                ch_r = hubs_by_id[cur_hid_r]
                                if ch_r.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                                    self._reserve_pad_slots(pad_calendar, cur_hid_r, 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                                    charge_reqs_at_hub[cur_hid_r] += 1
                                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": cur_hid_r, "debug_label": "rly_chg"})
                                else:
                                    actions.append({
                                        "type": "UNLOAD", "drone_id": did, "hub_id": cur_hid_r,
                                        "order_ids": list(d["cargo"]), "debug_label": "rly_unl_emg",
                                    })
                                continue
                            ch_r = hubs_by_id[cur_hid_r]
                            hpt_r = self._safe_hub_point(sx, sy, ch_r, avoid_nfzs)
                            gx_r, gy_r = hpt_r if hpt_r is not None else _point_to_rim(sx, sy, ch_r["x"], ch_r["y"], HUB_RIM)
                            tx, ty, snx, sny, sdr = self._compute_safe_move(
                                d, gx_r, gy_r, state, active_nfzs, avoid_nfzs, storms, allow_storm_if_better=False
                            )
                            emit_shielded_move(tx, ty, snx, sny, sdr, "rly_rtb")
                            continue
                        emit_shielded_move(tx, ty, snx, sny, sdr, f"rly_{thid}")
                        continue

                # 2. Deliver immediately if within DELIVERY_RADIUS
                deliverable_now: List[Dict[str, Any]] = []
                for oid in d["cargo"]:
                    o = orders_by_id.get(oid)
                    if o and distance(sx, sy, o["x"], o["y"]) <= DELIVERY_RADIUS:
                        if dh is None:
                            del_dr = 0.3 * (STORM_BATTERY_MULT if in_storm(sx, sy, storms) else 1.0)
                            if in_nfz(sx, sy, active_nfzs):
                                del_dr += NFZ_EXTRA_DRAIN
                            if bat <= del_dr + 0.08:
                                continue
                        deliverable_now.append(o)

                if deliverable_now:
                    best_o = min(
                        deliverable_now,
                        key=lambda o: (-PRIORITY_WEIGHTS.get(o["priority"], 1.0), o["deadline_tick"], o["id"]),
                    )
                    actions.append({
                        "type": "DELIVER", "drone_id": did, "order_id": best_o["id"],
                        "debug_label": f"del_{best_o['priority'][:4]}",
                    })
                    continue

                # 3. Docked at a hub with cargo
                if dh is not None:
                    dead_ids: List[str] = []
                    for oid in d["cargo"]:
                        o = orders_by_id.get(oid)
                        if o:
                            lt, _ = self._estimate_leg(
                                d_class, sx, sy, o["x"], o["y"], pw, wx, wy, storms, avoid_nfzs, stop_rim=DELIVERY_RIM
                            )
                            if tick + lt > int(o["expire_tick"]):
                                dead_ids.append(oid)
                                continue
                            # NFZ-blocked cargo unload: if ACTIVE NFZ covers dropoff for > 4 more ticks, unload now
                            long_act_nfzs = [
                                z for z in active_nfzs
                                if int(z.get("end_tick", 9999)) - tick > 4
                            ]
                            if long_act_nfzs and self._safe_delivery_point(sx, sy, o["x"], o["y"], long_act_nfzs) is None:
                                dead_ids.append(oid)
                    if dead_ids:
                        actions.append({
                            "type": "UNLOAD", "drone_id": did, "hub_id": dh["id"],
                            "order_ids": dead_ids, "debug_label": "unl_blk",
                        })
                        continue

                    cargo_objs = [orders_by_id[oid] for oid in d["cargo"] if oid in orders_by_id]
                    ev_now = self._eval_delivery_sequence(
                        d_class, sx, sy, tick, bat, cargo_objs, tick, hubs_by_id,
                        wx, wy, storms, avoid_nfzs, est_total_val, is_endgame, strict_reserve=True,
                    )
                    # Prevent 1-tick-out / 1-tick-back storm death-loop when hub is inside a storm!
                    hub_in_storm = in_storm(sx, sy, storms)
                    need_storm_buf = hub_in_storm and bat < min(max_bat - 1.0, (ev_now["bat_used"] + 22.0) if ev_now else max_bat)
                    if (ev_now is None or need_storm_buf) and dh.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                        self._reserve_pad_slots(pad_calendar, dh["id"], 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                        charge_reqs_at_hub[dh["id"]] += 1
                        actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": "chg_cargo"})
                        continue

                    # Opportunistic top-up if spare payload capacity and waiting compatible orders at this hub!
                    spare_w = float(d["max_payload"]) - pw
                    if spare_w >= 1.2 and len(cargo_objs) < 4 and ev_now is not None:
                        extras = [
                            o for o in avail_by_hub[dh["id"]]
                            if o["id"] not in reserved_orders and o["id"] not in claimed_loads
                            and float(o["weight"]) <= spare_w + 1e-6
                        ]
                        if extras:
                            first_c = cargo_objs[0]
                            extras.sort(key=lambda o: (distance(first_c["x"], first_c["y"], o["x"], o["y"]), o["id"]))
                            add_ids: List[str] = []
                            cur_objs = list(cargo_objs)
                            cur_metric = ev_now["metric"]
                            for ex_o in extras[:8]:
                                if spare_w >= float(ex_o["weight"]) - 1e-6 and len(cur_objs) < 4:
                                    ev_try = self._eval_delivery_sequence(
                                        d_class, sx, sy, tick + 1, bat, cur_objs + [ex_o], tick,
                                        hubs_by_id, wx, wy, storms, avoid_nfzs, est_total_val, is_endgame, strict_reserve=True,
                                    )
                                    if ev_try is not None and ev_try["metric"] > cur_metric + 0.05:
                                        cur_objs.append(ex_o)
                                        add_ids.append(ex_o["id"])
                                        spare_w -= float(ex_o["weight"])
                                        cur_metric = ev_try["metric"]
                            if add_ids:
                                for oid in add_ids:
                                    claimed_loads.add(oid)
                                    reserved_orders.add(oid)
                                actions.append({
                                    "type": "LOAD", "drone_id": did, "hub_id": dh["id"],
                                    "order_ids": add_ids, "debug_label": f"top_ld_{len(add_ids)}",
                                })
                                continue

                # 4. Optimize remaining cargo delivery order & check exact-rollout RTB
                cargo_objs = [orders_by_id[oid] for oid in d["cargo"] if oid in orders_by_id]
                ev_cargo = self._eval_delivery_sequence(
                    d_class, sx, sy, tick, bat, cargo_objs, tick, hubs_by_id,
                    wx, wy, storms, avoid_nfzs, est_total_val, is_endgame, strict_reserve=False,
                )

                if ev_cargo is None:
                    best_single_o: Optional[Dict[str, Any]] = None
                    best_single_m = -1e18
                    for o in cargo_objs:
                        ev1 = self._eval_delivery_sequence(
                            d_class, sx, sy, tick, bat, [o], tick, hubs_by_id,
                            wx, wy, storms, avoid_nfzs, est_total_val, is_endgame, strict_reserve=False,
                        )
                        if ev1 is not None and ev1["metric"] > best_single_m:
                            best_single_m = ev1["metric"]
                            best_single_o = o
                    if best_single_o is not None:
                        target_o = best_single_o
                        next_o = None
                    else:
                        rem_end = max(0, self.max_ticks - 1 - tick)
                        hov_dr = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm(sx, sy, storms) else 1.0)
                        if dh is None and rem_end <= 22 and bat > hov_dr * (rem_end + 1) + 0.8 and not in_nfz(sx, sy, active_nfzs):
                            _, _, ex_ret_now = self._min_exact_return(d_class, sx, sy, pw, hubs_by_id, tick, state, storms, avoid_nfzs)
                            if bat < ex_ret_now + 3.0 or rem_end <= 6:
                                actions.append({"type": "IDLE", "drone_id": did, "debug_label": "end_hov"})
                                continue
                        ch_hid, _, _ = self._min_exact_return(d_class, sx, sy, pw, hubs_by_id, tick, state, storms, avoid_nfzs)
                        ch = hubs_by_id[ch_hid]
                        if dh is not None and dh["id"] == ch_hid:
                            if ch.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                                self._reserve_pad_slots(pad_calendar, ch_hid, 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                                charge_reqs_at_hub[ch_hid] += 1
                                actions.append({"type": "CHARGE", "drone_id": did, "hub_id": ch_hid, "debug_label": "emg_chg"})
                            else:
                                actions.append({
                                    "type": "UNLOAD", "drone_id": did, "hub_id": ch_hid,
                                    "order_ids": list(d["cargo"]), "debug_label": "emg_unl",
                                })
                        else:
                            hpt = self._safe_hub_point(sx, sy, ch, avoid_nfzs)
                            gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, ch["x"], ch["y"], HUB_RIM)
                            tx, ty, snx, sny, sdr = self._compute_safe_move(
                                d, gx, gy, state, active_nfzs, avoid_nfzs, storms, allow_storm_if_better=False
                            )
                            emit_shielded_move(tx, ty, snx, sny, sdr, "emg_rtb")
                        continue
                else:
                    seq_ids = ev_cargo["order_ids"]
                    target_o = orders_by_id[seq_ids[0]]
                    next_o = orders_by_id[seq_ids[1]] if len(seq_ids) > 1 else None

                nx_hint = next_o["x"] if next_o else None
                ny_hint = next_o["y"] if next_o else None
                safe_pt = self._safe_delivery_point(
                    sx, sy, target_o["x"], target_o["y"], avoid_nfzs, nx_hint, ny_hint,
                    hubs_by_id=hubs_by_id, max_speed=float(d["max_speed"]), storms=storms,
                )
                if safe_pt is None and next_o is not None:
                    alt_pt = self._safe_delivery_point(
                        sx, sy, next_o["x"], next_o["y"], avoid_nfzs,
                        hubs_by_id=hubs_by_id, max_speed=float(d["max_speed"]), storms=storms,
                    )
                    if alt_pt is not None:
                        safe_pt = alt_pt
                        target_o = next_o
                if safe_pt is None:
                    nh_id, _, _ = self._min_exact_return(d_class, sx, sy, pw, hubs_by_id, tick, state, storms, avoid_nfzs)
                    nh = hubs_by_id[nh_id]
                    if dh is not None and dh["id"] == nh_id:
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": "nfz_hold_dock"})
                        continue
                    hpt = self._safe_hub_point(sx, sy, nh, avoid_nfzs)
                    gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, nh["x"], nh["y"], HUB_RIM)
                    tx, ty, snx, sny, sdr = self._compute_safe_move(d, gx, gy, state, active_nfzs, avoid_nfzs, storms)
                    emit_shielded_move(tx, ty, snx, sny, sdr, "nfz_hold")
                    continue

                # En-route loaded recon interception: if assigned an active unscanned zone within safe bend
                if did in recon_by_drone and d_class in ("SCOUT", "RUNNER"):
                    rz_en = recon_by_drone[did]
                    if tick + 1 >= int(rz_en["active_tick"]) and distance(sx, sy, rz_en["x"], rz_en["y"]) > float(d["sensor_radius"]) - 2.0:
                        rem_dl = int(target_o["deadline_tick"]) - tick
                        d_to_o = distance(sx, sy, target_o["x"], target_o["y"])
                        eta_o = math.ceil(max(0.0, d_to_o - DELIVERY_RIM) / max(15.0, float(d["max_speed"])))
                        if rem_dl >= eta_o + 4:
                            rim_en = max(10.0, float(d["sensor_radius"]) - 3.0)
                            safe_pt = _point_to_rim(sx, sy, rz_en["x"], rz_en["y"], rim_en)

                tx, ty, sim_nx, sim_ny, sim_dr = self._compute_safe_move(
                    d, safe_pt[0], safe_pt[1], state, active_nfzs, avoid_nfzs, storms
                )

                # EXACT DIGITAL-TWIN RETURN CHECK FROM NEXT POSITION!
                storms_next = self._storms_tl[1] if len(self._storms_tl) > 1 else storms
                min_hid, _, exact_ret_b = self._min_exact_return(
                    d_class, sim_nx, sim_ny, pw, hubs_by_id, tick + 1, state, storms_next, avoid_nfzs
                )
                rem_after = max(0, self.max_ticks - 2 - tick)
                endgame_ok = (
                    is_endgame
                    and rem_after <= 24
                    and tick >= self.max_ticks - 34
                    and self._exact_endgame_hover_safe(d_class, sim_nx, sim_ny, tick + 1, bat - sim_dr, active_nfzs, state)
                )
                min_margin = self._return_safety_margin(d_class, state, storms)
                if bat - sim_dr < exact_ret_b + min_margin and not endgame_ok:
                    # Immediate RTB: use min_hid only if safely reachable from CURRENT (sx, sy); else exact min-drain hub from (sx, sy)!
                    _, ret_min_b = self._exact_return_rollout(
                        d_class, sx, sy, pw, hubs_by_id[min_hid], tick, state, storms, avoid_nfzs
                    )
                    if bat >= ret_min_b + 0.25:
                        cur_ret_hid = min_hid
                    else:
                        cur_ret_hid, _, _ = self._min_exact_return(
                            d_class, sx, sy, pw, hubs_by_id, tick, state, storms, avoid_nfzs
                        )
                    ch = hubs_by_id[cur_ret_hid]
                    if dh is not None and dh["id"] == cur_ret_hid:
                        if ch.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                            self._reserve_pad_slots(pad_calendar, cur_ret_hid, 0, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                            charge_reqs_at_hub[cur_ret_hid] += 1
                            actions.append({"type": "CHARGE", "drone_id": did, "hub_id": cur_ret_hid, "debug_label": "safe_chg"})
                        else:
                            actions.append({
                                "type": "UNLOAD", "drone_id": did, "hub_id": cur_ret_hid,
                                "order_ids": list(d["cargo"]), "debug_label": "safe_unl",
                            })
                        continue
                    hpt = self._safe_hub_point(sx, sy, ch, avoid_nfzs)
                    gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, ch["x"], ch["y"], HUB_RIM)
                    tx, ty, snx, sny, sdr = self._compute_safe_move(
                        d, gx, gy, state, active_nfzs, avoid_nfzs, storms, allow_storm_if_better=False
                    )
                    emit_shielded_move(tx, ty, snx, sny, sdr, "safe_rtb")
                    continue

                emit_shielded_move(tx, ty, sim_nx, sim_ny, sim_dr, f"to_{target_o['id']}")
                continue

            # ---- B. RECON ASSIGNMENT (no cargo) ----
            if did in recon_by_drone:
                rz = recon_by_drone[did]
                rim = max(10.0, float(d["sensor_radius"]) - 3.0)
                gx, gy = _point_to_rim(sx, sy, rz["x"], rz["y"], rim)
                if distance(sx, sy, rz["x"], rz["y"]) <= rim + 1.0 and tick < int(rz["active_tick"]):
                    if dh is not None:
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": f"rec_wait_{rz['id']}"})
                        continue
                tx, ty, sim_nx, sim_ny, sim_dr = self._compute_safe_move(
                    d, gx, gy, state, active_nfzs, avoid_nfzs, storms
                )
                storms_next = self._storms_tl[1] if len(self._storms_tl) > 1 else storms
                _, _, exact_ret_b = self._min_exact_return(
                    d_class, sim_nx, sim_ny, 0.0, hubs_by_id, tick + 1, state, storms_next, avoid_nfzs
                )
                if bat - sim_dr >= exact_ret_b + self._return_safety_margin(d_class, state, storms):
                    emit_shielded_move(tx, ty, sim_nx, sim_ny, sim_dr, f"rec_{rz['id']}")
                    continue

            # ---- C. SAME-TICK RELAY RECEIVER CHECK ----
            if dh is not None and same_tick_unloaded_at_hub[dh["id"]]:
                fresh_relayed = [
                    o for o in same_tick_unloaded_at_hub[dh["id"]]
                    if o["id"] not in claimed_loads and float(o["weight"]) <= float(d["max_payload"]) + 1e-6
                ]
                if fresh_relayed:
                    fresh_relayed.sort(key=lambda o: (-PRIORITY_WEIGHTS.get(o["priority"], 1.0), o["deadline_tick"], o["id"]))
                    take: List[Dict[str, Any]] = []
                    w_acc = 0.0
                    for o in fresh_relayed:
                        if w_acc + float(o["weight"]) <= float(d["max_payload"]) + 1e-6:
                            take.append(o)
                            w_acc += float(o["weight"])
                            if len(take) >= 3:
                                break
                    ev_r = self._eval_delivery_sequence(
                        d_class, dh["x"], dh["y"], tick + 1, bat, take, tick,
                        hubs_by_id, wx, wy, storms, avoid_nfzs, est_total_val, is_endgame, strict_reserve=True,
                    )
                    if ev_r is not None:
                        for oid in ev_r["order_ids"]:
                            claimed_loads.add(oid)
                        self.plans[did] = {"mode": "DELIVER", "order_ids": ev_r["order_ids"], "created_tick": tick}
                        actions.append({
                            "type": "LOAD", "drone_id": did, "hub_id": dh["id"],
                            "order_ids": ev_r["order_ids"], "debug_label": "rly_load",
                        })
                        continue

            # ---- D. DISPATCHED ASSIGNMENT OR EXISTING PICKUP PLAN ----
            assigned = drone_assignments.get(did)
            if assigned is not None:
                if assigned.get("relay_target") and dh is not None and dh["id"] == assigned["hub_id"]:
                    load_ids_r = [
                        oid for oid in assigned["order_ids"]
                        if oid not in claimed_loads and oid in orders_by_id and orders_by_id[oid]["status"] == "AVAILABLE"
                    ]
                    if len(load_ids_r) >= 2:
                        for oid in load_ids_r:
                            claimed_loads.add(oid)
                            reserved_orders.add(oid)
                        self.plans[did] = {
                            "mode": "RELAY",
                            "target_hub": assigned["relay_target"],
                            "order_ids": load_ids_r,
                            "created_tick": tick,
                        }
                        actions.append({
                            "type": "LOAD", "drone_id": did, "hub_id": dh["id"],
                            "order_ids": load_ids_r, "debug_label": f"rly_ld_{assigned['relay_target']}",
                        })
                        continue
                if assigned["charge_ticks"] > 2 and dh is not None and dh["id"] == assigned["hub_id"]:
                    if dh.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                        self._reserve_pad_slots(pad_calendar, dh["id"], 0, assigned["charge_ticks"])
                        charge_reqs_at_hub[dh["id"]] += 1
                        actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": "splash_chg"})
                        continue
                self.plans[did] = {
                    "mode": "PICKUP",
                    "hub_id": assigned["hub_id"],
                    "order_ids": list(assigned["order_ids"]),
                    "req_bat": assigned["req_bat"],
                    "charge_ticks": assigned["charge_ticks"],
                    "created_tick": tick,
                }
                pl = self.plans[did]

            if pl and pl.get("mode") == "PICKUP":
                thid = pl["hub_id"]
                th = hubs_by_id[thid]
                if dh is not None and dh["id"] == thid:
                    req_b = float(pl.get("req_bat", 0.0))
                    if in_storm(sx, sy, storms):
                        req_b = min(max_bat - 1.0, max(req_b + 16.0, 0.78 * max_bat))
                    if bat < req_b - 0.5 and th.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                        need_t = max(1, math.ceil((req_b - bat) / CHARGE_RATE_PER_TICK))
                        self._reserve_pad_slots(pad_calendar, thid, 0, need_t)
                        charge_reqs_at_hub[thid] += 1
                        actions.append({"type": "CHARGE", "drone_id": did, "hub_id": thid, "debug_label": "splash_chg"})
                        continue
                    load_ids: List[str] = []
                    w_acc = 0.0
                    for oid in pl["order_ids"]:
                        o = orders_by_id.get(oid)
                        if (
                            o is not None
                            and o["status"] == "AVAILABLE"
                            and o["hub_id"] == thid
                            and oid not in claimed_loads
                            and w_acc + float(o["weight"]) <= float(d["max_payload"]) + 1e-6
                        ):
                            load_ids.append(oid)
                            w_acc += float(o["weight"])
                    if load_ids:
                        # Exact digital-twin pre-departure gate: verify tour + return rollout before LOAD
                        load_objs = [orders_by_id[oid] for oid in load_ids]
                        ok_ex, exact_req = self._verify_tour_exact_rollout(
                            d_class, sx, sy, bat, load_objs, tick + 1, hubs_by_id, state, avoid_nfzs
                        )
                        if not ok_ex:
                            # Try trimming tail stop(s) for instant splash-and-go
                            trimmed = list(load_ids)
                            while len(trimmed) >= 2 and not ok_ex:
                                trimmed.pop()
                                ok_ex, exact_req = self._verify_tour_exact_rollout(
                                    d_class, sx, sy, bat, [orders_by_id[oid] for oid in trimmed],
                                    tick + 1, hubs_by_id, state, avoid_nfzs,
                                )
                            if ok_ex:
                                load_ids = trimmed
                            elif th.get("power_status") != "OUTAGE" and bat < max_bat - 1.0:
                                need_t = max(1, math.ceil((min(max_bat, exact_req) - bat) / CHARGE_RATE_PER_TICK))
                                self._reserve_pad_slots(pad_calendar, thid, 0, need_t)
                                charge_reqs_at_hub[thid] += 1
                                actions.append({"type": "CHARGE", "drone_id": did, "hub_id": thid, "debug_label": "gate_chg"})
                                continue
                            else:
                                self.plans.pop(did, None)
                                load_ids = []
                        if load_ids:
                            for oid in load_ids:
                                claimed_loads.add(oid)
                            self.plans[did] = {"mode": "DELIVER", "order_ids": load_ids, "created_tick": tick}
                            actions.append({
                                "type": "LOAD", "drone_id": did, "hub_id": thid,
                                "order_ids": load_ids, "debug_label": f"ld_{len(load_ids)}",
                            })
                            continue
                    else:
                        self.plans.pop(did, None)
                else:
                    hpt = self._safe_hub_point(sx, sy, th, avoid_nfzs)
                    if hpt is not None:
                        gx, gy = hpt
                        tx, ty, sim_nx, sim_ny, sim_dr = self._compute_safe_move(
                            d, gx, gy, state, active_nfzs, avoid_nfzs, storms
                        )
                        storms_next = self._storms_tl[1] if len(self._storms_tl) > 1 else storms
                        _, _, exact_ret_b = self._min_exact_return(
                            d_class, sim_nx, sim_ny, 0.0, hubs_by_id, tick + 1, state, storms_next, avoid_nfzs
                        )
                        if bat - sim_dr >= exact_ret_b + self._return_safety_margin(d_class, state, storms):
                            emit_shielded_move(tx, ty, sim_nx, sim_ny, sim_dr, f"pk_{thid}")
                            continue
                    else:
                        self.plans.pop(did, None)

            # ---- E. RELAY SHUTTLE OPPORTUNITY ----
            if dh is not None and bat >= 0.58 * max_bat:
                rly = self._find_relay_batch(
                    d, dh["id"], avail_by_hub[dh["id"]], reserved_orders | claimed_loads,
                    state, hubs_by_id, wx, wy, storms, avoid_nfzs,
                )
                if rly is not None:
                    load_ids = [
                        oid for oid in rly["order_ids"]
                        if oid not in claimed_loads and orders_by_id[oid]["status"] == "AVAILABLE"
                    ]
                    if len(load_ids) >= 2:
                        for oid in load_ids:
                            claimed_loads.add(oid)
                            reserved_orders.add(oid)
                        self.plans[did] = {
                            "mode": "RELAY",
                            "target_hub": rly["target_hub"],
                            "order_ids": load_ids,
                            "created_tick": tick,
                        }
                        actions.append({
                            "type": "LOAD", "drone_id": did, "hub_id": dh["id"],
                            "order_ids": load_ids, "debug_label": f"rly_ld_{rly['target_hub']}",
                        })
                        continue

            # ---- F. CHARGING, BLACKOUT PRE-CHARGE, AND IDLE REPOSITIONING ----
            if dh is not None:
                pads_here = max(1, int(dh["charge_pads"]))
                congested_here = charge_reqs_at_hub[dh["id"]] >= pads_here
                rem_ticks_f = max(0, self.max_ticks - 1 - tick)
                base_dr_f = float(DRONE_SPECS[d_class]["base_drain"])
                endgame_bat_cap = min(max_bat - 0.5, rem_ticks_f * (base_dr_f + 1.8) + 6.0) if rem_ticks_f <= 40 else (max_bat - 0.5)
                is_warn_blk = (dh.get("power_status") == "WARNING" and (dh.get("blackout_in") is None or int(dh["blackout_in"]) <= 12))
                target_top = (max_bat - 0.5) if is_warn_blk else endgame_bat_cap
                need_top_charge = (
                    dh.get("power_status") != "OUTAGE"
                    and bat < target_top
                    and (not congested_here or is_warn_blk or bat < 0.72 * max_bat)
                )
                if need_top_charge:
                    self._reserve_pad_slots(pad_calendar, dh["id"], 0, max(1, math.ceil((target_top - bat) / CHARGE_RATE_PER_TICK)))
                    charge_reqs_at_hub[dh["id"]] += 1
                    lbl = "pre_blk" if dh.get("power_status") == "WARNING" else "chg_top"
                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": lbl})
                    continue
                if dh.get("power_status") == "OUTAGE" and bat < 0.62 * max_bat:
                    alt_hid = self._choose_charge_hub(d, hubs_by_id, pad_calendar, avail_by_hub, state, storms, avoid_nfzs, tick)
                    if alt_hid != dh["id"] and hubs_by_id[alt_hid].get("power_status") != "OUTAGE":
                        ah = hubs_by_id[alt_hid]
                        lt_a, lb = self._exact_return_rollout(d_class, sx, sy, 0.0, ah, tick, state, storms, avoid_nfzs)
                        hpt = self._safe_hub_point(sx, sy, ah, avoid_nfzs)
                        if bat >= lb + self._return_safety_margin(d_class, state, storms) + 2.0 and hpt is not None:
                            gx, gy = hpt
                            tx, ty, snx, sny, sdr = self._compute_safe_move(d, gx, gy, state, active_nfzs, avoid_nfzs, storms)
                            self.plans[did] = {"mode": "CHARGE", "hub_id": alt_hid, "created_tick": tick}
                            self._reserve_pad_slots(pad_calendar, alt_hid, lt_a, max(1, math.ceil((max_bat - max(0.0, bat - lb)) / CHARGE_RATE_PER_TICK)))
                            emit_shielded_move(tx, ty, snx, sny, sdr, f"div_{alt_hid}")
                            continue
                # Proactive Repositioning: if well-charged and idle here, fly to a busy hub with compatible orders!
                if bat >= 0.72 * max_bat and tick < self.max_ticks - 18:
                    best_repo_hid: Optional[str] = None
                    best_repo_score = 0.0
                    for hid2, h2 in hubs_by_id.items():
                        if hid2 == dh["id"]:
                            continue
                        if avoid_nfzs and self._safe_hub_point(sx, sy, h2, avoid_nfzs) is None:
                            continue
                        compat_cnt = sum(
                            1 for o in avail_by_hub[hid2]
                            if o["id"] not in reserved_orders and o["id"] not in claimed_loads
                            and float(o["weight"]) <= float(d["max_payload"]) + 1e-6
                        )
                        if compat_cnt <= 0:
                            continue
                        lt2, lb2 = self._exact_return_rollout(d_class, sx, sy, 0.0, h2, tick, state, storms, avoid_nfzs)
                        if bat < lb2 + self._return_safety_margin(d_class, state, storms) + 8.0:
                            continue
                        rscore = compat_cnt * 12.0 - lt2 * 1.1
                        if rscore > best_repo_score:
                            best_repo_score = rscore
                            best_repo_hid = hid2
                    if best_repo_hid is not None:
                        rh = hubs_by_id[best_repo_hid]
                        hpt = self._safe_hub_point(sx, sy, rh, avoid_nfzs)
                        gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, rh["x"], rh["y"], HUB_RIM)
                        tx, ty, snx, sny, sdr = self._compute_safe_move(d, gx, gy, state, active_nfzs, avoid_nfzs, storms)
                        emit_shielded_move(tx, ty, snx, sny, sdr, f"repo_{best_repo_hid}")
                        continue
                actions.append({"type": "IDLE", "drone_id": did, "debug_label": "dock_wait"})
            else:
                # Endgame survival check: if RTB cannot make it before crash, hover safely!
                rem_end = max(0, self.max_ticks - 1 - tick)
                if rem_end <= 16:
                    _, _, ex_ret_b = self._min_exact_return(d_class, sx, sy, 0.0, hubs_by_id, tick, state, storms, avoid_nfzs)
                    hov_dr = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm(sx, sy, storms) else 1.0)
                    if bat < ex_ret_b + 2.5 and bat > hov_dr * (rem_end + 1) + 0.5 and not in_nfz(sx, sy, active_nfzs):
                        actions.append({"type": "IDLE", "drone_id": did, "debug_label": "end_hov"})
                        continue
                ch_hid = self._choose_charge_hub(d, hubs_by_id, pad_calendar, avail_by_hub, state, storms, avoid_nfzs, tick)
                ch = hubs_by_id[ch_hid]
                hpt = self._safe_hub_point(sx, sy, ch, avoid_nfzs)
                gx, gy = hpt if hpt is not None else _point_to_rim(sx, sy, ch["x"], ch["y"], HUB_RIM)
                tx, ty, snx, sny, sdr = self._compute_safe_move(
                    d, gx, gy, state, active_nfzs, avoid_nfzs, storms, allow_storm_if_better=(bat > 45.0)
                )
                self.plans[did] = {"mode": "CHARGE", "hub_id": ch["id"], "created_tick": tick}
                d_to_ch = max(0.0, distance(sx, sy, ch["x"], ch["y"]) - HUB_RIM)
                arr_off = math.ceil(d_to_ch / max(15.0, float(d["max_speed"])))
                self._reserve_pad_slots(pad_calendar, ch["id"], arr_off, max(1, math.ceil((max_bat - bat) / CHARGE_RATE_PER_TICK)))
                emit_shielded_move(tx, ty, snx, sny, sdr, f"rtb_{ch['id']}")

        # Step 6: Deterministic Engine Pad-Tiebreak Auction — rescue drones that would waste tick in WAITING_PAD!
        drones_by_id_map = {d["id"]: d for d in drones}
        act_idx_by_did = {a["drone_id"]: i for i, a in enumerate(actions)}
        chg_by_hub: Dict[str, List[Tuple[float, str]]] = {}
        for a in actions:
            if a.get("type") == "CHARGE":
                dd = drones_by_id_map.get(a["drone_id"])
                if dd is not None:
                    hid_c = a["hub_id"]
                    chg_by_hub.setdefault(hid_c, []).append((float(dd["battery"]) / max(1.0, float(dd["max_battery"])), dd["id"]))

        for hid_c, reqs in chg_by_hub.items():
            h_obj = hubs_by_id.get(hid_c)
            if not h_obj:
                continue
            pads_c = max(1, int(h_obj["charge_pads"]))
            if len(reqs) <= pads_c:
                continue
            reqs.sort(key=lambda x: (x[0], x[1]))
            # Drones at index >= pads_c will NOT get a pad this tick -> rescue them!
            for _, loser_did in reqs[pads_c:]:
                dd = drones_by_id_map[loser_did]
                if dd["cargo"]:
                    continue
                idx_a = act_idx_by_did.get(loser_did)
                if idx_a is None:
                    continue
                l_cls = dd["drone_class"]
                l_bat = float(dd["battery"])
                l_sx, l_sy = float(dd["x"]), float(dd["y"])
                l_avoid = self._effective_nfzs_for_speed(state, float(dd["max_speed"]))
                # Option 1: immediate feasible delivery batch at this hub using current battery
                rescued = False
                if l_bat >= 26.0:
                    hub_compat = [
                        o for o in avail_by_hub.get(hid_c, [])
                        if o["id"] not in claimed_loads
                        and o["id"] not in reserved_orders
                        and float(o["weight"]) <= float(dd["max_payload"]) + 1e-6
                        and tick + 2 <= int(o["expire_tick"])
                    ]
                    hub_compat.sort(key=lambda o: (-PRIORITY_WEIGHTS.get(o["priority"], 1.0), int(o["deadline_tick"]), o["id"]))
                    for cand_o in hub_compat[:6]:
                        ok_ex, _ = self._verify_tour_exact_rollout(
                            l_cls, l_sx, l_sy, l_bat, [cand_o], tick + 1, hubs_by_id, state, l_avoid
                        )
                        if ok_ex:
                            claimed_loads.add(cand_o["id"])
                            self.plans[loser_did] = {"mode": "DELIVER", "order_ids": [cand_o["id"]], "created_tick": tick}
                            actions[idx_a] = {
                                "type": "LOAD", "drone_id": loser_did, "hub_id": hid_c,
                                "order_ids": [cand_o["id"]], "debug_label": "pad_ld",
                            }
                            rescued = True
                            break
                if rescued:
                    continue
                # Option 2: relocate to an ONLINE hub with spare pads or waiting orders
                if l_bat >= 38.0 and tick < self.max_ticks - 22:
                    best_alt: Optional[Tuple[float, str]] = None
                    for hid2, h2 in hubs_by_id.items():
                        if hid2 == hid_c or h2.get("power_status") == "OUTAGE":
                            continue
                        if l_avoid and self._safe_hub_point(l_sx, l_sy, h2, l_avoid) is None:
                            continue
                        alt_q = len(chg_by_hub.get(hid2, []))
                        spare_p = int(h2["charge_pads"]) - alt_q
                        wait_o = sum(
                            1 for o in avail_by_hub.get(hid2, [])
                            if o["id"] not in claimed_loads and o["id"] not in reserved_orders
                            and float(o["weight"]) <= float(dd["max_payload"]) + 1e-6
                        )
                        if spare_p <= 0 and wait_o <= 0:
                            continue
                        lt2, lb2 = self._exact_return_rollout(l_cls, l_sx, l_sy, 0.0, h2, tick, state, storms, l_avoid)
                        if l_bat < lb2 + self._return_safety_margin(l_cls, state, storms) + 6.0:
                            continue
                        sc2 = spare_p * 18.0 + min(wait_o, 6) * 6.0 - lt2 * 1.4
                        if sc2 > 2.0 and (best_alt is None or sc2 > best_alt[0]):
                            best_alt = (sc2, hid2)
                    if best_alt is not None:
                        ah = hubs_by_id[best_alt[1]]
                        hpt_a = self._safe_hub_point(l_sx, l_sy, ah, l_avoid)
                        gx_a, gy_a = hpt_a if hpt_a is not None else _point_to_rim(l_sx, l_sy, ah["x"], ah["y"], HUB_RIM)
                        tx_a, ty_a, snx_a, sny_a, sdr_a = self._compute_safe_move(dd, gx_a, gy_a, state, active_nfzs, l_avoid, storms)
                        if l_bat > sdr_a + 0.15:
                            actions[idx_a] = {"type": "MOVE", "drone_id": loser_did, "x": tx_a, "y": ty_a, "debug_label": f"pad_mv_{best_alt[1]}"}
                            rescued = True
                if not rescued:
                    # Stay IDLE (0 drain, doesn't pollute pad queue)
                    actions[idx_a] = {"type": "IDLE", "drone_id": loser_did, "debug_label": "pad_idle"}

        return self._sanitize_actions(actions, state)

    def _sanitize_actions(self, actions: List[Dict[str, Any]], state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Final zero-invalid-action sanitizer."""
        drones_by_id = {d["id"]: d for d in state["drones"]}
        hubs_by_id = {h["id"]: h for h in state["hubs"]}
        orders_by_id = {o["id"]: o for o in state["orders"]}
        seen: Set[str] = set()
        clean: List[Dict[str, Any]] = []

        for act in actions:
            did = act.get("drone_id")
            if not did or did in seen or did not in drones_by_id or drones_by_id[did]["crashed"]:
                continue
            atype = act.get("type")
            if atype == "MOVE":
                x = _clamp(float(act["x"]))
                y = _clamp(float(act["y"]))
                if not math.isfinite(x) or not math.isfinite(y):
                    x, y = _clamp(float(drones_by_id[did]["x"])), _clamp(float(drones_by_id[did]["y"]))
                clean.append({
                    "type": "MOVE", "drone_id": did, "x": x, "y": y,
                    "debug_label": act.get("debug_label"),
                })
                seen.add(did)
            elif atype == "DELIVER":
                oid = act.get("order_id")
                d = drones_by_id[did]
                o = orders_by_id.get(oid)
                if o and oid in d["cargo"] and distance(d["x"], d["y"], o["x"], o["y"]) <= DELIVERY_RADIUS:
                    clean.append({
                        "type": "DELIVER", "drone_id": did, "order_id": oid,
                        "debug_label": act.get("debug_label"),
                    })
                    seen.add(did)
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_idle"})
                    seen.add(did)
            elif atype in ("LOAD", "UNLOAD"):
                hid = act.get("hub_id")
                oids = act.get("order_ids", [])
                d = drones_by_id[did]
                h = hubs_by_id.get(hid)
                if h and oids and distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS:
                    clean.append({
                        "type": atype, "drone_id": did, "hub_id": hid, "order_ids": list(oids),
                        "debug_label": act.get("debug_label"),
                    })
                    seen.add(did)
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_idle"})
                    seen.add(did)
            elif atype == "CHARGE":
                hid = act.get("hub_id")
                d = drones_by_id[did]
                h = hubs_by_id.get(hid)
                if h and distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS:
                    clean.append({
                        "type": "CHARGE", "drone_id": did, "hub_id": hid,
                        "debug_label": act.get("debug_label"),
                    })
                    seen.add(did)
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_idle"})
                    seen.add(did)
            else:
                clean.append({
                    "type": "IDLE", "drone_id": did,
                    "debug_label": act.get("debug_label"),
                })
                seen.add(did)

        return clean
