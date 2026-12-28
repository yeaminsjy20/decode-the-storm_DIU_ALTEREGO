#!/usr/bin/env python3
"""Deterministic generator for 7 private-like nightmare stress scenarios.

Stored outside decode-the-storm_DIU_ALTEREGO/scenarios/ so original repo stays untouched.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent


def _clamp(v: float, lo: float = 40.0, hi: float = 960.0) -> float:
    return round(max(lo, min(hi, v)), 1)


def _gen_orders(
    rng: random.Random,
    count: int,
    hubs: list[dict[str, Any]],
    *,
    heavy_prob: float = 0.25,
    med_prob: float = 0.30,
    perish_prob: float = 0.35,
    crit_prob: float = 0.22,
    urg_prob: float = 0.36,
    long_haul_prob: float = 0.20,
    tight_deadline: bool = False,
    origin_weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    orders: list[dict[str, Any]] = []
    for i in range(1, count + 1):
        if origin_weights:
            hub = rng.choices(hubs, weights=origin_weights, k=1)[0]
        else:
            hub = rng.choice(hubs)

        if rng.random() < long_haul_prob:
            # Far from origin hub (often near another hub for relay)
            other = rng.choice([h for h in hubs if h["id"] != hub["id"]])
            x = _clamp(other["x"] + rng.uniform(-220.0, 220.0))
            y = _clamp(other["y"] + rng.uniform(-220.0, 220.0))
        else:
            x = _clamp(rng.uniform(55.0, 945.0))
            y = _clamp(rng.uniform(55.0, 945.0))

        # Avoid spawning directly on top of origin hub
        if math.hypot(x - hub["x"], y - hub["y"]) < 70.0:
            x = _clamp(hub["x"] + rng.choice([-1, 1]) * rng.uniform(110.0, 260.0))
            y = _clamp(hub["y"] + rng.choice([-1, 1]) * rng.uniform(110.0, 260.0))

        r_w = rng.random()
        if r_w < heavy_prob:
            weight = round(rng.uniform(7.8, 15.2), 1)
        elif r_w < heavy_prob + med_prob:
            weight = round(rng.uniform(4.2, 7.4), 1)
        else:
            weight = round(rng.uniform(0.8, 3.9), 1)

        r_p = rng.random()
        if r_p < crit_prob:
            prio = "CRITICAL"
            base_reward = round(rng.uniform(32.0, 52.0), 1)
            dl_span = rng.randint(18, 30) if tight_deadline else rng.randint(24, 42)
        elif r_p < crit_prob + urg_prob:
            prio = "URGENT"
            base_reward = round(rng.uniform(22.0, 38.0), 1)
            dl_span = rng.randint(25, 42) if tight_deadline else rng.randint(32, 56)
        else:
            prio = "STANDARD"
            base_reward = round(rng.uniform(14.0, 28.0), 1)
            dl_span = rng.randint(36, 62) if tight_deadline else rng.randint(45, 78)

        spawn_tick = 0 if i <= max(10, count // 14) else rng.randint(1, 212)
        dist = math.hypot(x - hub["x"], y - hub["y"])
        # Ensure physically feasible deadline
        min_needed = max(12, int(dist / 22.0) + 8)
        dl_span = max(dl_span, min_needed)
        deadline_tick = min(238, spawn_tick + dl_span)
        expire_tick = min(239, deadline_tick + rng.randint(14, 28))

        perishable = rng.random() < perish_prob
        decay_rate = round(rng.uniform(0.014, 0.032), 3) if perishable else 0.0

        orders.append(
            {
                "id": f"O{i:03d}",
                "x": x,
                "y": y,
                "hub_id": hub["id"],
                "origin_hub_id": hub["id"],
                "weight": weight,
                "priority": prio,
                "spawn_tick": spawn_tick,
                "deadline_tick": deadline_tick,
                "expire_tick": expire_tick,
                "base_reward": base_reward,
                "perishable": perishable,
                "decay_rate": decay_rate,
            }
        )
    return orders


def _gen_hidden_orders(
    rng: random.Random,
    recon_zones: list[dict[str, Any]],
    hubs: list[dict[str, Any]],
    per_zone: int,
    *,
    heavy_prob: float = 0.25,
    perish_prob: float = 0.40,
) -> list[dict[str, Any]]:
    hidden: list[dict[str, Any]] = []
    idx = 1
    for rz in recon_zones:
        for _ in range(per_zone):
            hub = rng.choice(hubs)
            x = _clamp(rz["x"] + rng.uniform(-200.0, 200.0))
            y = _clamp(rz["y"] + rng.uniform(-200.0, 200.0))
            r_w = rng.random()
            if r_w < heavy_prob:
                weight = round(rng.uniform(8.0, 14.5), 1)
            elif r_w < heavy_prob + 0.30:
                weight = round(rng.uniform(4.2, 7.3), 1)
            else:
                weight = round(rng.uniform(1.0, 3.8), 1)
            prio = rng.choices(["CRITICAL", "URGENT", "STANDARD"], weights=[0.45, 0.40, 0.15], k=1)[0]
            base_reward = round(rng.uniform(35.0, 56.0), 1) if prio == "CRITICAL" else round(rng.uniform(24.0, 40.0), 1)
            perishable = rng.random() < perish_prob
            hidden.append(
                {
                    "id": f"HO{idx:03d}",
                    "recon_zone_id": rz["id"],
                    "x": x,
                    "y": y,
                    "hub_id": hub["id"],
                    "origin_hub_id": hub["id"],
                    "weight": weight,
                    "priority": prio,
                    "rel_deadline": rng.randint(28, 48),
                    "rel_expire": rng.randint(52, 76),
                    "base_reward": base_reward,
                    "perishable": perishable,
                    "decay_rate": round(rng.uniform(0.015, 0.028), 3) if perishable else 0.0,
                }
            )
            idx += 1
    return hidden


def _default_fleet(hubs: list[dict[str, Any]], budget: int, max_size: int) -> list[dict[str, str]]:
    costs = {"SCOUT": 80, "RUNNER": 110, "HEAVY": 150}
    pat = ["RUNNER", "SCOUT", "HEAVY"]
    out: list[dict[str, str]] = []
    spent = 0
    i = 0
    while len(out) < max_size:
        c = pat[i % 3]
        if spent + costs[c] <= budget:
            out.append({"drone_class": c, "home_hub": hubs[i % len(hubs)]["id"]})
            spent += costs[c]
            i += 1
        elif spent + costs["SCOUT"] <= budget:
            out.append({"drone_class": "SCOUT", "home_hub": hubs[i % len(hubs)]["id"]})
            spent += costs["SCOUT"]
            i += 1
        else:
            break
    return out


def build_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []

    # 1. Tight Budget
    rng = random.Random(1001)
    hubs = [
        {"id": "NORTH", "name": "North Depot", "x": 500.0, "y": 180.0, "charge_pads": 2},
        {"id": "WEST", "name": "West Depot", "x": 190.0, "y": 720.0, "charge_pads": 2},
        {"id": "EAST", "name": "East Depot", "x": 810.0, "y": 710.0, "charge_pads": 2},
    ]
    rz = [{"id": "RZ_T1", "x": 510.0, "y": 540.0, "radius": 110.0, "active_tick": 25, "expire_tick": 140}]
    scenarios.append(
        {
            "id": "priv_01_tight_budget",
            "name": "Private Stress 1: Tight Budget",
            "biome": "valley",
            "seed": 1001,
            "max_ticks": 240,
            "fleet_budget": 720,
            "max_fleet_size": 10,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 720, 10),
            "storms": [
                {"id": "S1", "x": 360.0, "y": 420.0, "vx": 5.5, "vy": 3.5, "radius": 90.0, "base_radius": 90.0,
                 "surges": [{"warn_tick": 70, "start_tick": 80, "end_tick": 120, "surge_radius": 135.0}]},
                {"id": "S2", "x": 700.0, "y": 300.0, "vx": -4.5, "vy": 5.0, "radius": 80.0, "base_radius": 80.0, "surges": []},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 490.0, "y": 470.0, "radius": 105.0, "warn_tick": 95, "start_tick": 110, "end_tick": 175},
            ],
            "hub_blackouts": [],
            "wind_schedule": [
                {"tick": 0, "vx": 10.0, "vy": -6.0},
                {"tick": 80, "vx": -14.0, "vy": 8.0},
                {"tick": 160, "vx": 12.0, "vy": 10.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(rng, 157, hubs, heavy_prob=0.22, med_prob=0.32, perish_prob=0.35),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 8),
        }
    )

    # 2. Heavy-Lift Cargo (>7.5 kg dominated)
    rng = random.Random(1002)
    hubs = [
        {"id": "PORT_A", "name": "Port Alpha", "x": 210.0, "y": 230.0, "charge_pads": 3},
        {"id": "PORT_B", "name": "Port Bravo", "x": 790.0, "y": 270.0, "charge_pads": 2},
        {"id": "PORT_C", "name": "Port Charlie", "x": 500.0, "y": 780.0, "charge_pads": 2},
    ]
    rz = [{"id": "RZ_H1", "x": 500.0, "y": 460.0, "radius": 120.0, "active_tick": 30, "expire_tick": 150}]
    scenarios.append(
        {
            "id": "priv_02_heavy_lift",
            "name": "Private Stress 2: Heavy-Lift",
            "biome": "mountain_frontier",
            "seed": 1002,
            "max_ticks": 240,
            "fleet_budget": 1000,
            "max_fleet_size": 12,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 1000, 12),
            "storms": [
                {"id": "S1", "x": 450.0, "y": 350.0, "vx": 4.0, "vy": 6.0, "radius": 95.0, "base_radius": 95.0,
                 "surges": [{"warn_tick": 50, "start_tick": 60, "end_tick": 110, "surge_radius": 140.0}]},
                {"id": "S2", "x": 650.0, "y": 650.0, "vx": -6.0, "vy": -3.5, "radius": 85.0, "base_radius": 85.0,
                 "surges": [{"warn_tick": 130, "start_tick": 140, "end_tick": 185, "surge_radius": 130.0}]},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 340.0, "y": 540.0, "radius": 100.0, "warn_tick": 65, "start_tick": 80, "end_tick": 150},
            ],
            "hub_blackouts": [
                {"id": "BLK1", "hub_id": "PORT_B", "warn_tick": 105, "start_tick": 120, "end_tick": 160},
            ],
            "wind_schedule": [
                {"tick": 0, "vx": -12.0, "vy": 9.0},
                {"tick": 90, "vx": 15.0, "vy": -7.0},
                {"tick": 170, "vx": -8.0, "vy": -14.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(rng, 162, hubs, heavy_prob=0.45, med_prob=0.25, perish_prob=0.25),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 8, heavy_prob=0.50),
        }
    )

    # 3. Pad Drought (only 4 pads total across 4 hubs)
    rng = random.Random(1003)
    hubs = [
        {"id": "HUB_NW", "name": "NW Outpost", "x": 190.0, "y": 210.0, "charge_pads": 1},
        {"id": "HUB_NE", "name": "NE Outpost", "x": 810.0, "y": 220.0, "charge_pads": 1},
        {"id": "HUB_SW", "name": "SW Outpost", "x": 200.0, "y": 790.0, "charge_pads": 1},
        {"id": "HUB_SE", "name": "SE Outpost", "x": 800.0, "y": 780.0, "charge_pads": 1},
    ]
    rz = [
        {"id": "RZ_P1", "x": 500.0, "y": 320.0, "radius": 100.0, "active_tick": 20, "expire_tick": 120},
        {"id": "RZ_P2", "x": 500.0, "y": 680.0, "radius": 100.0, "active_tick": 85, "expire_tick": 190},
    ]
    scenarios.append(
        {
            "id": "priv_03_pad_drought",
            "name": "Private Stress 3: Pad Drought",
            "biome": "urban_night",
            "seed": 1003,
            "max_ticks": 240,
            "fleet_budget": 950,
            "max_fleet_size": 14,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 950, 14),
            "storms": [
                {"id": "S1", "x": 500.0, "y": 500.0, "vx": 5.0, "vy": -4.0, "radius": 90.0, "base_radius": 90.0,
                 "surges": [{"warn_tick": 90, "start_tick": 100, "end_tick": 145, "surge_radius": 135.0}]},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 500.0, "y": 500.0, "radius": 110.0, "warn_tick": 45, "start_tick": 60, "end_tick": 125},
            ],
            "hub_blackouts": [
                {"id": "BLK1", "hub_id": "HUB_NW", "warn_tick": 65, "start_tick": 80, "end_tick": 125},
                {"id": "BLK2", "hub_id": "HUB_SE", "warn_tick": 135, "start_tick": 150, "end_tick": 195},
            ],
            "wind_schedule": [
                {"tick": 0, "vx": 8.0, "vy": 12.0},
                {"tick": 100, "vx": -14.0, "vy": -6.0},
                {"tick": 180, "vx": 10.0, "vy": -12.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(rng, 163, hubs, heavy_prob=0.18, med_prob=0.28, perish_prob=0.52, tight_deadline=True),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 6),
        }
    )

    # 4. Rotating Blackouts
    rng = random.Random(1004)
    hubs = [
        {"id": "GRID_1", "name": "Grid One", "x": 220.0, "y": 500.0, "charge_pads": 2},
        {"id": "GRID_2", "name": "Grid Two", "x": 520.0, "y": 240.0, "charge_pads": 2},
        {"id": "GRID_3", "name": "Grid Three", "x": 780.0, "y": 680.0, "charge_pads": 2},
    ]
    rz = [{"id": "RZ_B1", "x": 530.0, "y": 560.0, "radius": 115.0, "active_tick": 35, "expire_tick": 160}]
    scenarios.append(
        {
            "id": "priv_04_rotating_blackouts",
            "name": "Private Stress 4: Rotating Blackouts",
            "biome": "urban_night",
            "seed": 1004,
            "max_ticks": 240,
            "fleet_budget": 1000,
            "max_fleet_size": 14,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 1000, 14),
            "storms": [
                {"id": "S1", "x": 380.0, "y": 380.0, "vx": 6.0, "vy": 4.0, "radius": 88.0, "base_radius": 88.0, "surges": []},
                {"id": "S2", "x": 700.0, "y": 420.0, "vx": -5.0, "vy": 5.5, "radius": 85.0, "base_radius": 85.0,
                 "surges": [{"warn_tick": 110, "start_tick": 120, "end_tick": 165, "surge_radius": 130.0}]},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 370.0, "y": 620.0, "radius": 95.0, "warn_tick": 40, "start_tick": 55, "end_tick": 115},
                {"id": "NFZ2", "x": 660.0, "y": 360.0, "radius": 100.0, "warn_tick": 135, "start_tick": 150, "end_tick": 210},
            ],
            "hub_blackouts": [
                {"id": "BLK1", "hub_id": "GRID_1", "warn_tick": 20, "start_tick": 35, "end_tick": 75},
                {"id": "BLK2", "hub_id": "GRID_2", "warn_tick": 60, "start_tick": 75, "end_tick": 115},
                {"id": "BLK3", "hub_id": "GRID_3", "warn_tick": 100, "start_tick": 115, "end_tick": 155},
                {"id": "BLK4", "hub_id": "GRID_1", "warn_tick": 140, "start_tick": 155, "end_tick": 195},
                {"id": "BLK5", "hub_id": "GRID_2", "warn_tick": 180, "start_tick": 195, "end_tick": 230},
            ],
            "wind_schedule": [
                {"tick": 0, "vx": 11.0, "vy": -9.0},
                {"tick": 75, "vx": -13.0, "vy": 11.0},
                {"tick": 155, "vx": 9.0, "vy": 13.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(rng, 172, hubs, heavy_prob=0.25, med_prob=0.30, perish_prob=0.45),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 8),
        }
    )

    # 5. Archipelago Hub-and-Spoke Relay
    rng = random.Random(1005)
    hubs = [
        {"id": "ISLE_W", "name": "West Atoll", "x": 120.0, "y": 510.0, "charge_pads": 2},
        {"id": "ISLE_C", "name": "Central Reef", "x": 490.0, "y": 500.0, "charge_pads": 3},
        {"id": "ISLE_E", "name": "East Cay", "x": 880.0, "y": 490.0, "charge_pads": 2},
        {"id": "ISLE_N", "name": "North Key", "x": 500.0, "y": 140.0, "charge_pads": 1},
    ]
    rz = [
        {"id": "RZ_A1", "x": 310.0, "y": 290.0, "radius": 110.0, "active_tick": 20, "expire_tick": 130},
        {"id": "RZ_A2", "x": 700.0, "y": 720.0, "radius": 110.0, "active_tick": 75, "expire_tick": 185},
    ]
    scenarios.append(
        {
            "id": "priv_05_archipelago_relay",
            "name": "Private Stress 5: Archipelago Relay",
            "biome": "archipelago",
            "seed": 1005,
            "max_ticks": 240,
            "fleet_budget": 1050,
            "max_fleet_size": 14,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 1050, 14),
            "storms": [
                {"id": "S1", "x": 310.0, "y": 520.0, "vx": 4.5, "vy": -6.0, "radius": 95.0, "base_radius": 95.0,
                 "surges": [{"warn_tick": 65, "start_tick": 75, "end_tick": 125, "surge_radius": 140.0}]},
                {"id": "S2", "x": 690.0, "y": 460.0, "vx": -4.0, "vy": 6.5, "radius": 90.0, "base_radius": 90.0, "surges": []},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 490.0, "y": 320.0, "radius": 95.0, "warn_tick": 85, "start_tick": 100, "end_tick": 165},
            ],
            "hub_blackouts": [
                {"id": "BLK1", "hub_id": "ISLE_C", "warn_tick": 125, "start_tick": 140, "end_tick": 175},
            ],
            "wind_schedule": [
                {"tick": 0, "vx": 18.0, "vy": -8.0},
                {"tick": 60, "vx": -20.0, "vy": 10.0},
                {"tick": 120, "vx": 16.0, "vy": 14.0},
                {"tick": 180, "vx": -18.0, "vy": -12.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(
                rng, 151, hubs,
                heavy_prob=0.28, med_prob=0.32, perish_prob=0.28,
                long_haul_prob=0.55,
                origin_weights=[0.38, 0.14, 0.34, 0.14],
            ),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 7),
        }
    )

    # 6. Multi-Recon Storm Hell
    rng = random.Random(1006)
    hubs = [
        {"id": "OBS_1", "name": "Obs North-West", "x": 180.0, "y": 200.0, "charge_pads": 2},
        {"id": "OBS_2", "name": "Obs North-East", "x": 820.0, "y": 210.0, "charge_pads": 2},
        {"id": "OBS_3", "name": "Obs South-West", "x": 200.0, "y": 800.0, "charge_pads": 2},
        {"id": "OBS_4", "name": "Obs South-East", "x": 810.0, "y": 790.0, "charge_pads": 2},
    ]
    rz = [
        {"id": "RZ_M1", "x": 500.0, "y": 220.0, "radius": 120.0, "active_tick": 15, "expire_tick": 105},
        {"id": "RZ_M2", "x": 240.0, "y": 510.0, "radius": 120.0, "active_tick": 45, "expire_tick": 140},
        {"id": "RZ_M3", "x": 760.0, "y": 500.0, "radius": 120.0, "active_tick": 80, "expire_tick": 175},
        {"id": "RZ_M4", "x": 500.0, "y": 780.0, "radius": 120.0, "active_tick": 115, "expire_tick": 210},
    ]
    scenarios.append(
        {
            "id": "priv_06_multi_recon_storm_hell",
            "name": "Private Stress 6: Multi-Recon Storm Hell",
            "biome": "coastal_gale",
            "seed": 1006,
            "max_ticks": 240,
            "fleet_budget": 1050,
            "max_fleet_size": 14,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 1050, 14),
            "storms": [
                {"id": "S1", "x": 350.0, "y": 350.0, "vx": 6.5, "vy": 4.5, "radius": 95.0, "base_radius": 95.0,
                 "surges": [{"warn_tick": 45, "start_tick": 55, "end_tick": 105, "surge_radius": 145.0}]},
                {"id": "S2", "x": 660.0, "y": 360.0, "vx": -5.5, "vy": 6.0, "radius": 90.0, "base_radius": 90.0,
                 "surges": [{"warn_tick": 100, "start_tick": 110, "end_tick": 160, "surge_radius": 140.0}]},
                {"id": "S3", "x": 500.0, "y": 720.0, "vx": 5.0, "vy": -6.5, "radius": 90.0, "base_radius": 90.0,
                 "surges": [{"warn_tick": 145, "start_tick": 155, "end_tick": 205, "surge_radius": 140.0}]},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 500.0, "y": 500.0, "radius": 105.0, "warn_tick": 30, "start_tick": 45, "end_tick": 105},
                {"id": "NFZ2", "x": 320.0, "y": 650.0, "radius": 100.0, "warn_tick": 95, "start_tick": 110, "end_tick": 170},
                {"id": "NFZ3", "x": 680.0, "y": 340.0, "radius": 100.0, "warn_tick": 150, "start_tick": 165, "end_tick": 225},
            ],
            "hub_blackouts": [],
            "wind_schedule": [
                {"tick": 0, "vx": 20.0, "vy": -12.0},
                {"tick": 65, "vx": -18.0, "vy": 16.0},
                {"tick": 130, "vx": 15.0, "vy": 18.0},
                {"tick": 190, "vx": -22.0, "vy": -10.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(rng, 157, hubs, heavy_prob=0.25, med_prob=0.30, perish_prob=0.38),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 7),
        }
    )

    # 7. Max Chaos 205 Orders
    rng = random.Random(1007)
    hubs = [
        {"id": "CORE_A", "name": "Core Alpha", "x": 220.0, "y": 240.0, "charge_pads": 2},
        {"id": "CORE_B", "name": "Core Beta", "x": 780.0, "y": 260.0, "charge_pads": 1},
        {"id": "CORE_C", "name": "Core Gamma", "x": 240.0, "y": 760.0, "charge_pads": 1},
        {"id": "CORE_D", "name": "Core Delta", "x": 770.0, "y": 750.0, "charge_pads": 2},
    ]
    rz = [
        {"id": "RZ_X1", "x": 500.0, "y": 300.0, "radius": 115.0, "active_tick": 20, "expire_tick": 120},
        {"id": "RZ_X2", "x": 500.0, "y": 700.0, "radius": 115.0, "active_tick": 70, "expire_tick": 175},
        {"id": "RZ_X3", "x": 500.0, "y": 500.0, "radius": 115.0, "active_tick": 120, "expire_tick": 215},
    ]
    scenarios.append(
        {
            "id": "priv_07_max_chaos_205",
            "name": "Private Stress 7: Max Chaos 205",
            "biome": "coastal_gale",
            "seed": 1007,
            "max_ticks": 240,
            "fleet_budget": 980,
            "max_fleet_size": 14,
            "hubs": hubs,
            "default_fleet": _default_fleet(hubs, 980, 14),
            "storms": [
                {"id": "S1", "x": 340.0, "y": 460.0, "vx": 5.5, "vy": -5.0, "radius": 92.0, "base_radius": 92.0,
                 "surges": [{"warn_tick": 55, "start_tick": 65, "end_tick": 115, "surge_radius": 140.0}]},
                {"id": "S2", "x": 680.0, "y": 540.0, "vx": -6.0, "vy": 4.5, "radius": 92.0, "base_radius": 92.0,
                 "surges": [{"warn_tick": 125, "start_tick": 135, "end_tick": 185, "surge_radius": 140.0}]},
            ],
            "no_fly_zones": [
                {"id": "NFZ1", "x": 460.0, "y": 420.0, "radius": 100.0, "warn_tick": 50, "start_tick": 65, "end_tick": 125},
                {"id": "NFZ2", "x": 560.0, "y": 590.0, "radius": 100.0, "warn_tick": 135, "start_tick": 150, "end_tick": 210},
            ],
            "hub_blackouts": [
                {"id": "BLK1", "hub_id": "CORE_A", "warn_tick": 45, "start_tick": 60, "end_tick": 100},
                {"id": "BLK2", "hub_id": "CORE_D", "warn_tick": 115, "start_tick": 130, "end_tick": 170},
                {"id": "BLK3", "hub_id": "CORE_B", "warn_tick": 165, "start_tick": 180, "end_tick": 215},
            ],
            "wind_schedule": [
                {"tick": 0, "vx": -16.0, "vy": 12.0},
                {"tick": 80, "vx": 18.0, "vy": -14.0},
                {"tick": 160, "vx": -14.0, "vy": -16.0},
            ],
            "recon_zones": rz,
            "orders": _gen_orders(
                rng, 184, hubs,
                heavy_prob=0.30, med_prob=0.30, perish_prob=0.45,
                long_haul_prob=0.30, tight_deadline=True,
            ),
            "hidden_orders": _gen_hidden_orders(rng, rz, hubs, 7),
        }
    )

    return scenarios


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sc in build_scenarios():
        path = OUT_DIR / f"{sc['id']}.json"
        path.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        tot = len(sc["orders"]) + len(sc["hidden_orders"])
        print(f"Wrote {path.name} (orders={tot}, budget={sc['fleet_budget']}, hubs={len(sc['hubs'])})")


if __name__ == "__main__":
    main()
