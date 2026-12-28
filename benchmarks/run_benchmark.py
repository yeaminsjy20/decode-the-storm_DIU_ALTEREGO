#!/usr/bin/env python3
"""Reusable benchmark harness for Decode the Storm controllers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "decode-the-storm_DIU_ALTEREGO"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import run as runner  # noqa: E402
from skyfleet.scoring import aggregate_round_scores, compute_composite_final_score  # noqa: E402


def eval_suite(bot_path: Path, scenario_paths: list[Path], label: str) -> dict[str, Any]:
    cls, _, bot_mod, load_cpu_ms = runner._load_controller_class(bot_path, sandboxed=True, suppress_output=True)
    rows: list[dict[str, Any]] = []
    scores: list[float] = []
    for sp in scenario_paths:
        res = runner._run_single_scenario(
            cls,
            sp,
            record_replay=False,
            team_name=label,
            bot_mod=bot_mod,
            load_cpu_ms=load_cpu_ms,
            suppress_output=True,
        )
        sc = res["score"]
        scores.append(sc["total_score"])
        rows.append(
            {
                "scenario_id": res["scenario_id"],
                "scenario_name": res["scenario_name"],
                "total_score": sc["total_score"],
                "components": sc["components"],
                "stats": sc["stats"],
                "fleet_summary": res["fleet_summary"],
                "init_cpu_ms": res["init_cpu_ms"],
                "cpu_total_ms": res["cpu_total_ms"],
                "avg_tick_ms": res["avg_tick_ms"],
                "max_tick_ms": res["max_tick_ms"],
                "errors_sample": res["errors_sample"],
            }
        )
    agg = aggregate_round_scores(scores)
    return {"aggregate": agg, "scenarios": rows}


def print_suite(title: str, data: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Scenario ID':<32} | {'Score':>7} | {'Val':>5} | {'SLA':>5} | {'Eff':>5} | {'Safe':>5} | {'Early':>6} | "
        f"{'Deliv':>7} | {'Rec':>3} | {'Cr':>2} | {'NFZ':>3} | {'Inv':>3} | {'CPUms':>7} | {'Fleet':<12}"
    )
    print("-" * 132)
    for r in data["scenarios"]:
        c = r["components"]
        st = r["stats"]
        fs = r["fleet_summary"]
        deliv = f"{st['delivered_orders']}/{st['total_orders']}"
        rec = f"{st['recon_scanned']}/{st['recon_total']}"
        early = f"+{c.get('early_bonus', 0.0):.1f}"
        fl = f"{fs.get('SCOUT', 0)}/{fs.get('RUNNER', 0)}/{fs.get('HEAVY', 0)} ${fs.get('total_cost', 0)}"
        print(
            f"{r['scenario_id']:<32} | {r['total_score']:>7.2f} | "
            f"{c['delivery_value']:>5.1f} | {c['ontime_sla']:>5.1f} | "
            f"{c['energy_efficiency']:>5.1f} | {c['fleet_safety']:>5.1f} | {early:>6} | "
            f"{deliv:>7} | {rec:>3} | {st['crashed_drones']:>2} | "
            f"{st['nfz_violations']:>3} | {st['invalid_actions']:>3} | "
            f"{r['cpu_total_ms']:>7.1f} | {fl:<12}"
        )
    agg = data["aggregate"]
    print("-" * 132)
    print(
        f"Aggregate (0.70*Avg + 0.30*Min): Final = {agg['final_score']:.2f} "
        f"(Avg = {agg['avg_score']:.2f}, Min = {agg['min_score']:.2f})"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    bot_path = Path(args.bot).resolve()
    pub_paths = sorted((REPO / "scenarios").glob("*.json"))
    stress_paths = sorted((ROOT / "stress_scenarios").glob("*.json"))

    pub_res = eval_suite(bot_path, pub_paths, args.label)
    stress_res = eval_suite(bot_path, stress_paths, args.label)

    comp = compute_composite_final_score(
        private_final=stress_res["aggregate"]["final_score"],
        public_final=pub_res["aggregate"]["final_score"],
        video_score_100=None,
    )

    payload = {
        "label": args.label,
        "bot_path": str(bot_path),
        "public": pub_res,
        "stress": stress_res,
        "projected_code_composite_1000": comp["composite_score"],
    }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print_suite(f"{args.label} — PUBLIC (4 maps)", pub_res)
    print_suite(f"{args.label} — SYNTHETIC PRIVATE STRESS (7 maps)", stress_res)
    print(f"\nProjected Code-Only Composite (60% Stress + 10% Public, normalized /0.70): {comp['composite_score']:.2f}")
    print(f"Saved benchmark JSON to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
