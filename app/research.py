from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from engine import evaluate, prize_rank

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRAWS = ROOT / "data" / "draws.csv"
DEFAULT_STATE = ROOT / "state.json"
CONFIGS = [(m, p) for m in (50, 100, 200, 400, 800) for p in (10, 20, 40, 80, 160)]


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_draws(path: Path, additions: list[dict]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        draws = []
        for row in rows:
            draws.append({
                "round": int(row["round"]),
                "date": row["date"],
                "main": [int(row[f"main_{n}"]) for n in range(1, 7)],
                "bonus": int(row["bonus"]),
            })
    by_round = {d["round"]: d for d in draws}
    for draw in additions:
        by_round[int(draw["round"])] = draw
    ordered = [by_round[n] for n in sorted(by_round)]
    if len(ordered) < 202 or [d["round"] for d in ordered] != list(range(1, ordered[-1]["round"] + 1)):
        raise ValueError("회차 데이터가 누락되었거나 202회 미만입니다.")
    for draw in ordered:
        if len(draw["main"]) != 6 or len(set(draw["main"] + [draw["bonus"]])) != 7:
            raise ValueError(f"{draw['round']}회 번호 형식이 올바르지 않습니다.")
    return ordered


def initial_state() -> dict:
    return {
        "version": "3.0.0",
        "iteration": 0,
        "search_cycle": 0,
        "tested_configs": [],
        "best": None,
        "new_draws": [],
        "future_results": [],
        "target_hit": False,
        "stop_reason": None,
        "created_at": now_utc(),
    }


def load_state(path: Path) -> dict:
    if not path.exists():
        return initial_state()
    state = json.loads(path.read_text(encoding="utf-8"))
    state.setdefault("new_draws", [])
    state.setdefault("future_results", [])
    state.setdefault("tested_configs", [])
    state.setdefault("iteration", 0)
    return state


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def settle_new_draws(draws: list[dict], state: dict) -> None:
    predictions = state.get("prediction_by_round", {})
    for draw in draws:
        key = str(draw["round"])
        games = predictions.get(key)
        if not games:
            continue
        ranks = [prize_rank(game, set(draw["main"]), draw["bonus"]) for game in games]
        best_rank = min((rank for rank in ranks if rank), default=None)
        result = {"round": draw["round"], "rank_by_ticket": ranks, "best_rank": best_rank,
                  "draw": draw}
        if not any(x["round"] == draw["round"] for x in state["future_results"]):
            state["future_results"].append(result)
        if best_rank in (1, 2):
            state["target_hit"] = True
            state["stop_reason"] = f"제{draw['round']}회 {best_rank}등 이상 적중"


def run_step(draw_path: Path = DEFAULT_DRAWS, state_path: Path = DEFAULT_STATE) -> dict:
    state = load_state(state_path)
    draws = read_draws(draw_path, state["new_draws"])
    settle_new_draws(draws, state)
    if state["target_hit"]:
        state["updated_at"] = now_utc()
        save_state(state_path, state)
        return state

    index = state["iteration"] % len(CONFIGS)
    movement_prior, pair_prior = CONFIGS[index]
    result = evaluate(draws, movement_prior, pair_prior)
    config = {"movement_prior": movement_prior, "pair_prior": pair_prior,
              "score": result["holdout_ticket_ranks"].get("1", 0) * 1000
              + result["holdout_ticket_ranks"].get("2", 0) * 100
              + result["holdout_ticket_ranks"].get("3", 0) * 10
              + result["holdout_ticket_ranks"].get("4", 0) * 2
              + result["holdout_ticket_ranks"].get("5", 0),
              "holdout_ticket_ranks": result["holdout_ticket_ranks"],
              "holdout_winning_rounds": result["holdout_winning_rounds"],
              "rounds_evaluated": result["rounds_evaluated"]}
    tested = [x for x in state["tested_configs"] if not (
        x["movement_prior"] == movement_prior and x["pair_prior"] == pair_prior)]
    tested.append(config)
    state["tested_configs"] = tested[-len(CONFIGS):]
    if state["best"] is None or config["score"] > state["best"]["score"]:
        state["best"] = config
        state["best_updated_at"] = now_utc()

    best_params = state["best"] or config
    selected = evaluate(draws, best_params["movement_prior"], best_params["pair_prior"])
    state["iteration"] += 1
    if state["iteration"] % len(CONFIGS) == 0:
        state["search_cycle"] += 1
        state["tested_configs"] = []
        state["best"] = None

    state.update({
        "status": "running",
        "updated_at": now_utc(),
        "latest_round": selected["latest_round"],
        "latest_draw": selected["latest_draw"],
        "target_round": selected["target_round"],
        "iteration_config": {"movement_prior": movement_prior, "pair_prior": pair_prior},
        "selected_config": {"movement_prior": selected["movement_prior"],
                            "pair_prior": selected["pair_prior"]},
        "backtest": {
            "rounds_evaluated": selected["rounds_evaluated"],
            "ticket_ranks": selected["ticket_ranks"],
            "winning_rounds": selected["winning_rounds"],
            "holdout_ticket_ranks": selected["holdout_ticket_ranks"],
            "holdout_winning_rounds": selected["holdout_winning_rounds"],
            "recent_evaluations": selected["recent_evaluations"],
            "random_baseline": selected["random_baseline"],
        },
        "next_games": selected["next_games"],
        "tickets_per_round": 5,
        "data_source": "동행복권 공개 추첨 결과",
        "safety": {"no_card": True, "no_purchase": True, "no_paid_service": True,
                   "runner": "ubuntu-latest", "repository_must_be_public": True},
        "target_hit": state["target_hit"],
        "stop_reason": state["stop_reason"],
    })
    state["prediction_by_round"] = {
        str(selected["target_round"]): selected["next_games"]}
    save_state(state_path, state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=Path, default=DEFAULT_DRAWS)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args()
    state = run_step(args.draws, args.state)
    print(json.dumps({"iteration": state.get("iteration"),
                      "target_round": state.get("target_round"),
                      "selected_config": state.get("selected_config"),
                      "target_hit": state.get("target_hit"),
                      "stop_reason": state.get("stop_reason")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

