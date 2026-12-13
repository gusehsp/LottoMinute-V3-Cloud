"""V2 LottoMinute research engine, adapted for reusable walk-forward runs."""

from __future__ import annotations

import random
from collections import Counter
from math import comb

UNIVERSE = set(range(1, 46))
GRID = [(r, c) for r in range(-2, 3) for c in range(-2, 3)]
DIRECTIONS = GRID + [(None, d) for d in (-2, -1, 1, 2)]
DIAGONAL = [d for d in GRID if abs(d[0]) == abs(d[1]) and d != (0, 0)]
VERTICAL = [d for d in GRID if d[0] and not d[1]]
MIXED = [(r, c) for r, c in GRID if sorted((abs(r), abs(c))) == [1, 2]]


def move(numbers: tuple[int, ...] | list[int], direction: tuple[int | None, int]) -> set[int]:
    dr, dc = direction
    if dr is None:
        return {n + dc for n in numbers} & UNIVERSE
    found = set()
    for n in numbers:
        row, col = divmod(n - 1, 7)
        new_row, new_col = row + dr, col + dc
        candidate = new_row * 7 + new_col + 1
        if new_row >= 0 and 0 <= new_col < 7 and candidate <= 45:
            found.add(candidate)
    return found


def update_pairs(numbers, appearances: Counter, pair_counts: Counter) -> None:
    for i in numbers:
        appearances[i] += 1
        for j in numbers:
            if i != j:
                pair_counts[i, j] += 1


def pick(round_no: int, previous: tuple[int, ...] | list[int], candidates: dict,
         hits: Counter, exposure: Counter, pair_counts: Counter, appearances: Counter,
         movement_prior: int = 200, pair_prior: int = 40) -> list[list[int]]:
    """V2 five-ticket selector; V2 defaults remain movement_prior=200, pair_prior=40."""
    order = list(range(1, 46))
    random.Random(round_no).shuffle(order)
    tie = {n: i for i, n in enumerate(order)}
    taken, games = set(), []

    def movement_score(n, family):
        return sum((hits[d] + movement_prior * 6 / 45) / (exposure[d] + movement_prior)
                   for d in family if n in candidates[d])

    def pair_score(n):
        return sum((pair_counts[i, n] + pair_prior * 5 / 44) / (appearances[i] + pair_prior)
                   for i in previous if i != n) / (6 - (n in previous))

    score_groups = (
        lambda n: movement_score(n, DIAGONAL),
        lambda n: movement_score(n, VERTICAL),
        lambda n: (n in previous, pair_score(n)),
        lambda n: movement_score(n, MIXED + [(None, d) for d in (-2, -1, 1, 2)]),
    )
    for score in score_groups:
        game = sorted(sorted(UNIVERSE - taken,
                             key=lambda n: (score(n), tie[n]), reverse=True)[:6])
        games.append(game)
        taken.update(game)
    remaining = sorted(UNIVERSE - taken)
    game = sorted(max(remaining[i * 21 // 6:(i + 1) * 21 // 6], key=tie.get)
                  for i in range(6))
    games.append(game)
    assert all(len(game) == 6 for game in games) and len(set().union(*map(set, games))) == 30
    return games


def prize_rank(game: list[int], main: set[int], bonus: int) -> int | None:
    matched = len(set(game) & main)
    if matched == 6:
        return 1
    if matched == 5 and bonus in game:
        return 2
    if matched == 5:
        return 3
    if matched == 4:
        return 4
    if matched == 3:
        return 5
    return None


def random_baseline() -> dict:
    denominator = comb(45, 6)
    return {
        "rank1_per_ticket": 1 / denominator,
        "rank2_per_ticket": 6 / denominator,
        "rank3_per_ticket": comb(6, 5) * comb(39, 1) / denominator,
        "three_or_more_per_ticket": sum(comb(6, k) * comb(39, 6 - k) / denominator
                                         for k in range(3, 7)),
    }


def evaluate(draws: list[dict], movement_prior: int = 200, pair_prior: int = 40) -> dict:
    """Walk forward on known draws and return rank counts plus next-round tickets."""
    hits, exposure, pair_counts, appearances = Counter(), Counter(), Counter(), Counter()
    if not draws:
        raise ValueError("추첨 이력이 없습니다.")
    update_pairs(draws[0]["main"], appearances, pair_counts)
    ticket_ranks = Counter()
    round_prizes = Counter()
    evaluated = 0
    latest_by_round = []
    for index in range(1, len(draws)):
        round_no = draws[index]["round"]
        previous = draws[index - 1]["main"]
        candidates = {d: move(previous, d) for d in DIRECTIONS}
        games = pick(round_no, previous, candidates, hits, exposure, pair_counts,
                     appearances, movement_prior, pair_prior) if round_no >= 202 else None
        current = draws[index]
        if games:
            ranks = [prize_rank(game, set(current["main"]), current["bonus"]) for game in games]
            for rank in ranks:
                if rank:
                    ticket_ranks[rank] += 1
            best_rank = min((rank for rank in ranks if rank), default=None)
            if best_rank:
                round_prizes[best_rank] += 1
            evaluated += 1
            latest_by_round.append((round_no, games, ranks))
        for direction, values in candidates.items():
            hits[direction] += len(values & set(current["main"]))
            exposure[direction] += len(values)
        update_pairs(current["main"], appearances, pair_counts)

    latest = draws[-1]
    target_round = latest["round"] + 1
    candidates = {d: move(latest["main"], d) for d in DIRECTIONS}
    next_games = pick(target_round, latest["main"], candidates, hits, exposure,
                      pair_counts, appearances, movement_prior, pair_prior)
    holdout = latest_by_round[-200:]
    holdout_tickets = Counter(rank for _, _, ranks in holdout for rank in ranks if rank)
    holdout_rounds = Counter(min((rank for rank in ranks if rank), default=99)
                             for _, _, ranks in holdout)
    recent = []
    for round_no, games, ranks in latest_by_round[-10:]:
        recent.append({"round": round_no, "games": games, "ranks": ranks})
    return {
        "movement_prior": movement_prior,
        "pair_prior": pair_prior,
        "rounds_evaluated": evaluated,
        "ticket_ranks": {str(rank): ticket_ranks[rank] for rank in range(1, 6)},
        "winning_rounds": {str(rank): round_prizes[rank] for rank in range(1, 6)},
        "holdout_ticket_ranks": {str(rank): holdout_tickets[rank] for rank in range(1, 6)},
        "holdout_winning_rounds": {str(rank): holdout_rounds[rank] for rank in range(1, 6)},
        "latest_round": latest["round"],
        "target_round": target_round,
        "latest_draw": latest,
        "next_games": next_games,
        "recent_evaluations": recent,
        "random_baseline": random_baseline(),
    }

