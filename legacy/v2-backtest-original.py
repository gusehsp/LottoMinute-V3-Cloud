import csv
import math
import random
import sys
from collections import Counter
from pathlib import Path

source = Path(sys.argv[1])
with source.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.reader(f))
assert len(rows[0]) == 8 and len(rows) == 1252
draws = {}
for row in rows[1:]:
    assert len(row) == 8
    round_no = int(row[0].replace(",", ""))
    numbers = tuple(map(int, row[1:]))
    assert round_no not in draws
    assert all(1 <= n <= 45 for n in numbers)
    assert len(set(numbers)) == 7 and numbers[:6] == tuple(sorted(numbers[:6]))
    draws[round_no] = numbers
assert set(draws) == set(range(1, 1252))
print("CSV", len(draws), draws[1], draws[1000], draws[1250], draws[1251])
draws[1252] = (9, 19, 23, 28, 33, 44, 43)

grid = [(r, c) for r in range(-2, 3) for c in range(-2, 3)]
numeric = [(None, d) for d in (-2, -1, 1, 2)]
directions = grid + numeric
universe = set(range(1, 46))

def move(numbers, direction):
    dr, dc = direction
    if dr is None:
        return {n + dc for n in numbers} & universe
    found = set()
    for n in numbers:
        r, c = divmod(n - 1, 7)
        new_r, new_c = r + dr, c + dc
        candidate = new_r * 7 + new_c + 1
        if new_r >= 0 and 0 <= new_c < 7 and candidate <= 45:
            found.add(candidate)
    return found

diagonal = [d for d in grid if abs(d[0]) == abs(d[1]) and d != (0, 0)]
vertical = [d for d in grid if d[0] and not d[1]]
mixed = [(r, c) for r, c in grid if sorted((abs(r), abs(c))) == [1, 2]]
hits, exposure, pair, appearances = Counter(), Counter(), Counter(), Counter()

def update_pairs(numbers):
    for i in numbers:
        appearances[i] += 1
        for j in numbers:
            if i != j:
                pair[i, j] += 1

def pick(round_no, previous, candidates):
    order = list(range(1, 46))
    random.Random(round_no).shuffle(order)
    tie = {n: i for i, n in enumerate(order)}
    taken, games = set(), []

    def movement_score(n, family):
        return sum((hits[d] + 200 * 6 / 45) / (exposure[d] + 200)
                   for d in family if n in candidates[d])

    def pair_score(n):
        return sum((pair[i, n] + 40 * 5 / 44) / (appearances[i] + 40)
                   for i in previous if i != n) / (6 - (n in previous))

    for score in (
        lambda n: movement_score(n, diagonal),
        lambda n: movement_score(n, vertical),
        lambda n: (n in previous, pair_score(n)),
        lambda n: movement_score(n, mixed + numeric),
    ):
        game = sorted(sorted(universe - taken, key=lambda n: (score(n), tie[n]), reverse=True)[:6])
        games.append(game)
        taken.update(game)
    remaining = sorted(universe - taken)
    game = sorted(max(remaining[i * 21 // 6:(i + 1) * 21 // 6], key=tie.get) for i in range(6))
    games.append(game)
    assert all(len(game) == 6 for game in games) and len(set().union(*games)) == 30
    return games

update_pairs(draws[1][:6])
records = []
snapshot = {}
for round_no in range(2, 1254):
    previous = draws[round_no - 1][:6]
    candidates = {d: move(previous, d) for d in directions}
    games = pick(round_no, previous, candidates) if round_no >= 202 else None
    if round_no == 1253:
        print("1253", games)
        break
    actual = set(draws[round_no][:6])
    if games:
        counts = [len(actual.intersection(g)) for g in games]
        records.append((round_no, games, counts, sorted(actual)))
    for direction, values in candidates.items():
        hits[direction] += len(values & actual)
        exposure[direction] += len(values)
    if round_no in (1001, 1251, 1252):
        snapshot[round_no] = {d: (hits[d], exposure[d]) for d in directions}
    update_pairs(actual)

for d, (h, e) in snapshot[1251].items():
    first_hits, first_exposure = snapshot[1001][d]
    print("MOVE", d, h, round(e * 6 / 45, 2),
          round(first_hits - first_exposure * 6 / 45, 2),
          round(h - first_hits - (e - first_exposure) * 6 / 45, 2))

denominator = math.comb(45, 6)
single = [math.comb(6, k) * math.comb(39, 6 - k) / denominator for k in range(7)]
at_least_three = 5 * sum(single[3:]) - math.comb(5, 2) * math.comb(6, 3)**2 / denominator
print("BASE", at_least_three, sum(single[3:]))
for subset in (records, records[:800], records[800:]):
    count = len(subset)
    total_hits = [sum(r[2][i] for r in subset) for i in range(5)]
    coverage = sum(total_hits)
    winning_rounds = sum(max(r[2]) >= 3 for r in subset)
    winning_games = sum(h >= 3 for r in subset for h in r[2])
    variance = 6 * (30 / 45) * (15 / 45) * (39 / 44)
    print("RESULT", subset[0][0], subset[-1][0], count, total_hits, coverage,
          (coverage - 4 * count) / math.sqrt(count * variance),
          winning_rounds, winning_games, Counter(max(r[2]) for r in subset))
print("LATEST", records[-1])

with Path("outputs/lotto-1253-backtest.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["회차", "실제 본번호", *"ABCDE", *[f"{s} 적중" for s in "ABCDE"],
                     "총 적중", "한 게임 최고 적중", "무작위 총 적중 기대값"])
    for round_no, games, counts, actual in records:
        writer.writerow([round_no, " ".join(map(str, actual)),
                         *[" ".join(map(str, g)) for g in games], *counts, sum(counts), max(counts), 4])

