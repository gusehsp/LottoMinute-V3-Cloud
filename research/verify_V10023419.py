"""V10023419 / V5.18: historical-only, normalized joint motif audit.

No prospective predictions or purchases. The 901–1254 window was repeatedly
used for exploration; all statistics here are descriptive, not evidence of
a real-world advantage. Run on the original history_1254.csv.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

VERSION = 10023419
SEEDS = (13169, 23169, 33169)
MASS = (0.9, 0.05, 0.05)
WINDOW = 50
TRANSITION_WINDOW = 100
PARENT_SHA = '9a094f49d2b47295f2efd460ccfc409d37fbc8662d3a32605e1bea1a050a7234'
PREVIOUS_CORRECTION = 4205  # historical provisional count, not an audited family
MOVES = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
METRICS = ('first', 'second', 'at_least_five', 'at_least_four', 'four_plus_bonus')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def movement():
    paths = list(itertools.product(MOVES, repeat=4))
    assert len(paths) == len(set(paths)) == 625
    m = np.zeros((45, 45), dtype=np.int64)
    for n in range(45):
        for path in paths:
            r, c = divmod(n, 7)
            for dr, dc in path:
                r, c = r + dr, c + dc
                if not (0 <= r < 7 and 0 <= c < 7 and r * 7 + c < 45):
                    break
            else:
                m[n, r * 7 + c] += 1
    assert np.array_equal(m, m.T) and (m.sum(1) > 0).all()
    return m / m.sum(1, keepdims=True), int(m.sum())

KERNEL, VALID_PATHS = movement()
IDX = {k: np.array(list(itertools.combinations(range(6), k))) for k in (3, 4)}

def motif_distribution(prefix):
    """All inputs are strictly prior draws, each with main six and bonus."""
    assert len(prefix) >= TRANSITION_WINDOW
    past = prefix[-TRANSITION_WINDOW:]
    one = np.eye(45, dtype=float)
    main = one[past[:, :6] - 1].sum(1)
    bonus = one[past[:, 6] - 1]
    counts = main[:-1].T @ main[1:]
    bonus_counts = bonus[:-1].T @ main[1:]
    def smoothed(c):
        z = c + 20 * KERNEL + 1.0 / 45
        return z / z.sum(1, keepdims=True)
    signal = .85 * (main[-1] @ smoothed(counts) / 6) + .15 * (bonus[-1] @ smoothed(bonus_counts))
    signal = np.maximum(45 * signal, 1e-12)
    pools = []
    for k in (3, 4):
        motifs = np.sort(prefix[-WINDOW:, :6][:, IDX[k]].reshape(-1, k), axis=1)
        r, c = np.divmod(motifs - 1, 7)
        # Bounded preference for adjacent cells, combined with prior transition scores.
        near = np.zeros(len(motifs))
        for i, j in itertools.combinations(range(k), 2):
            near += (np.maximum(abs(r[:, i] - r[:, j]), abs(c[:, i] - c[:, j])) == 1)
        log_w = .2 * near / math.comb(k, 2) + .5 * np.log(signal[motifs - 1]).mean(1)
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        assert np.isclose(w.sum(), 1.0)
        pools.append((motifs, w))
    return pools

def ratio(target, pools, n=45, choose=6, mass=MASS):
    """Exact likelihood relative to uniform; mixture of uniform supersets."""
    total = float(mass[0])
    for alpha, (motifs, w) in zip(mass[1:], pools):
        k = motifs.shape[1]
        compatible = np.isin(motifs, target).all(1)
        total += alpha * w[compatible].sum() * math.comb(n, k) / math.comb(choose, k)
    return total

def forecast(a, t):
    # The outcome at row t and the whole suffix are never passed to model.
    pools = motif_distribution(a[:t])
    picks = np.empty((2, len(SEEDS), 5, 6), dtype=int)
    for s, seed in enumerate(SEEDS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, t]))
        for j in range(5):
            order = rng.permutation(np.arange(1, 46))
            u = rng.random()
            motif = np.array([], dtype=int)
            if u >= MASS[0]:
                m, w = pools[int(u >= sum(MASS[:2]))]
                motif = m[rng.choice(len(m), p=w)]
            picks[0, s, j] = np.sort(np.r_[motif, order[~np.isin(order, motif)][:6-len(motif)]])
            picks[1, s, j] = np.sort(order[:6])
    assert np.all(np.diff(picks, axis=-1) > 0)
    return pools, picks

def self_test():
    # Enumerate small exact universe with motif sizes 2 and 3; mass must be 1.
    small = [(np.array([[1, 2], [2, 3], [1, 2]]), np.array([.2, .5, .3])),
             (np.array([[1, 2, 3], [2, 4, 5]]), np.array([.7, .3]))]
    vals = [ratio(t, small, n=8, choose=4) for t in itertools.combinations(range(1, 9), 4)]
    assert np.isclose(np.mean(vals), 1.0)
    assert min(vals) >= MASS[0]
    # Uniform case, and 100% single-motif conditional case.
    assert ratio((1, 2, 3, 4), small, n=8, choose=4, mass=(1, 0, 0)) == 1
    assert np.isclose(ratio((1, 2, 3, 4), [(np.array([[1, 2]]), np.array([1.]))],
                            n=8, choose=4, mass=(0, 1)), math.comb(8, 2)/math.comb(4, 2))
    assert np.allclose(KERNEL.sum(1), 1.0)

def read_history(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        rows = sorted([[int(r[0].replace(',', ''))] + list(map(int, r[1:8]))
                       for r in list(csv.reader(f))[1:]])
    a = np.asarray(rows)
    assert np.array_equal(a[:, 0], np.arange(1, 1255))
    a = a[:, 1:]
    assert all(len(set(r)) == 7 and min(r) >= 1 and max(r) <= 45 for r in a)
    return a

def audit(path):
    self_test()
    a = read_history(path)
    counts = np.zeros((2, 3, 5), dtype=int)
    totals = np.zeros((2, 3), dtype=int)
    events = [[set(), set()] for _ in range(2)]
    detail = []
    for t in range(900, 1254):
        pools, picks = forecast(a, t)
        # Counterfactual target AND suffix replacement for every round, not just
        # feature hashes. Verify full mixture distributions and 30 actual picks.
        altered = a.copy()
        altered[t:] = 46 - altered[t:]
        p2, picks2 = forecast(altered, t)
        assert np.array_equal(picks, picks2)
        for (m, w), (m2, w2) in zip(pools, p2):
            assert np.array_equal(m, m2) and np.array_equal(w, w2)
        h = np.isin(picks, a[t, :6]).sum(-1)
        b = (picks == a[t, 6]).any(-1)
        stats = np.stack([h == 6, (h == 5) & b, h >= 5, h >= 4, (h == 4) & b], axis=-1)
        counts += stats.sum(2)
        totals += h.sum(2)
        for arm, seed, j in zip(*np.where(h >= 5)):
            key = (t + 1, tuple(int(x) for x in picks[arm, seed, j]))
            events[arm][0].add(key)
            if h[arm, seed, j] == 6 or b[arm, seed, j]:
                events[arm][1].add(key)
        detail.append({'round': t+1, 'main_match_totals': h.sum(2).tolist(),
                       'metrics': stats.sum(2).tolist(),
                       'log_ratio': float(math.log(ratio(a[t, :6], pools)))})
    dif = np.array([(np.array(d['main_match_totals'])[0].sum() -
                     np.array(d['main_match_totals'])[1].sum())/15 for d in detail])
    stat = binomtest(int((dif > 0).sum()), int((dif != 0).sum()), .5,
                     alternative='greater').pvalue if np.any(dif != 0) else 1.0
    # Circular moving-block resampling, round is the analysis unit. Descriptive.
    rng = np.random.default_rng(23419)
    starts = rng.integers(0, len(dif), size=(10000, math.ceil(len(dif)/8)))
    block_indices = ((starts[:, :, None] + np.arange(8)) % len(dif)).reshape(10000, -1)[:, :len(dif)]
    ci = np.quantile(dif[block_indices].mean(1), [.025, .975])
    result = {
        'version': VERSION, 'github_version': 'V5.18',
        'classification': 'reused historical exploration, not independent prospective validation',
        'rounds': [901, 1254], 'seeds': list(SEEDS), 'n_per_arm': 5310,
        'hypothesis': 'exact uniform plus geometry/transition/bonus weighted triple and quad supersets',
        'mass': list(MASS), 'motif_window': WINDOW, 'transition_window': TRANSITION_WINDOW,
        'movement_paths': 625, 'valid_number_path_pairs': VALID_PATHS,
        'metrics': list(METRICS), 'counts': counts.sum(1).tolist(),
        'counts_by_seed': counts.tolist(),
        'mean_matches': (totals.sum(1)/5310).tolist(),
        'mean_matches_by_seed': (totals/1770).tolist(),
        'mean_difference': float(dif.mean()),
        'mean_log_gain': float(np.mean([d['log_ratio'] for d in detail])),
        'uniform_expected_matches': 0.8,
        'unique_five_and_second_plus': [[len(s) for s in arm] for arm in events],
        'unique_events': [[sorted(s) for s in arm] for arm in events],
        'descriptive_sign_p': stat, 'correction_provisional': PREVIOUS_CORRECTION + 1,
        'descriptive_adjusted_p': min(1.0, stat*(PREVIOUS_CORRECTION+1)),
        'descriptive_moving_block_ci': ci.tolist(), 'bootstrap_reps': 10000, 'block_size': 8,
        'leakage_counterfactual_rounds': len(detail),
        'leakage_counterfactual_tickets_both_arms': 30*len(detail),
        'hashes': {'history_1254.csv': sha(path), Path(__file__).name: sha(__file__)},
        'parent_sha': PARENT_SHA, 'round_details': detail,
        'prospective': 'No prospective registration or settlement modified',
        'conclusion': 'Uniform baseline retained; reused history cannot establish an advantage.'
    }
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.history)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'round_details'}, indent=2))
