"""Prospective, zero-spend verification; no model selection after registration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from datetime import datetime, timezone
from math import comb
from pathlib import Path


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()


def valid_numbers(nums, n=6):
    return (isinstance(nums, list) and len(nums) == n and
            all(type(x) is int and 1 <= x <= 45 for x in nums) and len(set(nums)) == n)


def validate_portfolio(port):
    if not isinstance(port, list) or len(port) != 5 or not all(valid_numbers(t) for t in port):
        raise ValueError('Expected five valid six-number tickets')
    if len({x for t in port for x in t}) != 30:
        raise ValueError('Expected five non-overlapping tickets for matched comparison')


def control(seed):
    pool = list(range(1, 46))
    random.Random(seed).shuffle(pool)
    return [sorted(pool[i:i+6]) for i in range(0, 30, 6)]


def registration_hash(record):
    return canonical_hash({k: v for k, v in record.items() if k != 'registration_sha256'})


def validate_registration(r):
    if r['schema'] != 1 or r['round'] != r['history_through_round'] + 1:
        raise ValueError('Invalid schema or history cutoff')
    time = datetime.fromisoformat(r['registered_at_utc'].replace('Z', '+00:00'))
    deadline = datetime.fromisoformat(r['freeze_deadline_utc'].replace('Z', '+00:00'))
    score_after = datetime.fromisoformat(r['settlement_not_before_utc'].replace('Z', '+00:00'))
    if any(t.tzinfo is None for t in (time, deadline, score_after)) or not time < deadline < score_after:
        raise ValueError('Not registered before freeze deadline')
    validate_portfolio(r['research'])
    validate_portfolio(r['control'])
    if control(r['control_seed']) != r['control']:
        raise ValueError('Control does not match registered seed')
    if registration_hash(r) != r['registration_sha256']:
        raise ValueError('Registration hash mismatch')


def summarize(port, main, bonus):
    validate_portfolio(port)
    if not valid_numbers(main) or type(bonus) is not int or not 1 <= bonus <= 45 or bonus in main:
        raise ValueError('Invalid official result')
    detail = []
    for t in port:
        m, b = len(set(t) & set(main)), int(bonus in t)
        rank = 1 if m == 6 else 2 if m == 5 and b else {5: 3, 4: 4, 3: 5}.get(m)
        detail.append({'main_matches': m, 'bonus_match': bool(b), 'rank': rank})
    return {'tickets': detail, 'first': sum(d['rank'] == 1 for d in detail),
            'second': sum(d['rank'] == 2 for d in detail),
            'at_least_five': sum(d['main_matches'] >= 5 for d in detail),
            'at_least_four': sum(d['main_matches'] >= 4 for d in detail),
            'four_plus_bonus_not_rank2': sum(d['main_matches'] == 4 and d['bonus_match'] for d in detail),
            'mean_main_matches': sum(d['main_matches'] for d in detail)/5,
            'max_main_matches': max(d['main_matches'] for d in detail)}


def read_result(path, round_no, expected_date):
    with path.open(encoding='utf-8-sig', newline='') as f:
        matches = [row for row in csv.DictReader(f) if int(row['round']) == round_no]
    if len(matches) != 1:
        raise ValueError('Expected exactly one result for the registered round')
    row = matches[0]
    if row['date'].replace('-', '') != expected_date.replace('-', ''):
        raise ValueError('Result date mismatch')
    return [int(row[f'main_{i}']) for i in range(1,7)], int(row['bonus'])


def evaluate(r, main, bonus):
    validate_registration(r)
    research, random_control = (summarize(r[k], main, bonus) for k in ('research','control'))
    return {'schema':1, 'round':r['round'], 'registration_sha256':r['registration_sha256'],
            'draw':{'main':sorted(main),'bonus':bonus}, 'research':research, 'control':random_control,
            'difference_mean_main_matches':research['mean_main_matches']-random_control['mean_main_matches'],
            'target_hit': bool(research['first'] or research['second']),
            'fair_draw_reference':{'mean_main_matches_per_ticket':0.8,
                 'rank2_per_ticket':6/comb(45,6), 'rank2_or_better_per_disjoint_5':35/comb(45,6)},
            'interpretation':'One round is descriptive only; not evidence of increased odds. Virtual tickets only.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registration', type=Path)
    parser.add_argument('--draws', type=Path, help='CSV with independently verified official result')
    parser.add_argument('--output', type=Path, help='New settlement file; overwrite prohibited')
    parser.add_argument('--source-confirmed', action='store_true', help='Operator confirms CSV was checked against official draw')
    args = parser.parse_args()
    r = json.loads(args.registration.read_text(encoding='utf-8'))
    validate_registration(r)
    if args.draws is None:
        print(json.dumps({'round':r['round'], 'registration_sha256':r['registration_sha256'], 'status':'valid registration, actual result pending'}, ensure_ascii=False))
        return
    if not args.output or not args.source_confirmed:
        parser.error('Scoring requires --output and --source-confirmed after official verification')
    if datetime.now(timezone.utc) < datetime.fromisoformat(r['settlement_not_before_utc'].replace('Z','+00:00')):
        parser.error('Cannot settle before the registered settlement time')
    main_numbers, bonus = read_result(args.draws, r['round'], r['draw_date_kst'])
    result = evaluate(r, main_numbers, bonus)
    result.update({'settled_at_utc':datetime.now(timezone.utc).isoformat(),
                   'official_source_url':'https://www.dhlottery.co.kr/lt645/result',
                   'input_csv_sha256':hashlib.sha256(args.draws.read_bytes()).hexdigest(),
                   'source_confirmation':'operator confirmed; not authenticated by program'})
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
