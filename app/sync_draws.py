from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from research import DEFAULT_DRAWS, DEFAULT_STATE, load_state, read_draws, save_state

BASE = "https://www.dhlottery.co.kr/lt645"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LottoMinute/3.0)",
           "Referer": "https://www.dhlottery.co.kr/lt645/result"}


def get_json(url: str) -> dict:
    request = Request(url, headers=HEADERS)
    with urlopen(request, timeout=15) as response:
        if "application/json" not in response.headers.get("Content-Type", ""):
            raise RuntimeError("동행복권 응답이 JSON이 아닙니다. 이번 동기화를 중단합니다.")
        return json.loads(response.read().decode("utf-8"))


def normalize(item: dict) -> dict:
    main = sorted(int(item[f"tm{i}WnNo"]) for i in range(1, 7))
    bonus = int(item["bnsWnNo"])
    if len(set(main + [bonus])) != 7 or not all(1 <= n <= 45 for n in main + [bonus]):
        raise ValueError(f"제{item.get('ltEpsd')}회 결과 번호가 유효하지 않습니다.")
    return {"round": int(item["ltEpsd"]), "date": str(item["ltRflYmd"]),
            "main": main, "bonus": bonus}


def sync(draw_path: Path = DEFAULT_DRAWS, state_path: Path = DEFAULT_STATE) -> dict:
    state = load_state(state_path)
    draws = read_draws(draw_path, state.get("new_draws", []))
    latest = get_json(f"{BASE}/selectPstLt645Info.do")["data"]["list"][0]
    latest_no = int(latest["ltEpsd"])
    existing = {d["round"] for d in draws}
    added = []
    while max(existing) < latest_no:
        cursor = min(latest_no, max(existing) + 5)
        query = urlencode({"srchDir": "center", "srchLtEpsd": cursor})
        payload = get_json(f"{BASE}/selectPstLt645InfoNew.do?{query}")
        before = len(existing)
        for item in payload["data"]["list"]:
            draw = normalize(item)
            if max(existing) < draw["round"] <= latest_no and draw["round"] not in existing:
                added.append(draw)
                existing.add(draw["round"])
        if len(existing) == before and max(existing) < latest_no:
            raise RuntimeError("동행복권 응답에서 새 회차를 찾지 못했습니다. 체크포인트를 보존합니다.")
    state["new_draws"] = sorted(state.get("new_draws", []) + added,
                                 key=lambda draw: draw["round"])
    state["draw_sync_at"] = latest.get("ltRflYmd")
    state["api_latest_round"] = latest_no
    save_state(state_path, state)
    return {"api_latest_round": latest_no, "added_rounds": [d["round"] for d in added],
            "local_latest_round": max(existing)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=Path, default=DEFAULT_DRAWS)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args()
    print(json.dumps(sync(args.draws, args.state), ensure_ascii=False))

