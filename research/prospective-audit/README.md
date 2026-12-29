# 추첨 전 등록한 가상 5세트 성적표

2026-12-29 기준. 목표는 한 세트에서 2등 이상이다. 1255·1256회 각 5세트에서 연구군과 대조군 모두 1~5등에 해당하는 조합은 0건이었다. 실제 구매와 지출은 없다.

|회차|연구군 본번호 일치 수|대조군 본번호 일치 수|연구군 평균|대조군 평균|
|---|---|---|---:|---:|
|1255|0, 1, 1, 1, 0|2, 1, 0, 0, 1|0.6|0.8|
|1256|2, 1, 0, 0, 0|0, 1, 2, 1, 1|0.6|1.0|
|1257|미채점|미채점|—|—|

1255회는 생성 모델이 확정되지 않은 기존 고정본, 1256회는 V5.17 등록본이다. 두 회차는 서로 다른 연구 기록이며 V8~V9의 독립 실적으로 귀속하지 않는다. 1256회 연구군의 보너스는 본번호 한 개를 맞힌 두 번째 세트에 들어 있었다. 1257회는 2027년 1월 2일 21시 30분 한국시간 이후 결과 확인 시 채점한다.

## 원본 보존

- [1255회 등록 원본](https://github.com/gusehsp/LottoMinute-V3-Cloud/blob/a5be863497d52c5d08b0ecb33c487befbd75729c/research/prospective/round_1255.json) · 2026-12-18T11:28:26Z
- [1256회 등록 원본](https://github.com/gusehsp/LottoMinute-V3-Cloud/blob/734584556c860cb354b43b0030c4ab278e4190c8/research/prospective/round_1256.json) · 2026-12-19T13:08:03Z
- [1257회 등록 원본](https://github.com/gusehsp/LottoMinute-V3-Cloud/blob/93418f034410ace8a1454b1dde50676b732043d8/research/prospective/round_1257.json) · 2026-12-26T14:35:09Z

각 등록 커밋과 v5-research-fusion의 해당 파일 Git blob 일치를 확인했다. 등록 시각은 저장소 커밋 기록 기준이다. runtime-state의 자동 생성 조합과 사후 백테스트는 제외했다. registered.json은 원본에서 채점 필드를 추출한 사본이다. 결과는 저장소의 verified_draw_1255.csv 및 verified_draw_1256.csv와 대조했다. [1255회 결과](https://www.yna.co.kr/view/AKR20261219059900002) · [1256회 결과](https://www.yna.co.kr/view/AKR20261226050100002)

Python 3.13에서 `python research/prospective-audit/audit.py`로 재현한다. score.json에 보너스, 최고 일치 수와 등수별 채점 내역을 기록했다. 미확정 결과는 비워 둔다. 이번 기록은 스냅샷이며 자동 갱신을 추가하지 않았다.