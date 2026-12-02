from collections import Counter, defaultdict
from itertools import islice

from .data import CACHE, RESULTS, load_source, save_csv
from .model import evidence, transform


# 제목에서 읽을 수 있는 기사 맥락만 기록하고, 모델에 대한 설명은 실행 결과로 생성함
TITLE_CONTEXT = {
    "ynat-v1_dev_00074": "구직 활동을 두 단어로만 표현해 기사 배경을 알기 어려움.",
    "ynat-v1_dev_00000": "무이자 융자와 이사비 지원에 서로 다른 기준이 적용된 사례임.",
    "ynat-v1_dev_00001": "산업 단체가 수소충전소 입지 규제 개선을 건의한 내용임.",
    "ynat-v1_dev_00034": "대학 기숙사를 늘리기 위한 건축 허가 소식임.",
    "ynat-v1_dev_00099": "철강 회사의 신임 대표이사 선임을 다룸.",
    "ynat-v1_dev_00138": "항공사가 주최한 여행사진 공모전 수상작 전시회 소식임.",
    "ynat-v1_dev_00041": "완도 낚시터의 쓰레기 투기 문제와 이를 줄이기 위한 양심신호등이 함께 언급됨.",
    "ynat-v1_dev_00236": "지방자치단체의 청년 지원 정책에 대한 정치권의 비판을 다룸.",
    "ynat-v1_dev_00212": "등교를 다시 하기까지 걸린 기간만 밝힌 짧은 제목임.",
    "ynat-v1_dev_00002": "코로나19를 대상으로 항응고제 성분의 효과를 확인한 세포실험 소식임.",
}


def collect_errors(model, rows, predicted):
    indices = [i for i, label in enumerate(predicted) if label != rows[i]["gold"]]
    features = transform(model, [rows[i]["title"] for i in indices]) if indices else []
    names = model["vectorizer"].get_feature_names_out() if model["kind"] != "A" else []
    label_index = {label: i for i, label in enumerate(model["classifier"].classes_)}
    errors = []
    for feature_row, i in zip(features, indices):
        row = rows[i]
        positive, negative = evidence(model, feature_row, predicted[i], row["gold"], names, label_index)
        errors.append({
            "guid": row["guid"], "title": row["title"], "gold": row["gold"], "prediction": predicted[i],
            "evidence_for_prediction": positive, "evidence_for_gold": negative,
        })
    return errors


def format_evidence(value):
    return value.replace("; ", ", ").replace("<UNK>", "`<UNK>`") or "해당 단어 없음"


def explain_case(case, kind, votes):
    guess = case["prediction"]
    parts = [TITLE_CONTEXT.get(case["guid"], "")]
    if kind == "A":
        parts.append(f"모델 A는 모든 제목에 학습 최빈 분야인 {guess}를 예측함.")
    else:
        feature = case["evidence_for_prediction"].partition(" (")[0]
        if feature:
            feature = feature.replace("<UNK>", "미등록어")
            parts.append(f"예측 분야인 {guess}에 가장 유리하게 작용한 특징은 ‘{feature}’임.")
        else:
            parts.append(f"관측된 특징 중 {guess} 쪽에 유리한 항목이 없었음. 최종 점수에는 절편도 반영됨.")
    if votes[guess] and votes[case["gold"]]:
        parts.append("주석자의 첫 선택도 두 분야로 갈렸음.")
    return " ".join(part for part in parts if part)


def save_error_report(model, test, predicted, revision):
    errors = collect_errors(model, test, predicted)
    save_csv(CACHE / "test_errors_full.csv", errors, [
        "guid", "title", "gold", "prediction", "evidence_for_prediction", "evidence_for_gold",
    ])
    # 주석자가 고른 분야는 예측이 끝난 뒤 오답 분석에만 사용함
    raw = load_source("dev", revision)
    votes = {r["guid"]: Counter(r["annotations"]["annotations"]["first-scope"]) for r in raw}
    by_pair = defaultdict(list)
    for row in errors:
        by_pair[row["gold"], row["prediction"]].append(row)
    with_vote = sum(votes[r["guid"]][r["prediction"]] > 0 for r in errors)
    sorted_pairs = sorted(by_pair.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    # 먼저 서로 다른 혼동을 보여 주고, 조합이 열 개 미만이면 같은 조합의 다음 사례도 포함함
    for _, cases in sorted_pairs:
        cases.sort(key=lambda row: row["guid"])
    selection = [cases[0] for _, cases in sorted_pairs[:10]]
    if len(selection) < 10:
        remaining = (row for _, cases in sorted_pairs for row in cases[1:])
        selection.extend(islice(remaining, 10 - len(selection)))
    lines = [
        f"# 오답 {len(selection)}건 분석", "",
        f"시험 오답 {len(errors):,}건에서 혼동이 잦은 조합을 우선해 {len(selection)}건을 골랐음. "
        "각 조합에서는 원본 ID순으로 선택했음.", "",
        f"오답 중 {with_vote:,}건은 주석자 한 명 이상이 모델과 같은 분야를 첫 번째로 골랐음. "
        "주석자 선택은 사후 해석에만 사용했음.",
    ]
    if model["kind"] != "A":
        lines.extend(["", "특징별 기여는 TF-IDF에 ‘예측 분야 가중치 − 정답 분야 가중치’를 곱한 값. "
                      "각 방향에서 기여도가 큰 특징을 최대 3개씩 표시했음. 최종 점수에는 절편도 포함됨."])
    for i, case in enumerate(selection, start=1):
        guid = case["guid"]
        gold, guess = case["gold"], case["prediction"]
        pair_count = len(by_pair[gold, guess])
        choices = ", ".join(f"{label} {n}명" for label, n in votes[guid].most_common())
        lines.extend([
            "", f"## {i}. {case['title']}", "",
            f"- 원본 ID `{guid}` · 정답 **{gold}** → 예측 **{guess}** · 같은 조합 {pair_count:,}건",
            f"- 주석자 첫 선택 · {choices}",
        ])
        if model["kind"] != "A":
            lines.append(f"- 예측 분야 쪽 기여 · {format_evidence(case['evidence_for_prediction'])}")
            lines.append(f"- 정답 분야 쪽 기여 · {format_evidence(case['evidence_for_gold'])}")
        lines.append(f"- {explain_case(case, model['kind'], votes[guid])}")
    lines.extend([
        "", "연합뉴스 제목과 KLUE YNAT v1.1 주석을 발췌해 모델 점수와 해석을 덧붙였음. "
        f"[KLUE 원본](https://github.com/KLUE-benchmark/KLUE/tree/{revision}/klue_benchmark/ynat-v1.1)"
        " · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
    ])
    (RESULTS / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(errors)
