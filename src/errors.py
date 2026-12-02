"""시험 후 실제 오답 10건의 단어별 기여도와 주석자 선택을 대조."""
from collections import Counter, defaultdict

from .data import CACHE, RESULTS, load_source, save_csv
from .model import evidence, transform


# Observations for the ten cases picked by the rule in save_error_report().
INTERPRETATIONS = {
    "ynat-v1_dev_00067": "반복된 허위 신고를 다룬 제목. ‘성희롱’보다 ‘욕’이 두 분야의 점수 차이에 크게 작용했음.",
    "ynat-v1_dev_00000": "융자와 이사비의 허용 기준을 다뤘음. ‘무이자’와 ‘5억원’이 경제 쪽 점수를 높였고, 주석자 한 명도 경제를 선택했음.",
    "ynat-v1_dev_00001": "충전소 입지 규제를 다뤘음. ‘규제개혁’은 정답인 사회 쪽에, ‘멀리’와 ‘하나’는 정치 쪽에 기여했음.",
    "ynat-v1_dev_00064": "정부의 여행 자제 요청을 다룬 제목. 목적지 세 나라의 이름이 모두 세계 쪽 점수를 높였음.",
    "ynat-v1_dev_00034": "기사의 주제는 기숙사 건축 허가. ‘5년만에’가 IT과학 쪽 점수를 높였음.",
    "ynat-v1_dev_00099": "기업 대표 선임을 다룬 경제 기사. ‘대표이사’, ‘선임’, ‘신규’가 모두 사회 쪽 점수를 높였음.",
    "ynat-v1_dev_00138": "‘전시회’는 생활문화 쪽 점수를 높였음. 반면 ‘수상작’과 기업명은 사회 쪽에 기여했음.",
    "ynat-v1_dev_00232": "공식 정답은 정치. ‘특검팀’과 ‘수사’가 사회 쪽에 기여했고 주석자 사이에서도 정치와 사회로 선택이 갈렸음.",
    "ynat-v1_dev_00219": "메신저의 사진·메모 정리 기능을 소개한 제목. ‘사진’이 사회 쪽으로 작용했고, 모델은 서비스 기능을 구분하지 못했음.",
    "ynat-v1_dev_00307": "택배기사를 다룬 제목을 세 주석자 모두 사회로 분류했음. ‘끝내’와 ‘못한’은 스포츠 쪽에 기여했음.",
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


def save_error_report(model, test, predicted, revision):
    errors = collect_errors(model, test, predicted)
    save_csv(CACHE / "test_errors_full.csv", errors, [
        "guid", "title", "gold", "prediction", "evidence_for_prediction", "evidence_for_gold",
    ])
    # Annotator choices enter the analysis only after the predictions are final.
    raw = load_source("dev", revision)
    votes = {r["guid"]: Counter(r["annotations"]["annotations"]["first-scope"]) for r in raw}
    by_pair = defaultdict(list)
    for row in errors:
        by_pair[row["gold"], row["prediction"]].append(row)
    with_vote = sum(votes[r["guid"]][r["prediction"]] > 0 for r in errors)
    sorted_pairs = sorted(by_pair.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    lines = [
        "# 오답 10건 분석", "",
        f"시험 오답 {len(errors):,}건에서 가장 잦은 혼동 조합 10개를 골랐음. "
        "각 조합에서 원본 ID가 가장 이른 제목 한 건을 확인했음.", "",
        f"오답 중 {with_vote:,}건은 주석자 한 명 이상이 모델과 같은 분야를 첫 번째로 골랐음. "
        "주석자 선택은 사후 해석에만 사용했음.", "",
        "단어별 기여는 TF-IDF에 ‘예측 분야 가중치 − 정답 분야 가중치’를 곱한 값. "
        "각 방향에서 기여도가 큰 단어를 최대 3개씩 표시했음. 최종 점수에는 절편도 포함됨.",
    ]
    for i, ((gold, guess), cases) in enumerate(sorted_pairs[:10], start=1):
        case = min(cases, key=lambda row: row["guid"])
        guid = case["guid"]
        choices = ", ".join(f"{label} {n}명" for label, n in votes[guid].most_common())
        lines.extend([
            "", f"## {i}. {case['title']}", "",
            f"- 원본 ID `{guid}` · 정답 **{gold}** → 예측 **{guess}** · 같은 조합 {len(cases):,}건",
            f"- 주석자 첫 선택 · {choices}",
            f"- 예측 분야 쪽 기여 · {format_evidence(case['evidence_for_prediction'])}",
            f"- 정답 분야 쪽 기여 · {format_evidence(case['evidence_for_gold'])}",
        ])
        if guid in INTERPRETATIONS:
            lines.append(f"- {INTERPRETATIONS[guid]}")
    lines.extend([
        "", "연합뉴스 제목과 KLUE YNAT v1.1 주석을 발췌해 모델 점수와 해석을 덧붙였음. "
        f"[KLUE 원본](https://github.com/KLUE-benchmark/KLUE/tree/{revision}/klue_benchmark/ynat-v1.1)"
        " · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
    ])
    (RESULTS / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(errors)
