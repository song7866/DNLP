"""Join post-evaluation error evidence to the annotators' first choices."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INTERPRETATIONS = {
    "ynat-v1_dev_00067": "핵심 사건은 반복된 허위 신고이고, 주석자 세 명 모두 사회를 골랐다. 모델에서는 ‘성희롱’보다 ‘욕’ 한 글자가 두 분야의 점수 차이에 더 크게 작용했다.",
    "ynat-v1_dev_00000": "융자와 이사비의 허용 기준을 함께 다룬다. 금액과 금융 용어가 경제 쪽 점수를 높였고, 주석자 한 명도 경제를 골랐다.",
    "ynat-v1_dev_00001": "충전소 입지 규제에 관한 건의다. ‘규제개혁’은 오히려 정답인 사회 쪽으로 작용했고 ‘멀리’, ‘하나’, ‘더’가 정치 쪽으로 작용했다. 규제라는 단어 하나로 오분류를 설명하기 어렵다.",
    "ynat-v1_dev_00064": "핵심 행동은 정부의 여행 자제 요청이다. 목적지 세 나라의 이름은 모두 세계 쪽 점수를 높였다. 한 명의 주석자도 세계를 첫 선택으로 봤다.",
    "ynat-v1_dev_00034": "기숙사 건축 허가를 다룬 뉴스다. 모델에서는 시설의 용도를 가리키는 표현보다 ‘5년만에’가 IT과학 쪽의 큰 단서로 잡혔다.",
    "ynat-v1_dev_00099": "기업의 대표 선임은 경제 뉴스이지만 인사 발표의 제목 형식은 다른 분야에서도 쓰인다. ‘대표이사’, ‘선임’, ‘신규’가 모두 사회 쪽으로 작용했다.",
    "ynat-v1_dev_00138": "‘전시회’는 생활문화 쪽 점수를 높였지만 ‘수상작’과 기업명은 사회 쪽으로 작용했다. 주석자 세 명은 모두 전시라는 행사 성격을 골랐다.",
    "ynat-v1_dev_00232": "공식 정답은 정치다. ‘특검팀’, ‘수사’처럼 수사 절차를 직접 가리키는 단어들은 사회 쪽에 유리했다. 주석자 사이에서도 정치와 사회로 의견이 나뉘었다.",
    "ynat-v1_dev_00219": "메신저의 사진·메모 정리 기능을 소개하는 제목이다. ‘사진’은 사회 쪽 점수에 기여했다. 일반적인 명사와 서비스 기능을 나타내는 표현의 관계가 중요한 사례다.",
    "ynat-v1_dev_00307": "주석자 세 명은 택배기사를 다룬 이 제목을 모두 사회로 분류했다. 모델에는 문구 ‘끝내’, ‘못한’이 스포츠에 유리하게 작용했다.",
}


def main():
    with (ROOT / ".cache/test_errors_full.csv").open(encoding="utf-8", newline="") as f:
        errors = list(csv.DictReader(f))
    raw = json.loads((ROOT / ".cache/ynat-v1.1_dev.json").read_text(encoding="utf-8"))
    votes = {r["guid"]: Counter(r["annotations"]["annotations"]["first-scope"]) for r in raw}
    by_pair = defaultdict(list)
    for row in errors:
        by_pair[row["gold"], row["prediction"]].append(row)
    with_vote = sum(votes[r["guid"]][r["prediction"]] > 0 for r in errors)
    lines = [
        "# 틀린 제목 10개에서 본 단서",
        "",
        f"시험 오답 {len(errors):,}건에서 정답→예측 조합을 빈도순으로 정렬했다. 상위 열 조합마다 원본 ID가 가장 이른 사례 한 개를 골랐다. 따라서 아래 예시는 자주 일어난 혼동을 보여주며, 일곱 분야를 균등하게 대표하는 표본은 아니다.",
        "",
        f"오답 중 {with_vote:,}건에서는 주석자 한 명 이상이 모델 예측을 첫 번째 분야로 선택했다. 공식 정답은 그대로 두고, 어떤 제목에서 사람의 판단도 나뉘었는지 해석할 때만 이 정보를 사용했다.",
        "",
        "각 단서 옆 수치는 그 단어의 TF-IDF 값에 두 분야의 분류 가중치 차이(예측 분야 − 정답 분야)를 곱한 값이다. 양수는 예측 분야에, 음수는 정답 분야에 유리한 기여를 뜻한다. 아래에는 각 방향에서 절댓값이 큰 단어를 최대 세 개씩 표시했다. 전체 분류 점수에는 절편도 들어간다.",
    ]
    sorted_pairs = sorted(by_pair.items(), key=lambda item: (-len(item[1]), item[0]))
    for index, ((gold, predicted), cases) in enumerate(sorted_pairs[:10], start=1):
        row = min(cases, key=lambda r: r["guid"])
        guid = row["guid"]
        count_by_label = ", ".join(f"{k} {v}명" for k, v in votes[guid].most_common())
        lines.extend([
            "", f"## {index}. {row['title']}", "",
            f"- 원본 ID `{guid}` · 정답 **{gold}** → 예측 **{predicted}** · 같은 조합 {len(cases):,}건",
            f"- 주석자 첫 선택은 {count_by_label}.",
            f"- 예측 분야 쪽 기여 | {row['evidence_for_prediction'].replace('; ', ', ') or '해당 단어 없음'}",
            f"- 정답 분야 쪽 기여 | {row['evidence_for_gold'].replace('; ', ', ') or '해당 단어 없음'}",
        ])
        if guid in INTERPRETATIONS:
            lines.append(f"- {INTERPRETATIONS[guid]}")
    lines.extend([
        "", "제목과 주석의 출처는 연합뉴스 및 KLUE YNAT v1.1이다. 원본 제목의 일부를 발췌하고 모델 점수와 해석을 덧붙였다. [KLUE 원본](https://github.com/KLUE-benchmark/KLUE/tree/3efd98708a40ff49251fddde35453f8fbb11f536/klue_benchmark/ynat-v1.1) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
    ])
    (ROOT / "results/errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
