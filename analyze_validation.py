"""Summarize how the selected classifier performs on different validation titles."""
import csv
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def write_validation_slices():
    with (RESULTS / "validation_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    groups = {
        "제목 길이": {"4토큰 이하": [], "5–7토큰": [], "8토큰 이상": []},
        "미등록 토큰 포함 여부": {"없음": [], "1개 이상": []},
    }
    for row in rows:
        length = int(row["n_tokens"])
        length_group = "4토큰 이하" if length <= 4 else "8토큰 이상" if length >= 8 else "5–7토큰"
        groups["제목 길이"][length_group].append(row)
        unknown_group = "1개 이상" if int(row["n_unk"]) > 0 else "없음"
        groups["미등록 토큰 포함 여부"][unknown_group].append(row)

    with (RESULTS / "validation_slices.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["breakdown", "group", "n", "correct", "accuracy"])
        for breakdown, values in groups.items():
            for group, members in values.items():
                count = len(members)
                correct = sum(row["prediction"] == row["gold"] for row in members)
                accuracy = f"{correct / count:.6f}" if count else ""
                writer.writerow([breakdown, group, count, correct, accuracy])


if __name__ == "__main__":
    write_validation_slices()
