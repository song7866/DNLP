from collections import Counter

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import DETAILS, RESULTS, save_csv, save_json
from .model import predict

MODEL_DESCRIPTIONS = {
    "A": "최빈 분야 기준선",
    "B": "단어 TF-IDF + 선형 SVM",
    "C": "단어 및 인접 단어 쌍 TF-IDF + 선형 SVM",
}


def evaluate_models(models, rows, split, labels):
    titles = [row["title"] for row in rows]
    gold = [row["gold"] for row in rows]
    predictions = {}
    scores = []
    for name, model in models.items():
        predicted = predict(model, titles)
        predictions[name] = predicted
        scores.append({
            "split": split, "model": name, "model_description": MODEL_DESCRIPTIONS[name],
            "n": len(gold),
            "accuracy": accuracy_score(gold, predicted),
            "macro_f1": f1_score(gold, predicted, labels=labels, average="macro", zero_division=0),
        })
    return predictions, scores


def token_examples(rows, vocab):
    examples = []
    for row in rows:
        words = row["words"]
        if not (3 <= len(words) <= 5 and len(row["title"]) <= 27):
            continue
        ids = [vocab.get(word, 0) for word in words]
        # 두 번째 예시에는 미등록 단어(ID 0)가 있는 제목을 사용함
        if not examples and 0 in ids:
            continue
        if len(examples) == 1 and 0 not in ids:
            continue
        examples.append({"guid": row["guid"], "title": row["title"], "tokens": words, "ids": ids})
        if len(examples) == 3:
            break
    return examples


def save_split_report(splits, audit, labels, vocab):
    manifest = (
        {"guid": row["guid"], "split": split, "group": row["group"]}
        for split, rows in splits.items() for row in rows
    )
    save_csv(DETAILS / "splits.csv", manifest, ["guid", "split", "group"])
    counts = [
        {"split": split, "label": label, "n": audit["label_counts"][split][label]}
        for split in splits for label in labels
    ]
    save_csv(DETAILS / "label_counts.csv", counts)
    save_json(RESULTS / "token_examples.json", token_examples(splits["validation"], vocab))


def save_validation_report(rows, predictions, selected, vocab):
    records = []
    slices = {
        "제목 길이": {"4토큰 이하": [], "5–7토큰": [], "8토큰 이상": []},
        "미등록 토큰 포함 여부": {"없음": [], "1개 이상": []},
    }
    paired = Counter()

    for index, row in enumerate(rows):
        gold = row["gold"]
        words = row["words"]
        unknown = sum(word not in vocab for word in words)
        predicted = {f"pred_{name}": outputs[index] for name, outputs in predictions.items()}
        guess = predictions[selected][index]
        records.append({
            "guid": row["guid"], "gold": gold, "prediction": guess,
            "n_tokens": len(words), "n_unk": unknown, **predicted,
        })
        paired[predicted["pred_B"] == gold, predicted["pred_C"] == gold] += 1

        if len(words) <= 4:
            length_group = "4토큰 이하"
        elif len(words) <= 7:
            length_group = "5–7토큰"
        else:
            length_group = "8토큰 이상"
        slices["제목 길이"][length_group].append(guess == gold)
        slices["미등록 토큰 포함 여부"]["1개 이상" if unknown else "없음"].append(guess == gold)

    save_csv(DETAILS / "validation_predictions.csv", records)
    pair_counts = [
        {"B_correct": b, "C_correct": c, "n_titles": paired[b, c]}
        for b in (True, False) for c in (True, False)
    ]
    save_csv(DETAILS / "validation_pair.csv", pair_counts)
    slice_counts = []
    for breakdown, groups in slices.items():
        for group, matches in groups.items():
            n = len(matches)
            correct = sum(matches)
            slice_counts.append({
                "breakdown": breakdown, "group": group, "n": n, "correct": correct,
                "accuracy": f"{correct / n:.6f}" if n else "",
            })
    save_csv(DETAILS / "validation_slices.csv", slice_counts)
    return sum(row["n_tokens"] for row in records), sum(row["n_unk"] for row in records)


def save_test_report(rows, predictions, labels):
    gold = [row["gold"] for row in rows]
    records = [
        {"guid": row["guid"], "gold": row["gold"], "prediction": predicted}
        for row, predicted in zip(rows, predictions)
    ]
    save_csv(DETAILS / "test_predictions.csv", records)
    save_csv(DETAILS / "test_errors.csv", (r for r in records if r["gold"] != r["prediction"]),
             ["guid", "gold", "prediction"])
    scores = classification_report(gold, predictions, labels=labels, output_dict=True, zero_division=0)
    save_csv(DETAILS / "per_class.csv", [{"label": label, **scores[label]} for label in labels])
    matrix = confusion_matrix(gold, predictions, labels=labels)
    save_csv(RESULTS / "confusion.csv", [
        {"gold": label, **dict(zip(labels, counts))} for label, counts in zip(labels, matrix)
    ])
