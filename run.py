# 세 모델을 학습하고 점수를 비교한다.
import hashlib
import platform

import joblib
import numpy as np
import scipy
import sklearn

from src.data import CACHE, DETAILS, RESULTS, ROOT, load_json, prepare_splits, save_csv, save_json, tokenize
from src.errors import save_error_report
from src.evaluation import evaluate_models, save_split_report, save_test_report, save_validation_report
from src.model import UNK, fit, make_vocabulary, predict_examples


def save_model_and_demo(model, splits):
    demo_path = ROOT / "examples" / "demo.json"
    entries = load_json(demo_path)
    source_titles = {tuple(row["words"]) for rows in splits.values() for row in rows}
    if any(tuple(tokenize(entry["title"])) in source_titles for entry in entries):
        raise ValueError("시연 입력이 실험 데이터의 제목과 겹침")

    path = CACHE / "model.joblib"
    joblib.dump(model, path, compress=3)
    reloaded = joblib.load(path)
    rows = predict_examples(reloaded, entries)
    assert rows == predict_examples(model, entries)
    assert rows[::-1] == predict_examples(reloaded, entries[::-1])
    for entry, row in zip(entries, rows):
        entry["prediction"] = row["prediction"]
    save_json(demo_path, entries)


def main():
    config = load_json(ROOT / "config.json")
    labels = config["labels"]
    RESULTS.mkdir(exist_ok=True)
    DETAILS.mkdir(parents=True, exist_ok=True)
    splits, audit = prepare_splits(config)
    train, valid, test = splits["train"], splits["validation"], splits["test"]
    print(f"학습 {len(train):,}건 / 검증 {len(valid):,}건 / 시험 {len(test):,}건", flush=True)

    vocab = make_vocabulary(train, config["min_document_frequency"])
    save_json(ROOT / "vocab.json", vocab)
    save_split_report(splits, audit, labels, vocab)
    models = {name: fit(train, vocab, name, config) for name in ("A", "B", "C")}

    valid_predictions, valid_scores = evaluate_models(models, valid, "validation", labels)
    selected = max(valid_scores, key=lambda row: row["macro_f1"])["model"]
    model = models[selected]
    n_tokens, n_unk = save_validation_report(valid, valid_predictions, selected, vocab)

    # 모델은 검증 점수로 고르고, 시험 점수는 마지막에 확인한다.
    test_predictions, test_scores = evaluate_models(models, test, "test", labels)
    scores = valid_scores + test_scores
    save_csv(RESULTS / "metrics.csv", scores)
    save_test_report(test, test_predictions[selected], labels)
    n_errors = save_error_report(model, test, test_predictions[selected], config["data_revision"])
    save_model_and_demo(model, splits)

    majority = models["A"]["classifier"]
    summary = {
        "audit": audit, "selected": selected, "metrics": scores,
        "word_types_in_training": len({word for row in train for word in row["words"]}),
        "word_vocab_size_including_unk": len(vocab),
        "feature_counts": {name: len(m["vectorizer"].vocabulary_) if name != "A" else 0
                           for name, m in models.items()},
        "majority_label": str(majority.classes_[np.argmax(majority.class_prior_)]),
        "validation_word_tokens": n_tokens, "validation_unk_tokens": n_unk,
        "validation_word_oov": n_unk / n_tokens,
        "test_errors": n_errors, "test_correct": len(test) - n_errors,
        "split_manifest_sha256": hashlib.sha256((DETAILS / "splits.csv").read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
    }
    save_json(DETAILS / "run_summary.json", summary)
    save_json(RESULTS / "summary.json", {
        "dataset": "KLUE YNAT v1.1",
        "official_raw": audit["official_raw"], "excluded": audit["removed"],
        "split_sizes": audit["sizes"],
        "tokenizer": "NFKC, casefold, contiguous letters or digits",
        "minimum_training_documents_per_word": config["min_document_frequency"],
        "word_vocab_size_including_unk": len(vocab), "unknown_word_id": vocab[UNK],
        "validation_word_tokens": n_tokens, "validation_unk_tokens": n_unk,
        "validation_word_oov": n_unk / n_tokens, "selected": selected,
        "test_correct": len(test) - n_errors, "test_errors": n_errors,
    })
    print(f"선택 모델 {selected} | 시험 정답 {len(test) - n_errors:,} / {len(test):,}")
    print(f"모델별 정확도와 macro-F1 → {RESULTS / 'metrics.csv'}")


if __name__ == "__main__":
    main()
