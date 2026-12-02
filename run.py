"""Reproduce the fixed YNAT splits, ablation, error records and classroom demo."""
from collections import Counter
import hashlib
import platform

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import CACHE, RESULTS, ROOT, load_json, prepare_splits, save_csv, save_json, tokenize
from model import UNK, evidence, fit, make_vocabulary, transform
from predict import demo


def write_rows(name, rows):
    save_csv(RESULTS / name, rows, list(rows[0]))


def metrics(split, kind, gold, predicted, labels):
    return {"split": split, "model": kind, "n": len(gold),
            "accuracy": accuracy_score(gold, predicted),
            "macro_f1": f1_score(gold, predicted, labels=labels, average="macro", zero_division=0)}


def token_examples(rows, vocab):
    output = []
    for row in rows:
        if not (3 <= len(row["words"]) <= 5 and len(row["title"]) <= 27):
            continue
        ids = [vocab.get(w, 0) for w in row["words"]]
        # Include a known-only and an unknown-containing real validation example.
        if (not output and 0 in ids) or (len(output) == 1 and 0 not in ids):
            continue
        output.append({"guid": row["guid"], "title": row["title"], "tokens": row["words"], "ids": ids})
        if len(output) == 3:
            break
    return output


def main():
    config = load_json(ROOT / "config.json")
    labels = config["labels"]
    RESULTS.mkdir(exist_ok=True)
    splits, audit = prepare_splits(config)
    print("Clean split sizes:", audit["sizes"], flush=True)
    write_rows("splits.csv", [{"guid": r["guid"], "split": name, "group": r["group"]}
                              for name, rows in splits.items() for r in rows])
    train, valid, test = (splits[k] for k in ("train", "validation", "test"))
    vocab = make_vocabulary(train, config["min_document_frequency"])
    save_json(ROOT / "vocab.json", vocab)
    examples = token_examples(valid, vocab)
    save_json(RESULTS / "token_examples.json", examples)
    count_tables = []
    for name, rows in splits.items():
        for label in labels:
            count_tables.append({"split": name, "label": label, "n": audit["label_counts"][name][label]})
    write_rows("label_counts.csv", count_tables)
    models, validation_preds, scores = {}, {}, []
    for kind in ("A", "B", "C"):
        model = fit(train, vocab, kind, config)
        models[kind] = model
        xval = transform(model, [r["title"] for r in valid])
        pred = model["classifier"].predict(xval)
        validation_preds[kind] = pred
        row = metrics("validation", kind, [r["gold"] for r in valid], pred, labels)
        scores.append(row)
        print("Validation", kind, row["macro_f1"], flush=True)

    selected = max(scores, key=lambda r: r["macro_f1"])["model"]
    selected_model = models[selected]
    validation_output = []
    for i, row in enumerate(valid):
        validation_output.append({"guid": row["guid"], "gold": row["gold"],
                                  "prediction": validation_preds[selected][i], "n_tokens": len(row["words"]),
                                  "n_unk": sum(w not in vocab for w in row["words"]),
                                  **{f"pred_{k}": predictions[i] for k, predictions in validation_preds.items()}})
    write_rows("validation_predictions.csv", validation_output)
    n_tokens = sum(row["n_tokens"] for row in validation_output)
    n_unk = sum(row["n_unk"] for row in validation_output)

    # The selection above is final before opening any test metric. All three
    # prespecified models are scored together in one final comparison.
    gold = np.array([r["gold"] for r in test])
    selected_x = terminal_predictions = None
    for kind, model in models.items():
        xtest = transform(model, [r["title"] for r in test])
        pred = model["classifier"].predict(xtest)
        scores.append(metrics("test", kind, gold, pred, labels))
        if kind == selected:
            selected_x, terminal_predictions = xtest, pred
    yhat = terminal_predictions
    write_rows("metrics.csv", scores)
    class_report = classification_report(gold, yhat, labels=labels, output_dict=True, zero_division=0)
    write_rows("per_class.csv", [{"label": label, **class_report[label]} for label in labels])
    cm = confusion_matrix(gold, yhat, labels=labels)
    write_rows("confusion.csv", [{"gold": label, **dict(zip(labels, row))} for label, row in zip(labels, cm)])
    feature_names = (selected_model["vectorizer"].get_feature_names_out()
                     if selected != "A" else [])
    label_index = {label: i for i, label in enumerate(selected_model["classifier"].classes_)}
    errors = []
    for i in np.flatnonzero(yhat != gold):
        e_for, e_against = evidence(selected_model, selected_x[i], yhat[i], gold[i], feature_names, label_index)
        errors.append({"guid": test[i]["guid"], "title": test[i]["title"], "gold": gold[i], "prediction": yhat[i],
                       "evidence_for_prediction": e_for, "evidence_for_gold": e_against})
    save_csv(CACHE / "test_errors_full.csv", errors,
             ("guid", "title", "gold", "prediction", "evidence_for_prediction", "evidence_for_gold"))
    save_csv(RESULTS / "test_errors.csv",
             ({k: row[k] for k in ("guid", "gold", "prediction")} for row in errors),
             ("guid", "gold", "prediction"))
    # Share only IDs/labels for split-wide records. Keep the whole source corpus in .cache.
    write_rows("test_predictions.csv", [{"guid": r["guid"], "gold": r["gold"], "prediction": p}
                                         for r,p in zip(test, yhat)])
    joblib.dump(selected_model, CACHE / "model.joblib", compress=3)
    loaded = joblib.load(CACHE / "model.joblib")
    entries = load_json(ROOT / "examples" / "demo_inputs.json")
    source_titles = {" ".join(r["words"]) for rows in splits.values() for r in rows}
    assert all(" ".join(tokenize(r["title"])) not in source_titles for r in entries), "Demo overlaps corpus"
    demo_rows = demo(loaded, entries)
    assert demo(selected_model, entries) == demo_rows
    assert demo(loaded, entries[::-1]) == demo_rows[::-1]
    write_rows("demo_predictions.csv", demo_rows)
    summary = {"audit": audit, "selected": selected, "metrics": scores, "word_types_in_training":
               len({w for row in train for w in row["words"]}), "word_vocab_size_including_unk": len(vocab),
               "feature_counts": {k: len(m["vectorizer"].vocabulary_) if k != "A" else 0 for k,m in models.items()},
               "majority_label": str(models["A"]["classifier"].classes_[np.argmax(models["A"]["classifier"].class_prior_)]),
               "validation_word_tokens": n_tokens, "validation_unk_tokens": n_unk, "validation_word_oov": n_unk/n_tokens,
               "test_errors": len(errors), "test_correct": int((gold == yhat).sum()),
               "split_manifest_sha256": hashlib.sha256((RESULTS / "splits.csv").read_bytes()).hexdigest(),
               "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                            "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}}
    save_json(RESULTS / "summary.json", summary)
    print("Selected", selected, "\n", scores, "\n", "Results:", RESULTS, flush=True)


if __name__ == "__main__":
    main()
