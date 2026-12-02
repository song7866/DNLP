"""Word features and fixed-budget linear classifiers for the A/B/C comparison."""
from collections import Counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from .data import tokenize

UNK = "<UNK>"


def make_vocabulary(rows, min_df):
    df = Counter()
    for row in rows:
        df.update(set(row["words"]))
    retained = sorted(word for word, count in df.items() if count >= min_df)
    return {word: i for i, word in enumerate([UNK, *retained])}


def encoded_text(words, vocab):
    return " ".join(w if w in vocab else UNK for w in words)


def fit(rows, vocab, kind, config):
    y = [r["gold"] for r in rows]
    if kind == "A":
        clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
        return {"kind": kind, "words": vocab, "classifier": clf}

    use_pairs = kind == "C"
    texts = [encoded_text(r["words"], vocab) for r in rows]
    feature_ids = vocab.copy()
    if use_pairs:
        pair_df = Counter()
        for text in texts:
            words = text.split()
            pair_df.update({a + " " + b for a, b in zip(words, words[1:])})
        for pair in sorted(p for p in pair_df if pair_df[p] >= config["min_document_frequency"]):
            feature_ids[pair] = len(feature_ids)
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                 vocabulary=feature_ids, ngram_range=(1, 2 if use_pairs else 1),
                                 sublinear_tf=False, smooth_idf=True, norm="l2")
    x = vectorizer.fit_transform(texts)
    clf = LinearSVC(C=config["linear_svm_C"], max_iter=config["svm_max_iter"],
                    dual=True, random_state=config["seed"]).fit(x, y)
    return {"kind": kind, "words": vocab, "vectorizer": vectorizer, "classifier": clf}


def transform(model, titles):
    if model["kind"] == "A":
        return np.zeros((len(titles), 1))
    texts = (encoded_text(tokenize(title), model["words"]) for title in titles)
    return model["vectorizer"].transform(texts)


def predict(model, titles):
    if any(not tokenize(title) for title in titles):
        raise ValueError("제목에 글자 또는 숫자가 필요함")
    return model["classifier"].predict(transform(model, titles))


def predict_examples(model, entries):
    titles = [entry["title"] for entry in entries]
    predictions = predict(model, titles)
    return [
        {"title": entry["title"], "expected": entry.get("expected", ""),
         "author": entry.get("author", ""), "prediction": str(prediction)}
        for entry, prediction in zip(entries, predictions)
    ]


def evidence(model, features, predicted, gold, names, label_index):
    """Largest signed TF-IDF × weight differences for one prediction vs. gold."""
    if model["kind"] == "A":
        return "", ""
    clf = model["classifier"]
    difference = clf.coef_[label_index[predicted]] - clf.coef_[label_index[gold]]
    contributions = [(names[i], float(w * difference[i]))
                     for i, w in zip(features.indices, features.data)]
    descending = sorted(contributions, key=lambda item: -item[1])
    pos = [f"{token} ({v:+.3f})" for token, v in descending if v > 0][:3]
    neg = [f"{token} ({v:+.3f})" for token, v in reversed(descending) if v < 0][:3]
    return "; ".join(pos), "; ".join(neg)
