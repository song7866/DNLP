import csv
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
DETAILS = CACHE / "details"
HASHES = {
    "train": "e1ceadbcfc654bfbd241ac8170fe825ceeb6e7c0686f05181befeaef778d0031",
    "dev": "608c7cab523aea7c3bab25c5dd4adba2458d4cae77322c523617ed3c4712433b",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp_path = Path(folder) / path.name
        temp_path.write_text(text, encoding="utf-8")
        temp_path.replace(path)


def save_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_source(part, revision):
    CACHE.mkdir(exist_ok=True)
    name = f"ynat-v1.1_{part}.json"
    path = CACHE / name
    if not path.exists():
        url = f"https://raw.githubusercontent.com/KLUE-benchmark/KLUE/{revision}/klue_benchmark/ynat-v1.1/{name}"
        with urlopen(url, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != HASHES[part]:
            raise ValueError(f"Downloaded checksum mismatch for {name}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[part]:
        raise ValueError(f"Cached checksum mismatch. Remove {path} and run again.")
    return load_json(path)


def tokenize(title):
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return re.findall(r"[^\W_]+", normalized)


def article_key(url):
    parsed = urlparse(url)
    args = parse_qs(parsed.query)
    if "oid" in args and "aid" in args:
        return args["oid"][0] + "/" + args["aid"][0]
    return parsed.netloc + parsed.path + "?" + parsed.query


def normalized_variant(words):
    # 후속 기사를 찾을 때 ‘속보’, ‘종합2보’ 같은 표시를 제외함
    return tuple(w for w in words if not re.fullmatch(r"(?:속보|종합\d*보?|\d+보)", w))


EDITION_TAG = r"(?:종합[1-9]\d?보|속보|[1-9]\d?보)"


def edition_key(words):
    # 분할 전용 키. 명사인 '종합소득세', '가속보' 등은 본문으로 보존함
    parts = list(words)
    if parts[0] == "종합":
        parts[0] = ""
    else:
        parts[0] = re.sub("^" + EDITION_TAG, "", parts[0])
    if not parts[-1].endswith("가속보"):
        parts[-1] = re.sub("(?:" + EDITION_TAG + "|종합)$", "", parts[-1])
    return "".join(parts)


def prepare_splits(config):
    rows = []
    raw_counts, skipped = {}, Counter()
    parent = []

    def group_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        ra, rb = group_root(a), group_root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    keys_seen = {}
    verified_editions = config.get("verified_article_editions", {})
    for part in ("dev", "train"):
        raw = load_source(part, config["data_revision"])
        raw_counts[part] = len(raw)
        for r in raw:
            words = tokenize(r["title"])
            if not words:
                skipped[f"{part}_empty"] += 1
                continue
            if r["label"] not in config["labels"]:
                raise ValueError(r["label"])
            current = len(rows)
            parent.append(current)
            day = r["date"].split()[0].rstrip(".")
            edition = edition_key(words)
            article = article_key(r["url"])
            rows.append({"guid": r["guid"], "title": r["title"], "gold": r["label"],
                         "source": part, "words": words, "article": article,
                         "day": day, "edition": edition})
            canonical = normalized_variant(words)
            # 원문에서 확인한 종합판은 분할할 때 첫 기사의 ID로 묶음
            family_article = verified_editions.get(article, article)
            keys = [("article", family_article), ("normalized", "".join(words))]
            if edition:
                keys.append(("dated-edition", day, edition))
            if canonical:
                keys.append(("variant", canonical))
            # 한 단어를 빼고 다섯 단어 이상이 같은 순서로 남으면 같은 기사로 분류함
            if len(canonical) >= 5:
                keys.append(("one-edit", canonical))
            if len(canonical) >= 6:
                for j in range(len(canonical)):
                    keys.append(("one-edit", canonical[:j] + canonical[j + 1:]))
            for key in keys:
                if key in keys_seen:
                    join(current, keys_seen[key])
                else:
                    keys_seen[key] = current

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[group_root(i)].append(rows[i])

    train_pool, test = [], []
    for family in groups.values():
        test_family = any(r["source"] == "dev" for r in family)
        seen_title, seen_article = set(), set()
        for row in family:
            title_key = "".join(row["words"])
            source = row["source"]
            if test_family and source == "train":
                skipped["train_overlaps_official_dev_family"] += 1
                continue
            duplicate = title_key in seen_title or row["article"] in seen_article
            seen_title.add(title_key)
            seen_article.add(row["article"])
            if duplicate:
                skipped[f"{source}_duplicate"] += 1
                continue
            row["group"] = family[0]["guid"]
            (test if test_family else train_pool).append(row)

    train_pool.sort(key=lambda r: r["guid"])
    test.sort(key=lambda r: r["guid"])
    cv = StratifiedGroupKFold(n_splits=config["cv_folds_for_validation"],
                              shuffle=True, random_state=config["seed"])
    group_ids = [r["group"] for r in train_pool]
    train_idx, val_idx = next(cv.split(group_ids, [r["gold"] for r in train_pool], group_ids))
    splits = {"train": [train_pool[i] for i in train_idx],
              "validation": [train_pool[i] for i in val_idx], "test": test}
    for key in ("group", "guid", "article"):
        sets = [set(r[key] for r in data) for data in splits.values()]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), key
    dated_keys = [{(r["day"], r["edition"]) for r in data if r["edition"]}
                  for data in splits.values()]
    train_keys, val_keys, test_keys = dated_keys
    assert train_keys.isdisjoint(val_keys | test_keys) and val_keys.isdisjoint(test_keys)
    assert sum(raw_counts.values()) == sum(map(len, splits.values())) + sum(skipped.values())
    audit = {"official_raw": raw_counts, "removed": dict(skipped),
             "sizes": {name: len(data) for name, data in splits.items()},
             "label_counts": {name: dict(Counter(r["gold"] for r in data)) for name, data in splits.items()},
             "unique_groups": {name: len(set(r['group'] for r in data)) for name, data in splits.items()}}
    return splits, audit
