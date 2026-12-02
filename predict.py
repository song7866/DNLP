"""Run an arbitrary headline or a JSON list through the trained classifier."""
import argparse
from pathlib import Path

import joblib

from data import CACHE, load_json, save_csv
from model import predict


def demo(model, entries):
    predictions = predict(model, [r["title"] for r in entries])
    return [{**{k: entry.get(k, "") for k in ("title", "expected", "author")},
             "prediction": str(p)} for entry, p in zip(entries, predictions)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("title", nargs="?")
    group.add_argument("--file", type=Path, help="JSON list with title, expected, author")
    parser.add_argument("--output", type=Path, help="save batch predictions to CSV")
    args = parser.parse_args()
    path = CACHE / "model.joblib"
    if not path.exists():
        parser.error("학습 파일이 없습니다. 먼저 python run.py를 실행하세요.")
    model = joblib.load(path)
    if args.file:
        rows = demo(model, load_json(args.file))
        for row in rows:
            print(f'{row["title"]} → {row["prediction"]}')
        if args.output:
            save_csv(args.output, rows, ("title", "expected", "author", "prediction"))
    elif args.output:
        parser.error("--output은 --file과 함께 사용하세요.")
    else:
        print(predict(model, [args.title])[0])


if __name__ == "__main__":
    main()
