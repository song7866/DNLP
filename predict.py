"""학습된 모델로 뉴스 제목 한 개 또는 JSON 파일의 제목을 분류."""
import argparse
from pathlib import Path

import joblib

from src.data import CACHE, load_json, save_csv
from src.model import predict, predict_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("title", nargs="?", help="분류할 뉴스 제목")
    inputs.add_argument("--file", type=Path, help="제목 목록 JSON 파일")
    parser.add_argument("--output", type=Path, help="여러 제목의 예측을 저장할 CSV")
    args = parser.parse_args()

    model_path = CACHE / "model.joblib"
    if not model_path.exists():
        parser.error("저장된 모델이 없음. 먼저 python run.py 실행")
    if args.output and not args.file:
        parser.error("--output은 --file과 함께 사용")

    model = joblib.load(model_path)
    if args.file:
        rows = predict_examples(model, load_json(args.file))
        for row in rows:
            print(f'{row["title"]} → {row["prediction"]}')
        if args.output:
            save_csv(args.output, rows, ("title", "expected", "author", "prediction"))
    else:
        print(predict(model, [args.title])[0])


if __name__ == "__main__":
    main()
