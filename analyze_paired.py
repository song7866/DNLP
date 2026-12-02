"""Count the validation titles gained and lost by adding word bigrams."""
import csv
from collections import Counter
from pathlib import Path


def write_paired_comparison(results_dir):
    counts = Counter()
    with (results_dir / "validation_predictions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            b_correct = row["pred_B"] == row["gold"]
            c_correct = row["pred_C"] == row["gold"]
            counts[b_correct, c_correct] += 1

    with (results_dir / "validation_pair.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["B_correct", "C_correct", "n_titles"])
        for b_correct in (True, False):
            for c_correct in (True, False):
                writer.writerow([b_correct, c_correct, counts[b_correct, c_correct]])


if __name__ == "__main__":
    write_paired_comparison(Path(__file__).resolve().parent / "results")
