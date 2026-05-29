"""Command-line preprocessing for CMU and KeyRecs datasets."""

from argparse import ArgumentParser
from pathlib import Path

from app.ml.datasets import dataset_summary, preprocess_cmu, preprocess_keyrecs


def main() -> None:
    parser = ArgumentParser(description="Preprocess keystroke dynamics datasets.")
    parser.add_argument("--dataset", choices=["cmu", "keyrecs"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.dataset == "cmu":
        output = preprocess_cmu(args.input, args.output)
    else:
        output = preprocess_keyrecs(args.input, args.output)

    print({"output": str(output), "summary": dataset_summary(output)})


if __name__ == "__main__":
    main()
