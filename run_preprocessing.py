import argparse
from pathlib import Path

from src.data import prepare_data, save_prepared_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GreenTrade Phase 2 preprocessing")
    parser.add_argument("--csv", required=True, help="Path to Steel_industry_data.csv")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    prepared = prepare_data(args.csv)
    save_prepared_data(prepared, args.output)
    print("Preprocessing completed successfully.")
    for label, attr in [("train", "train"), ("validation", "val"), ("test", "test")]:
        X = getattr(prepared, f"X_{attr}")
        y = getattr(prepared, f"y_{attr}")
        print(f"{label:10s} X={X.shape} y={y.shape}")
    print(f"Features ({len(prepared.feature_names)}): {prepared.feature_names}")
    print(f"Saved outputs to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
