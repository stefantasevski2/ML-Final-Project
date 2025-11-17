from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/stanford_cars")
PROCESSED_DIR = Path("data/processed")


def parse_class_name(s):
    # Example: "Acura RL Sedan 2012"
    parts = s.split()
    year = parts[-1]
    make = parts[0]
    model = " ".join(parts[1:-1])
    return make, model, year


def main():
    print(">>> CURRENT WORKING DIRECTORY:", Path().resolve())
    print(">>> Building training metadata CSV <<<")

    df = pd.read_csv(PROCESSED_DIR / "cars_train_merged.csv")

    makes = []
    models = []
    years = []

    for cname in df["class_name"]:
        make, model, year = parse_class_name(cname)
        makes.append(make)
        models.append(model)
        years.append(year)

    df["make"] = makes
    df["model"] = models
    df["year"] = years

    df["image"] = df["fname"].apply(lambda x: str(RAW_DIR / "cars_train" / x))

    df = df.rename(columns={"image": "image_path"})
    final = df[["image_path", "make", "model", "year"]]


    out_path = PROCESSED_DIR / "stanford_metadata.csv"
    final.to_csv(out_path, index=False)

    print(f"✓ Saved {out_path}")


if __name__ == "__main__":
    main()
