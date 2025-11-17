from pathlib import Path
import pandas as pd
import scipy.io
from tqdm import tqdm

RAW_DIR = Path("data/raw/stanford_cars")
PROCESSED_DIR = Path("data/processed")


def main():
    print(">>> SCRIPT STARTED <<<")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    devkit = RAW_DIR / "car_devkit"

    # ------------------------------------------------------
    # 1. Load cars_meta.mat (class names)
    # ------------------------------------------------------
    print("Loading cars_meta.mat ...")
    meta_raw = scipy.io.loadmat(devkit / "cars_meta.mat")
    class_names = [str(c[0]) for c in meta_raw["class_names"][0]]

    cars_meta_df = pd.DataFrame({
        "class": range(1, len(class_names) + 1),
        "class_name": class_names
    })
    cars_meta_df.to_csv(PROCESSED_DIR / "cars_meta.csv", index=False)
    print("✓ Saved cars_meta.csv")

    # ------------------------------------------------------
    # 2. Load training annotations
    # ------------------------------------------------------
    print("Loading cars_train_annos.mat ...")
    train_raw = scipy.io.loadmat(devkit / "cars_train_annos.mat")["annotations"][0]

    train_list = []
    for row in tqdm(train_raw, desc="Processing train annotations"):
        train_list.append({
            "fname": str(row["fname"][0]),
            "class": int(row["class"][0][0]),
            "bbox_x1": int(row["bbox_x1"][0][0]),
            "bbox_y1": int(row["bbox_y1"][0][0]),
            "bbox_x2": int(row["bbox_x2"][0][0]),
            "bbox_y2": int(row["bbox_y2"][0][0]),
        })

    train_annos_df = pd.DataFrame(train_list)
    train_annos_df.to_csv(PROCESSED_DIR / "cars_train_annos.csv", index=False)
    print("✓ Saved cars_train_annos.csv")

    # ------------------------------------------------------
    # 3. Load test annotations
    # ------------------------------------------------------
    print("Loading cars_test_annos.mat ...")
    test_raw = scipy.io.loadmat(devkit / "cars_test_annos.mat")["annotations"][0]

    test_list = []
    for row in tqdm(test_raw, desc="Processing test annotations"):
        test_list.append({
            "fname": str(row["fname"][0]),
            "bbox_x1": int(row["bbox_x1"][0][0]),
            "bbox_y1": int(row["bbox_y1"][0][0]),
            "bbox_x2": int(row["bbox_x2"][0][0]),
            "bbox_y2": int(row["bbox_y2"][0][0]),
        })

    test_annos_df = pd.DataFrame(test_list)
    test_annos_df.to_csv(PROCESSED_DIR / "cars_test_annos.csv", index=False)
    print("✓ Saved cars_test_annos.csv")

    # ------------------------------------------------------
    # 4. Merge train annotations + class names
    # ------------------------------------------------------
    print("Merging training annotations with class names ...")
    merged_df = train_annos_df.merge(cars_meta_df, on="class", how="left")

    merged_df.to_csv(PROCESSED_DIR / "cars_train_merged.csv", index=False)
    print("✓ Saved cars_train_merged.csv")

    print(">>> DONE! <<<")


if __name__ == "__main__":
    main()
