
#!/usr/bin/env python3

import argparse
import random
from collections import Counter
from pathlib import Path

SEED = 137511505

DEFAULT_DATASET_DIR = Path(
    "/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"
)


def read_lines(path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def save_list(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(data) + "\n")
    print(f"Saved {path}: {len(data)} images")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".")
    )

    args = parser.parse_args()

    meta_dir = args.dataset_dir / "meta"

    classes = sorted(read_lines(meta_dir / "classes.txt"))

    original_train = read_lines(meta_dir / "train.txt")
    original_test = read_lines(meta_dir / "test.txt")

    class_images = {
        class_name: []
        for class_name in classes
    }

    all_original_ids = original_train + original_test

    for image_id in all_original_ids:

        class_name = image_id.split("/")[0]

        if class_name not in class_images:
            raise ValueError(
                f"Unknown class in source list: {class_name}"
            )

        class_images[class_name].append(image_id)

    train_ids = []
    test_ids = []
    reserved_ids = []

    for ci, class_name in enumerate(classes):

        ids = sorted(class_images[class_name])

        random.Random(SEED * 1000 + ci).shuffle(ids)

        total = len(ids)

        train_end = round(total * 0.70)
        test_end = train_end + round(total * 0.20)

        train_ids.extend(ids[:train_end])
        test_ids.extend(ids[train_end:test_end])
        reserved_ids.extend(ids[test_end:])

    save_list(args.output_dir / "train.txt", train_ids)
    save_list(args.output_dir / "test.txt", test_ids)
    save_list(args.output_dir / "reserved.txt", reserved_ids)

    train_counts = Counter(
        item.split("/")[0] for item in train_ids
    )

    test_counts = Counter(
        item.split("/")[0] for item in test_ids
    )

    reserved_counts = Counter(
        item.split("/")[0] for item in reserved_ids
    )

    assert len(classes) == 101

    assert len(train_ids) == 70700
    assert len(test_ids) == 20200
    assert len(reserved_ids) == 10100

    assert all(train_counts[c] == 700 for c in classes)
    assert all(test_counts[c] == 200 for c in classes)
    assert all(reserved_counts[c] == 100 for c in classes)

    assert set(train_ids).isdisjoint(test_ids)
    assert set(train_ids).isdisjoint(reserved_ids)
    assert set(test_ids).isdisjoint(reserved_ids)

    assert len(set(all_original_ids)) == 101000

    print("\nSUCCESS: All deterministic split checks passed.")
    print(f"Classes: {len(classes)}")
    print(f"Training: {len(train_ids)}")
    print(f"Testing: {len(test_ids)}")
    print(f"Reserved: {len(reserved_ids)}")


if __name__ == "__main__":
    main()
