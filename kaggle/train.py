
#!/usr/bin/env python3
"""
PDC Assignment 2 - Food101 Training Script

Initial training:
    15 epochs on the complete 70% training split.

Incremental training:
    5 epochs on a new batch plus 30,000 replay images.

Model:
    ResNet50 with ImageNet pretrained weights initially.
    DataParallel when multiple GPUs are available.

Outputs:
    model.pt
    metrics.json
    checkpoints/epoch_N.pt

Expected batch CSV:
    image_id,label

Batch images must be available under /kaggle/input.
"""

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# =========================================================
# CONFIGURATION
# =========================================================

SEED = 137511505

DATASET_DIR_DEFAULT = Path(
    "/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"
)

INPUT_DIR = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")

TRAIN_FRACTION = 0.70
TEST_FRACTION = 0.20
RESERVED_FRACTION = 0.10

INITIAL_EPOCHS = 15
INCREMENTAL_EPOCHS = 5

REPLAY_IMAGES = 30000

BATCH_SIZE = 64
NUM_WORKERS = 2

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.01

STUDENT_ID = "FA23-BCS-007"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


# =========================================================
# FILE HELPERS
# =========================================================

def read_lines(path):

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# =========================================================
# DETERMINISTIC DATASET SPLIT
# =========================================================

def generate_split(dataset_dir, output_dir):

    meta_dir = dataset_dir / "meta"

    classes = sorted(read_lines(meta_dir / "classes.txt"))

    original_train = read_lines(meta_dir / "train.txt")
    original_test = read_lines(meta_dir / "test.txt")

    if len(classes) != 101:
        raise ValueError(
            f"Expected 101 classes, found {len(classes)}"
        )

    class_images = {
        class_name: []
        for class_name in classes
    }

    for image_id in original_train + original_test:

        class_name = image_id.split("/")[0]

        if class_name not in class_images:
            raise ValueError(
                f"Unknown Food101 class: {class_name}"
            )

        class_images[class_name].append(image_id)

    train_ids = []
    test_ids = []
    reserved_ids = []

    for ci, class_name in enumerate(classes):

        ids = sorted(class_images[class_name])

        random.Random(SEED * 1000 + ci).shuffle(ids)

        total = len(ids)

        train_end = round(total * TRAIN_FRACTION)

        test_end = train_end + round(total * TEST_FRACTION)

        train_ids.extend(ids[:train_end])
        test_ids.extend(ids[train_end:test_end])
        reserved_ids.extend(ids[test_end:])

    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "train.txt").write_text(
        "\n".join(train_ids) + "\n",
        encoding="utf-8"
    )

    (output_dir / "test.txt").write_text(
        "\n".join(test_ids) + "\n",
        encoding="utf-8"
    )

    (output_dir / "reserved.txt").write_text(
        "\n".join(reserved_ids) + "\n",
        encoding="utf-8"
    )

    assert len(train_ids) == 70700
    assert len(test_ids) == 20200
    assert len(reserved_ids) == 10100

    assert set(train_ids).isdisjoint(test_ids)
    assert set(train_ids).isdisjoint(reserved_ids)
    assert set(test_ids).isdisjoint(reserved_ids)

    print("Dataset split generated successfully.")
    print("Training:", len(train_ids))
    print("Testing:", len(test_ids))
    print("Reserved:", len(reserved_ids))

    return classes


def validate_split_files(train_file, test_file, reserved_file):

    train_ids = read_lines(train_file)
    test_ids = read_lines(test_file)
    reserved_ids = read_lines(reserved_file)

    if len(train_ids) != 70700:
        raise ValueError("Training split must contain 70,700 images.")

    if len(test_ids) != 20200:
        raise ValueError("Testing split must contain 20,200 images.")

    if len(reserved_ids) != 10100:
        raise ValueError("Reserved split must contain 10,100 images.")

    if not set(train_ids).isdisjoint(test_ids):
        raise ValueError("Training and testing splits overlap.")

    if not set(train_ids).isdisjoint(reserved_ids):
        raise ValueError("Training and reserved splits overlap.")

    if not set(test_ids).isdisjoint(reserved_ids):
        raise ValueError("Testing and reserved splits overlap.")

    print("All three dataset splits validated.")


# =========================================================
# DATASET
# =========================================================

class FoodDataset(Dataset):

    def __init__(self, samples, image_dir, class_to_idx, transform):

        self.samples = samples
        self.image_dir = Path(image_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image_path = Path(image_path)

        if not image_path.is_absolute():
            image_path = self.image_dir / image_path

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if self.transform:
            image = self.transform(image)

        if isinstance(label, str):
            label = self.class_to_idx[label]

        return image, int(label)


# =========================================================
# FOOD101 SAMPLE CREATION
# =========================================================

def food101_samples(split_file, class_to_idx):

    samples = []

    for image_id in read_lines(split_file):

        class_name = image_id.split("/")[0]

        if class_name not in class_to_idx:
            raise ValueError(
                f"Unknown class in split: {class_name}"
            )

        samples.append(
            (image_id + ".jpg", class_to_idx[class_name])
        )

    return samples


# =========================================================
# BATCH CSV DISCOVERY
# =========================================================

def read_csv_header(path):

    try:
        with path.open(
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            return set(reader.fieldnames or [])

    except Exception:
        return set()


def locate_batch_csv(explicit_path=None):

    if explicit_path:

        path = Path(explicit_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Batch CSV does not exist: {path}"
            )

        headers = read_csv_header(path)

        if not {"image_id", "label"}.issubset(headers):
            raise ValueError(
                "Batch CSV must contain image_id and label columns."
            )

        return path

    candidates = []

    for path in INPUT_DIR.rglob("*.csv"):

        headers = read_csv_header(path)

        if {"image_id", "label"}.issubset(headers):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            "No batch CSV containing image_id,label "
            "was found under /kaggle/input."
        )

    if len(candidates) > 1:

        raise RuntimeError(
            "Multiple matching batch CSV files found. "
            "Specify --batch-csv explicitly:\n"
            + "\n".join(str(path) for path in candidates)
        )

    return candidates[0]


# =========================================================
# IMAGE INDEX
# =========================================================

def normalize_image_id(image_id):

    value = str(image_id).strip().replace("\\", "/")

    while value.startswith("./"):
        value = value[2:]

    return value


def build_image_index():

    print("Indexing image files under Kaggle input...")

    index = {}

    for path in INPUT_DIR.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative = str(
            path.relative_to(INPUT_DIR)
        ).replace("\\", "/")

        # Store every candidate for each lookup key.
        # Never silently overwrite a different image.
        keys = {
            relative,
            path.name,
            path.stem
        }

        for key in keys:
            index.setdefault(key, []).append(path)

    print("Indexed image lookup keys:", len(index))

    return index


def resolve_batch_image(image_id, image_index):

    image_id = normalize_image_id(image_id)

    candidates = [
        image_id,
        image_id + ".jpg",
        image_id + ".jpeg",
        image_id + ".png",
        image_id + ".webp",
        Path(image_id).name,
        Path(image_id).stem
    ]

    for candidate in candidates:

        matches = image_index.get(candidate, [])

        if not matches:
            continue

        unique_paths = sorted(
            set(matches),
            key=lambda path: str(path)
        )

        if len(unique_paths) > 1:

            raise RuntimeError(
                f"Ambiguous image_id '{image_id}'. "
                f"Multiple images match '{candidate}': "
                + ", ".join(str(p) for p in unique_paths[:5])
            )

        return unique_paths[0]

    raise FileNotFoundError(
        f"Image not found for batch image_id: {image_id}. "
        "The referenced image must exist in a Kaggle input dataset."
    )


# =========================================================
# BATCH LABEL HANDLING
# =========================================================

def normalize_label(label, class_to_idx):

    label = str(label).strip()

    if label in class_to_idx:
        return label

    normalized = label.lower().replace(" ", "_")

    if normalized in class_to_idx:
        return normalized

    raise ValueError(
        f"Unknown Food101 label: '{label}'. "
        "Labels must match one of the 101 Food101 classes."
    )


def load_batch_samples(batch_csv, classes):

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    image_index = build_image_index()

    samples = []
    seen_ids = set()

    with batch_csv.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {"image_id", "label"}

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "Batch CSV must contain image_id and label columns."
            )

        for row_number, row in enumerate(reader, start=2):

            image_id = normalize_image_id(row.get("image_id", ""))

            if not image_id:
                raise ValueError(
                    f"Empty image_id at CSV row {row_number}."
                )

            if image_id in seen_ids:
                raise ValueError(
                    f"Duplicate image_id '{image_id}' "
                    f"at CSV row {row_number}."
                )

            seen_ids.add(image_id)

            label = normalize_label(
                row.get("label", ""),
                class_to_idx
            )

            image_path = resolve_batch_image(
                image_id,
                image_index
            )

            samples.append(
                (str(image_path), class_to_idx[label])
            )

    if not samples:
        raise ValueError("Batch CSV contains no usable samples.")

    if len(samples) > 1000:
        raise ValueError("Batch contains more than 1000 samples.")

    print("New batch images:", len(samples))

    return samples


# =========================================================
# MODEL
# =========================================================

def create_model(num_classes, pretrained=False):

    if pretrained:

        weights = models.ResNet50_Weights.DEFAULT

        model = models.resnet50(weights=weights)

    else:

        model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model


def extract_state_dict(state):

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    if not isinstance(state, dict):
        raise ValueError("Invalid model checkpoint format.")

    cleaned = {}

    for key, value in state.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned[key] = value

    return cleaned


def load_model_weights(model, model_path, device):

    try:
        state = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state = torch.load(
            model_path,
            map_location=device
        )

    state = extract_state_dict(state)

    model.load_state_dict(state, strict=True)

    print("Loaded model weights:", model_path)


# =========================================================
# PREVIOUS MODEL DISCOVERY
# =========================================================

def locate_previous_file(filename):

    candidates = [
        path
        for path in INPUT_DIR.rglob(filename)
        if path.is_file()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Could not find {filename} under /kaggle/input."
        )

    if len(candidates) > 1:

        raise RuntimeError(
            f"Multiple {filename} files found. "
            "Include only one checkpoint dataset."
        )

    return candidates[0]


# =========================================================
# VERSION MANAGEMENT
# =========================================================

def bump_version(version):

    match = re.match(
        r"^v?(\d+)\.(\d+)\.(\d+)$",
        str(version)
    )

    if not match:
        return "v1.0.1"

    major, minor, patch = map(int, match.groups())

    return f"v{major}.{minor}.{patch + 1}"


# =========================================================
# TRAINING
# =========================================================

def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        total_loss / max(total, 1),
        correct / max(total, 1)
    )


# =========================================================
# EVALUATION
# =========================================================

@torch.no_grad()
def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        total_loss / max(total, 1),
        correct / max(total, 1),
        total
    )


# =========================================================
# CHECKPOINT
# =========================================================

def save_checkpoint(
    model,
    optimizer,
    scaler,
    epoch,
    path
):

    model_to_save = (
        model.module
        if isinstance(model, nn.DataParallel)
        else model
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_to_save.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict()
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(checkpoint, path)


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["auto", "initial", "incremental"],
        default="auto"
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR_DEFAULT
    )

    parser.add_argument(
        "--train-file",
        type=Path,
        default=WORK_DIR / "train.txt"
    )

    parser.add_argument(
        "--test-file",
        type=Path,
        default=WORK_DIR / "test.txt"
    )

    parser.add_argument(
        "--reserved-file",
        type=Path,
        default=WORK_DIR / "reserved.txt"
    )

    parser.add_argument(
        "--model-path",
        type=Path,
        default=WORK_DIR / "model.pt"
    )

    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=WORK_DIR / "metrics.json"
    )

    parser.add_argument(
        "--batch-csv",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--batch-id",
        type=str,
        default=None
    )

    args = parser.parse_args()

    set_seed()

    WORK_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # GPU CONFIGURATION
    # -----------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    gpu_count = (
        torch.cuda.device_count()
        if torch.cuda.is_available()
        else 0
    )

    print("=" * 60)
    print("PDC FOOD101 TRAINING")
    print("=" * 60)

    print("Device:", device)
    print("Available GPUs:", gpu_count)

    for gpu_index in range(gpu_count):

        print(
            f"GPU {gpu_index}:",
            torch.cuda.get_device_name(gpu_index)
        )

    # -----------------------------------------------------
    # FIND DATASET
    # -----------------------------------------------------

    dataset_dir = args.dataset_dir

    image_dir = dataset_dir / "images"
    meta_dir = dataset_dir / "meta"

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Food101 images directory not found: {image_dir}"
        )

    classes = sorted(
        read_lines(meta_dir / "classes.txt")
    )

    if len(classes) != 101:
        raise ValueError(
            f"Expected 101 Food101 classes, found {len(classes)}"
        )

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    # -----------------------------------------------------
    # DETERMINE TRAINING MODE
    # -----------------------------------------------------

    batch_csv = None
    previous_model = None
    previous_metrics = None

    if args.mode in ("auto", "incremental"):

        try:

            batch_csv = locate_batch_csv(args.batch_csv)

            previous_model = locate_previous_file("model.pt")

            previous_metrics = locate_previous_file("metrics.json")

            mode = "incremental"

        except FileNotFoundError:

            if args.mode == "incremental":
                raise

            mode = "initial"

    else:

        mode = "initial"

    if mode == "initial":

        epochs = INITIAL_EPOCHS
        batch_id = "initial"
        model_version = "v1.0.0"

        print("Training mode: INITIAL")

    else:

        epochs = INCREMENTAL_EPOCHS

        batch_id = (
            args.batch_id
            if args.batch_id
            else batch_csv.stem
        )

        old_metrics = json.loads(
            previous_metrics.read_text(encoding="utf-8")
        )

        model_version = bump_version(
            old_metrics.get("model_version", "v1.0.0")
        )

        print("Training mode: INCREMENTAL")
        print("Batch CSV:", batch_csv)
        print("Batch ID:", batch_id)

    # -----------------------------------------------------
    # GENERATE OR VALIDATE SPLITS
    # -----------------------------------------------------

    split_files = [
        args.train_file,
        args.test_file,
        args.reserved_file
    ]

    if not all(path.is_file() for path in split_files):

        print("One or more split files are missing.")

        print("Generating deterministic Food101 split...")

        generate_split(
            dataset_dir,
            args.train_file.parent
        )

    validate_split_files(
        args.train_file,
        args.test_file,
        args.reserved_file
    )

    train_samples = food101_samples(
        args.train_file,
        class_to_idx
    )

    test_samples = food101_samples(
        args.test_file,
        class_to_idx
    )

    print("Training split:", len(train_samples))
    print("Testing split:", len(test_samples))

    # -----------------------------------------------------
    # INCREMENTAL BATCH + REPLAY
    # -----------------------------------------------------

    if mode == "incremental":

        batch_samples = load_batch_samples(
            batch_csv,
            classes
        )

        random_generator = random.Random(SEED)

        replay_count = min(
            REPLAY_IMAGES,
            len(train_samples)
        )

        replay_samples = random_generator.sample(
            train_samples,
            replay_count
        )

        final_train_samples = (
            replay_samples + batch_samples
        )

        print("Replay images:", len(replay_samples))
        print("New batch images:", len(batch_samples))

        print(
            "Total incremental images:",
            len(final_train_samples)
        )

    else:

        final_train_samples = train_samples

    # -----------------------------------------------------
    # TRANSFORMS
    # -----------------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize(256),

        transforms.RandomResizedCrop(224),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    test_transform = transforms.Compose([

        transforms.Resize(224),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    train_dataset = FoodDataset(
        final_train_samples,
        image_dir,
        class_to_idx,
        train_transform
    )

    test_dataset = FoodDataset(
        test_samples,
        image_dir,
        class_to_idx,
        test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # -----------------------------------------------------
    # CREATE / LOAD MODEL
    # -----------------------------------------------------

    model = create_model(
        num_classes=len(classes),
        pretrained=(mode == "initial")
    )

    model = model.to(device)

    if mode == "incremental":

        load_model_weights(
            model,
            previous_model,
            device
        )

    if gpu_count > 1:

        print(
            "Using DataParallel across",
            gpu_count,
            "GPUs"
        )

        model = nn.DataParallel(model)

    # -----------------------------------------------------
    # OPTIMIZER AND MIXED PRECISION
    # -----------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    use_amp = torch.cuda.is_available()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------

    training_start = time.time()

    for epoch in range(1, epochs + 1):

        epoch_start = time.time()

        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp
        )

        epoch_minutes = (
            time.time() - epoch_start
        ) / 60

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {train_accuracy:.4f} | "
            f"Time: {epoch_minutes:.2f} min"
        )

        checkpoint_path = (
            WORK_DIR
            / "checkpoints"
            / f"epoch_{epoch}.pt"
        )

        save_checkpoint(
            model,
            optimizer,
            scaler,
            epoch,
            checkpoint_path
        )

    train_minutes = (
        time.time() - training_start
    ) / 60

    # -----------------------------------------------------
    # FINAL EVALUATION
    # -----------------------------------------------------

    print("Evaluating model on the test split...")

    evaluation_start = time.time()

    test_loss, accuracy, test_images = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    evaluation_minutes = (
        time.time() - evaluation_start
    ) / 60

    print("=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Training time: {train_minutes:.2f} minutes")
    print(f"Evaluation time: {evaluation_minutes:.2f} minutes")

    # -----------------------------------------------------
    # SAVE FINAL MODEL
    # -----------------------------------------------------

    model_to_save = (
        model.module
        if isinstance(model, nn.DataParallel)
        else model
    )

    args.model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        model_to_save.state_dict(),
        args.model_path
    )

    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    metrics = {

        "accuracy": float(accuracy),

        "model_version": model_version,

        "trained_on_batch": batch_id,

        "gpus": int(gpu_count),

        "train_minutes": round(
            train_minutes,
            2
        ),

        "student_id": STUDENT_ID,

        "test_loss": float(test_loss),

        "test_images": int(test_images),

        "training_images": int(
            len(final_train_samples)
        ),

        "epochs": int(epochs),

        "evaluation_minutes": round(
            evaluation_minutes,
            2
        )

    }

    save_json(
        args.metrics_path,
        metrics
    )

    print("=" * 60)
    print("SAVED OUTPUT FILES")
    print("=" * 60)

    print("Model:", args.model_path)
    print("Metrics:", args.metrics_path)

    print(json.dumps(metrics, indent=4))

    print("TRAINING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
