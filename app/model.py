
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
from PIL import Image
from torchvision import transforms


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model.pt"
CLASSES_PATH = Path(__file__).resolve().parent / "classes.txt"

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load class names in the original training order
with open(CLASSES_PATH, "r") as f:
    CLASSES = [line.strip() for line in f if line.strip()]

assert len(CLASSES) == 101, "Expected exactly 101 Food-101 classes"


# Recreate the ResNet-50 architecture
model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASSES)
)

# Load trained weights
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()


# Image preprocessing must match evaluation preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image):
    """
    Predict the Food-101 category of an uploaded image.
    """

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    label = CLASSES[predicted_index.item()]
    confidence_score = confidence.item()

    return {
        "label": label,
        "confidence": round(confidence_score, 4)
    }
