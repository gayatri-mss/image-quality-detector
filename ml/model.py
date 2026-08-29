import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms

# Select GPU if available, otherwise use CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Path to the trained model weights
MODEL_PATH = "models/best_model.pth"

# Names of the six degradation types predicted by the model
DEGRADATION_NAMES = ["blur",
    "underexposure",
    "overexposure",
    "noise",
    "corruption",
    "defect"]


# Load the ResNet-18 model
model = models.resnet18(weights=None)

# Replace the final layer with six outputs for the degradation types
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)

# Load the trained model weights
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

# Move the model to the selected device and set it to evaluation mode
model = model.to(DEVICE)
model.eval()

# Apply the same preprocessing used during model training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# Generate degradation predictions for an uploaded image
def predict_image(image):

    # Preprocess the uploaded image
    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    # Run inference without calculating gradients
    with torch.no_grad():
        outputs = model(input_tensor)

    # Convert the model output to a NumPy array
    scores = outputs[0].cpu().numpy()

    # Keep prediction scores within the expected 0 to 1 range
    scores = np.clip(scores, 0, 1)

    # Match each prediction score with its degradation type
    predictions = {name: float(score)
        for name, score in zip(
            DEGRADATION_NAMES,
            scores)}

    return predictions