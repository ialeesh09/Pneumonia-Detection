import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr

# -----------------------------
# Rebuild the SAME CNN model
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# -----------------------------
# Load model weights
# -----------------------------
model = SimpleCNN()
state_dict = torch.load(r"E:\Aleesha_data\model.pth", map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()


# -----------------------------
# Transform for input image
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

classes = ["Normal", "Pneumonia"]


# -----------------------------
# Prediction function
# -----------------------------
def predict(image):
    img = Image.fromarray(image).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]


# -----------------------------
# Gradio Interface
# -----------------------------
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Chest X-ray"),
    outputs=gr.Label(label="Prediction"),
    title="Pneumonia Detection",
    description="Upload Chest X-ray (Normal vs Pneumonia)"
)

interface.launch()
