"""
Quick demo for defense - shows model running and metrics
"""
import torch
from model import ForgeryNet
from dataset import ForgeryDataset
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on {device}...")

# Load model
model = ForgeryNet(use_projection_head=False).to(device)
model.load_state_dict(torch.load("outputs/comparison/simclr/best_model.pt", map_location=device))
model.eval()

# Load test data (small subset for quick demo)
dataset = ForgeryDataset("dataset", augment=False, split="all", seed=42)
loader = DataLoader(dataset, batch_size=8, shuffle=False)

# Run on first batch to demonstrate
batch = next(iter(loader))
images = batch["image"].to(device)
labels = batch["label"].to(device)

with torch.no_grad():
    cls_logits, mask_logits = model(images)
    probs = torch.softmax(cls_logits, dim=1)[:, 1]
    preds = cls_logits.argmax(dim=1)

print(f"\nSample predictions (first 8 images):")
print(f"{'Index':<8} {'True Label':<12} {'Predicted':<12} {'Probability':<12} {'Correct?'}")
print("-" * 60)
for i in range(len(labels)):
    true_label = "Forged" if labels[i].item() == 1 else "Authentic"
    pred_label = "Forged" if preds[i].item() == 1 else "Authentic"
    prob = probs[i].item()
    correct = "✓" if labels[i].item() == preds[i].item() else "✗"
    print(f"{i:<8} {true_label:<12} {pred_label:<12} {prob:<12.4f} {correct}")

accuracy = (preds == labels).float().mean().item()
print(f"\nBatch Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print("\nFull evaluation results are in: outputs/evaluation/evaluation_report.txt")