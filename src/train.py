import os
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import get_dataloaders
from src.model import SimpleCNN, build_resnet18


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="simple_cnn", choices=["simple_cnn", "resnet18"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze ResNet18 backbone")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model: {args.model}")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Match input size to the architecture
    image_size = 32 if args.model == "simple_cnn" else 224
    train_loader, val_loader, _, class_names = get_dataloaders(
        batch_size=args.batch_size, image_size=image_size
    )

    # Initialize model
    if args.model == "simple_cnn":
        model = SimpleCNN(num_classes=len(class_names)).to(device)
    else:
        model = build_resnet18(
            num_classes=len(class_names), freeze_backbone=args.freeze_backbone
        ).to(device)

    criterion = nn.CrossEntropyLoss()
    # Filter only trainable parameters (important when ResNet18 backbone is frozen)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    ckpt_path = f"checkpoints/{args.model}_best.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} || "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Save checkpoint if this is the best validation accuracy so far
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": best_val_acc,
                    "class_names": class_names,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path} (Val Acc: {best_val_acc:.4f})")

    # Save metrics history for plotting
    history_path = f"results/{args.model}_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best Val Acc: {best_val_acc:.4f} | History saved to {history_path}")


if __name__ == "__main__":
    main()
