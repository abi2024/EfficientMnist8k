"""
Training script for MNIST models
Supports all three model architectures with configurable training strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, OneCycleLR
from torchvision import datasets, transforms
from tqdm import tqdm
import argparse
import os
from datetime import datetime

from model import get_model

# MNIST normalization values
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def get_data_loaders(batch_size, augment=False):
    """Create train and test data loaders"""
    kwargs = {'num_workers': 2, 'pin_memory': True} if torch.cuda.is_available() else {}

    # Training transforms
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomRotation(7),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
        ])

    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])

    # Load datasets
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=test_transform)

    # Create loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, **kwargs
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, **kwargs
    )

    return train_loader, test_loader


def train(model, device, train_loader, optimizer, scheduler, epoch, use_onecycle=False):
    """Train the model for one epoch"""
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch:2d}')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()

        if use_onecycle and scheduler:
            scheduler.step()

        train_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100.*correct/total:.2f}%',
            'LR': f'{current_lr:.6f}'
        })

    avg_loss = train_loss / len(train_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def test(model, device, test_loader):
    """Test the model"""
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print(f'Test set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)')

    return test_loss, accuracy


def get_optimizer_scheduler(model, model_num, train_loader, epochs, lr):
    """Get optimizer and scheduler based on model number"""

    if model_num == 1:
        # Model 1: Basic SGD with StepLR
        optimizer = optim.SGD(model.parameters(), lr=lr)
        scheduler = StepLR(optimizer, step_size=5, gamma=0.1)
        use_onecycle = False

    elif model_num == 2:
        # Model 2: SGD with momentum and ReduceLROnPlateau
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        use_onecycle = False

    else:  # model_num == 3
        # Model 3: SGD with OneCycleLR for super-convergence
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        scheduler = OneCycleLR(
            optimizer,
            max_lr=0.1,
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.2,
            anneal_strategy='cos',
            div_factor=10,
            final_div_factor=100
        )
        use_onecycle = True

    return optimizer, scheduler, use_onecycle


def save_logs(model_num, logs, best_accuracy, target_achieved_epoch):
    """Save training logs to file"""
    os.makedirs('experiments', exist_ok=True)

    log_file = f'experiments/model{model_num}_logs.txt'

    with open(log_file, 'w') as f:
        f.write(f"Model {model_num} Training Log\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")

        f.write("Epoch | Train Loss | Train Acc | Test Loss | Test Acc\n")
        f.write("-"*60 + "\n")

        for epoch, (train_loss, train_acc, test_loss, test_acc) in enumerate(logs, 1):
            f.write(f"{epoch:5d} | {train_loss:10.4f} | {train_acc:9.2f}% | "
                   f"{test_loss:9.4f} | {test_acc:8.2f}%")
            if test_acc >= 99.4:
                f.write(" [PASS]")
            f.write("\n")

        f.write("\n" + "="*60 + "\n")
        f.write(f"Best Test Accuracy: {best_accuracy:.2f}%\n")

        if target_achieved_epoch > 0:
            f.write(f"Target (99.4%) first achieved at epoch: {target_achieved_epoch}\n")

            # Check consistency (last 3 epochs)
            if len(logs) >= 3:
                last_3_accs = [logs[-3][3], logs[-2][3], logs[-1][3]]
                if all(acc >= 99.4 for acc in last_3_accs):
                    f.write(f"[PASS] Consistent 99.4%+ in last 3 epochs: {last_3_accs}\n")
                else:
                    f.write(f"[FAIL] Not consistent in last 3 epochs: {last_3_accs}\n")
        else:
            f.write("[FAIL] Target accuracy of 99.4% not achieved\n")

    print(f"\nLogs saved to {log_file}")


def main():
    parser = argparse.ArgumentParser(description='Train MNIST models')
    parser.add_argument('--model', type=int, default=1, choices=[1, 2, 3],
                        help='Model number to train (1, 2, or 3)')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of epochs to train')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Input batch size for training')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--augment', action='store_true',
                        help='Use data augmentation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get model
    model = get_model(args.model).to(device)

    # Get data loaders
    train_loader, test_loader = get_data_loaders(
        args.batch_size,
        augment=(args.augment or args.model == 3)  # Model 3 always uses augmentation
    )

    # Get optimizer and scheduler
    optimizer, scheduler, use_onecycle = get_optimizer_scheduler(
        model, args.model, train_loader, args.epochs, args.lr
    )

    # Training
    print("\n" + "="*60)
    print(f"Training Model_{args.model}")
    print("="*60)
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"Data Augmentation: {args.augment or args.model == 3}")
    print("="*60 + "\n")

    logs = []
    best_accuracy = 0
    target_achieved_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(model, device, train_loader, optimizer,
                                     scheduler, epoch, use_onecycle)
        test_loss, test_acc = test(model, device, test_loader)

        # Update scheduler (for non-OneCycle schedulers)
        if not use_onecycle and scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(test_acc)
            else:
                scheduler.step()

        # Record logs
        logs.append((train_loss, train_acc, test_loss, test_acc))

        # Track best accuracy
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            print(f"[NEW BEST] Accuracy: {best_accuracy:.2f}%")

        # Check if target achieved
        if test_acc >= 99.4 and target_achieved_epoch == -1:
            target_achieved_epoch = epoch
            print(f"[TARGET ACHIEVED] 99.4% accuracy at epoch {epoch}!")

        print()

    # Save logs
    save_logs(args.model, logs, best_accuracy, target_achieved_epoch)

    # Final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Model: Model_{args.model}")
    print(f"Best Test Accuracy: {best_accuracy:.2f}%")
    if target_achieved_epoch > 0:
        print(f"Target achieved at epoch: {target_achieved_epoch}")
        print(f"Status: [PASS]")
    else:
        print(f"Target not achieved")
        print(f"Status: [FAIL]")
    print("="*60)


if __name__ == "__main__":
    main()