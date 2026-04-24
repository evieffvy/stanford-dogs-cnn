import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.models import ResNet34_Weights
from torch.utils.data import DataLoader
import numpy as np
import os
import shutil
import time
import pandas as pd
from PIL import Image, ImageFont, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings('ignore')

print("=" * 80)
print("Image Classification using CNN for Dog Breed Recognition")
print("Dataset: Stanford Dogs (Tiny subset)")
print("=" * 80)

# ==================== 1. CONFIGURATION ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
MOMENTUM = 0.9

# ==================== 2. PREPARE DATASET ====================
print("\n" + "=" * 60)
print("STEP 1: Dataset Preparation - Stanford Dogs Tiny")
print("=" * 60)

data_dir  = os.path.join(BASE_DIR, 'dog_breed_data')
train_dir = os.path.join(data_dir, 'train')
valid_dir = os.path.join(data_dir, 'valid')
test_dir  = os.path.join(data_dir, 'test')


def prepare_dataset(src_dir, labels_csv, out_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Reads labels.csv and organises flat images into ImageFolder structure.
    Uses global shuffle so every breed appears in train; valid/test only get
    breeds that have enough images, avoiding empty-folder errors.
    """
    train_out = os.path.join(out_dir, 'train')
    if os.path.exists(train_out) and any(
        os.listdir(os.path.join(train_out, d))
        for d in os.listdir(train_out)
        if os.path.isdir(os.path.join(train_out, d))
    ):
        print(f"Dataset already prepared at '{out_dir}'")
        return

    # clean up any stale empty folders from previous runs
    for split in ('train', 'valid', 'test'):
        split_dir = os.path.join(out_dir, split)
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)

    print("Organising images from labels.csv ...")
    df = pd.read_csv(labels_csv)

    for breed, group in df.groupby('breed'):
        ids = group['id'].tolist()
        np.random.seed(42)
        np.random.shuffle(ids)
        n = len(ids)
        n_train = max(1, int(n * train_ratio))
        n_val   = int(n * val_ratio)

        splits = {
            'train': ids[:n_train],
            'valid': ids[n_train:n_train + n_val],
            'test':  ids[n_train + n_val:],
        }
        for split, split_ids in splits.items():
            if not split_ids:
                continue
            os.makedirs(os.path.join(out_dir, split, breed), exist_ok=True)
            for img_id in split_ids:
                src = os.path.join(src_dir, img_id + '.jpg')
                dst = os.path.join(out_dir, split, breed, img_id + '.jpg')
                if os.path.exists(src):
                    shutil.copy2(src, dst)

    # remove breed folders that ended up with no images
    for split in ('train', 'valid', 'test'):
        split_dir = os.path.join(out_dir, split)
        if not os.path.exists(split_dir):
            continue
        for breed_dir in os.listdir(split_dir):
            full = os.path.join(split_dir, breed_dir)
            if os.path.isdir(full) and not os.listdir(full):
                os.rmdir(full)
        count = sum(len(f) for _, _, f in os.walk(split_dir))
        print(f"  {split}: {count} images")
    print("Done.")


prepare_dataset(
    src_dir    = os.path.join(BASE_DIR, 'train'),
    labels_csv = os.path.join(BASE_DIR, 'labels.csv'),
    out_dir    = data_dir,
)

# ==================== 3. DATA TRANSFORMS ====================
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==================== 4. LOAD DATASETS ====================
print("\nLoading datasets...")

train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
valid_dataset = datasets.ImageFolder(valid_dir, transform=transform_test)
test_dataset  = datasets.ImageFolder(test_dir,  transform=transform_test)

print(f"\nDataset Statistics:")
print(f"  Training samples: {len(train_dataset):,}")
print(f"  Validation samples: {len(valid_dataset):,}")
print(f"  Test samples: {len(test_dataset):,}")
print(f"  Number of classes: {len(train_dataset.classes)}")

# ==================== 5. SAVE SAMPLE IMAGES ====================
print("\n" + "=" * 60)
print("STEP 2: Saving Sample Images")
print("=" * 60)


def save_sample_images(dataset, num_images=5, output_dir='sample_images'):
    os.makedirs(output_dir, exist_ok=True)

    indices = np.random.choice(len(dataset), min(num_images, len(dataset)), replace=False)

    print(f"Saving {len(indices)} sample images to '{output_dir}/'...")

    for i, idx in enumerate(indices):
        image, label = dataset[idx]

        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = image * std + mean
        image = torch.clamp(image, 0, 1)

        # Convert to PIL
        image_pil = transforms.ToPILImage()(image)

        # Get class name
        class_name = dataset.classes[label] if hasattr(dataset, 'classes') else f"class_{label}"

        # Draw label on image
        draw = ImageDraw.Draw(image_pil)
        try:
            font = ImageFont.truetype("Arial.ttf", 16)
        except:
            font = ImageFont.load_default()

        draw.text((10, 10), f"Class: {class_name}", fill=(255, 0, 0), font=font)

        # Save
        filename = f"{output_dir}/sample_{i + 1}_label_{label}_{class_name}.jpg"
        image_pil.save(filename, quality=95)
        print(f"  Saved: {filename}")

    print(f"\nSample images saved to '{output_dir}/' folder")


save_sample_images(train_dataset, num_images=5, output_dir=os.path.join(BASE_DIR, 'sample_images'))

# ==================== 6. CREATE DATA LOADERS ====================
print("\n" + "=" * 60)
print("STEP 3: Creating Data Loaders")
print("=" * 60)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Data loaders created:")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Train batches: {len(train_loader)}")
print(f"  Validation batches: {len(valid_loader)}")
print(f"  Test batches: {len(test_loader)}")

# ==================== 7. BUILD CNN MODEL (ตามตัวอย่างใน PDF) ====================
print("\n" + "=" * 60)
print("STEP 4: Building CNN Model (ResNet34 with Fine-tuning)")
print("=" * 60)


def get_net(device, num_classes=120):
    """
    สร้าง model ตามตัวอย่างใน PDF หน้า 2
    ใช้ ResNet34 pretrained และเพิ่ม fully connected layers
    """
    # โหลด ResNet34 pretrained
    finetune_net = torchvision.models.resnet34(weights=ResNet34_Weights.DEFAULT)

    # แก้ไข output layer สำหรับ 120 classes
    num_features = finetune_net.fc.in_features
    finetune_net.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )

    # ย้าย model ไปยัง device
    finetune_net = finetune_net.to(device)

    # Freeze convolution layers (optional)
    for param in finetune_net.parameters():
        param.requires_grad = True  # ปลดทั้งหมดให้ train ได้

    print(f"Model created: ResNet34 with {num_classes} output classes")
    print(f"Total parameters: {sum(p.numel() for p in finetune_net.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in finetune_net.parameters() if p.requires_grad):,}")

    return finetune_net


num_classes = len(train_dataset.classes)
model = get_net(device, num_classes=num_classes)

# ==================== 8. TRAINING FUNCTION ====================
print("\n" + "=" * 60)
print("STEP 5: Training Model")
print("=" * 60)


def train_model(model, train_loader, valid_loader, epochs=NUM_EPOCHS):
    criterion = nn.CrossEntropyLoss()

    # ใช้ SGD optimizer ตามตัวอย่างใน PDF
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    # หรือใช้ Adam ตามตัวเลือกใน PDF
    # optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # สำหรับบันทึก history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }

    print(f"Training for {epochs} epochs...")
    print(f"Optimizer: {optimizer.__class__.__name__}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Momentum: {MOMENTUM}")

    for epoch in range(epochs):
        start_time = time.time()

        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")

        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(valid_loader)

        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Save history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        epoch_time = time.time() - start_time

        print(f"\nEpoch {epoch + 1}/{epochs} ({epoch_time:.1f}s):")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {current_lr:.6f}")

    return model, history


model, history = train_model(model, train_loader, valid_loader, epochs=NUM_EPOCHS)

# ==================== 9. VISUALIZE TRAINING HISTORY ====================
print("\n" + "=" * 60)
print("STEP 6: Visualizing Training History")
print("=" * 60)


def plot_training_history(history):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Loss plot
    axes[0, 0].plot(history['train_loss'], label='Training Loss')
    axes[0, 0].plot(history['val_loss'], label='Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Accuracy plot
    axes[0, 1].plot(history['train_acc'], label='Training Accuracy')
    axes[0, 1].plot(history['val_acc'], label='Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Learning rate plot
    axes[1, 0].plot(history['lr'], label='Learning Rate', color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Final epoch comparison
    epochs = range(1, len(history['train_acc']) + 1)
    axes[1, 1].bar([e - 0.2 for e in epochs], history['train_acc'], width=0.4, label='Train', alpha=0.7)
    axes[1, 1].bar([e + 0.2 for e in epochs], history['val_acc'], width=0.4, label='Val', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].set_title('Accuracy per Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Training history plot saved as 'training_history.png'")


plot_training_history(history)

# ==================== 10. EVALUATE MODEL ====================
print("\n" + "=" * 60)
print("STEP 7: Evaluating Model on Test Set")
print("=" * 60)


def evaluate_model(model, test_loader):
    model.eval()
    test_correct = 0
    test_total = 0

    # สำหรับเก็บตัวอย่างที่ทำนายผิด
    incorrect_examples = []

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(test_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()

            # เก็บตัวอย่างที่ทำนายผิด
            incorrect_mask = predicted != labels
            if incorrect_mask.any():
                incorrect_indices = torch.where(incorrect_mask)[0]
                for idx in incorrect_indices:
                    incorrect_examples.append({
                        'image': inputs[idx].cpu(),
                        'predicted': predicted[idx].cpu().item(),
                        'true': labels[idx].cpu().item()
                    })

    test_acc = 100. * test_correct / test_total

    print(f"Test Results:")
    print(f"  Top-1 Accuracy: {test_acc:.2f}%")
    print(f"  Correct: {test_correct}/{test_total}")
    print(f"  Incorrect predictions: {len(incorrect_examples)}")

    return test_acc, incorrect_examples


test_acc, incorrect_examples = evaluate_model(model, test_loader)

# ==================== 11. VISUALIZE PREDICTIONS ====================
print("\n" + "=" * 60)
print("STEP 8: Visualizing Predictions")
print("=" * 60)


def visualize_predictions(model, test_loader, num_images=5):
    model.eval()

    # เก็บตัวอย่างสำหรับ visualization
    sample_images = []
    sample_preds = []
    sample_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            # เก็บบางตัวอย่าง
            for i in range(min(num_images, len(inputs))):
                sample_images.append(inputs[i].cpu())
                sample_preds.append(predicted[i].cpu().item())
                sample_labels.append(labels[i].cpu().item())

            if len(sample_images) >= num_images:
                break

    # สร้าง visualization
    fig, axes = plt.subplots(1, num_images, figsize=(15, 3))
    if num_images == 1:
        axes = [axes]

    for i in range(num_images):
        if i < len(sample_images):
            img = sample_images[i]

            # Denormalize
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img = img * std + mean
            img = torch.clamp(img, 0, 1)

            # Convert to numpy for plotting
            img_np = img.permute(1, 2, 0).numpy()

            axes[i].imshow(img_np)

            pred_class = test_dataset.classes[sample_preds[i]] if hasattr(test_dataset,
                                                                          'classes') else f"Class {sample_preds[i]}"
            true_class = test_dataset.classes[sample_labels[i]] if hasattr(test_dataset,
                                                                           'classes') else f"Class {sample_labels[i]}"

            # ตั้งสีตามความถูกต้อง
            color = 'green' if sample_preds[i] == sample_labels[i] else 'red'

            axes[i].set_title(f"Pred: {pred_class}\nTrue: {true_class}",
                              color=color, fontsize=10)
            axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'sample_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Sample predictions saved as 'sample_predictions.png'")

    # แสดงตัวอย่างที่ทำนายผิด
    if incorrect_examples and len(incorrect_examples) > 0:
        print(f"\nVisualizing incorrect predictions...")
        num_incorrect = min(3, len(incorrect_examples))
        fig2, axes2 = plt.subplots(1, num_incorrect, figsize=(12, 3))

        if num_incorrect == 1:
            axes2 = [axes2]

        for i in range(num_incorrect):
            example = incorrect_examples[i]
            img = example['image']

            # Denormalize
            img = img * std + mean
            img = torch.clamp(img, 0, 1)
            img_np = img.permute(1, 2, 0).numpy()

            axes2[i].imshow(img_np)

            pred_class = test_dataset.classes[example['predicted']] if hasattr(test_dataset,
                                                                               'classes') else f"Class {example['predicted']}"
            true_class = test_dataset.classes[example['true']] if hasattr(test_dataset,
                                                                          'classes') else f"Class {example['true']}"

            axes2[i].set_title(f"Pred: {pred_class}\nTrue: {true_class}",
                               color='red', fontsize=10)
            axes2[i].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, 'incorrect_predictions.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Incorrect predictions saved as 'incorrect_predictions.png'")


visualize_predictions(model, test_loader, num_images=5)

# ==================== 12. SAVE RESULTS ====================
print("\n" + "=" * 60)
print("STEP 9: Saving Results and Model")
print("=" * 60)

# Save model
torch.save({
    'model_state_dict': model.state_dict(),
    'history': history,
    'test_accuracy': test_acc,
    'classes': train_dataset.classes if hasattr(train_dataset, 'classes') else None,
    'config': {
        'batch_size': BATCH_SIZE,
        'epochs': NUM_EPOCHS,
        'learning_rate': LEARNING_RATE,
        'momentum': MOMENTUM
    }
}, os.path.join(BASE_DIR, 'dog_breed_model_complete.pth'))

print("Model saved as 'dog_breed_model_complete.pth'")

# Save history to CSV
history_df = pd.DataFrame({
    'epoch': range(1, len(history['train_loss']) + 1),
    'train_loss': history['train_loss'],
    'train_acc': history['train_acc'],
    'val_loss': history['val_loss'],
    'val_acc': history['val_acc'],
    'learning_rate': history['lr']
})
history_df.to_csv(os.path.join(BASE_DIR, 'training_history.csv'), index=False)
print("Training history saved as 'training_history.csv'")

# Save experiment summary
with open(os.path.join(BASE_DIR, 'experiment_summary.txt'), 'w') as f:
    f.write("=" * 50 + "\n")
    f.write("EXPERIMENT 3: Dog Breed Classification Report\n")
    f.write("=" * 50 + "\n\n")

    f.write("1. EXPERIMENT INFORMATION\n")
    f.write("-" * 30 + "\n")
    f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Device: {device}\n")
    f.write(f"Framework: PyTorch {torch.__version__}\n\n")

    f.write("2. DATASET INFORMATION\n")
    f.write("-" * 30 + "\n")
    f.write(f"Dataset: Stanford Dogs (Tiny subset)\n")
    f.write(f"Training samples: {len(train_dataset)}\n")
    f.write(f"Validation samples: {len(valid_dataset)}\n")
    f.write(f"Test samples: {len(test_dataset)}\n")
    f.write(f"Number of classes: {len(train_dataset.classes)}\n\n")

    f.write("3. MODEL ARCHITECTURE\n")
    f.write("-" * 30 + "\n")
    f.write("Base model: ResNet34 (pretrained on ImageNet)\n")
    f.write("Modified output: 256 -> 120 classes\n")
    f.write(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")
    f.write(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n\n")

    f.write("4. TRAINING CONFIGURATION\n")
    f.write("-" * 30 + "\n")
    f.write(f"Batch size: {BATCH_SIZE}\n")
    f.write(f"Epochs: {NUM_EPOCHS}\n")
    f.write(f"Optimizer: SGD with momentum\n")
    f.write(f"Learning rate: {LEARNING_RATE}\n")
    f.write(f"Momentum: {MOMENTUM}\n")
    f.write(f"Loss function: CrossEntropyLoss\n\n")

    f.write("5. RESULTS\n")
    f.write("-" * 30 + "\n")
    f.write(f"Final Training Accuracy: {history['train_acc'][-1]:.2f}%\n")
    f.write(f"Final Validation Accuracy: {history['val_acc'][-1]:.2f}%\n")
    f.write(f"Test Accuracy (Top-1): {test_acc:.2f}%\n\n")

    f.write("6. IMPROVEMENT SUGGESTIONS\n")
    f.write("-" * 30 + "\n")
    f.write("1. Increase dataset size with more augmentation techniques\n")
    f.write("2. Try different architectures (ResNet50, EfficientNet)\n")
    f.write("3. Implement learning rate scheduling (Cosine annealing)\n")
    f.write("4. Use ensemble methods with multiple models\n")
    f.write("5. Apply attention mechanisms for better feature extraction\n")
    f.write("6. Fine-tune more layers of the pretrained model\n")
    f.write("7. Use class balancing techniques for imbalanced data\n")

print("Experiment summary saved as 'experiment_summary.txt'")

# ==================== 13. DISPLAY FINAL OUTPUT ====================
print("\n" + "=" * 80)
print("EXPERIMENT COMPLETED SUCCESSFULLY!")
print("=" * 80)
print("\nGenerated Files:")
print("  1. sample_images/          - Sample training images with labels")
print("  2. training_history.png    - Loss and accuracy plots")
print("  3. training_history.csv    - Training history data")
print("  4. sample_predictions.png  - Sample predictions visualization")
print("  5. incorrect_predictions.png - Error cases visualization")
print("  6. dog_breed_model_complete.pth - Complete model checkpoint")
print("  7. experiment_summary.txt  - Detailed experiment report")
print("\nNext Steps:")
print("  1. Review the training plots in 'training_history.png'")
print("  2. Check predictions in 'sample_predictions.png'")
print("  3. Analyze error cases in 'incorrect_predictions.png'")
print("  4. Read the full report in 'experiment_summary.txt'")


# ==================== 14. BONUS: PREDICTION FUNCTION ====================
def predict_single_image(image_path, model, classes, device):
    """ทำนายภาพเดียว"""
    model.eval()

    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top3_prob, top3_catid = torch.topk(probabilities, 3)

        print(f"\nPrediction for: {image_path}")
        for i in range(3):
            class_name = classes[top3_catid[i]] if classes else f"Class {top3_catid[i]}"
            print(f"  {i + 1}. {class_name}: {top3_prob[i] * 100:.2f}%")

    except Exception as e:
        print(f"Error processing image: {e}")


# ทดสอบ predict ถ้ามีภาพตัวอย่าง
sample_dir = os.path.join(BASE_DIR, 'sample_images')
if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
    sample_image = os.path.join(sample_dir, os.listdir(sample_dir)[0])
    print(f"\nTesting prediction on: {sample_image}")
    predict_single_image(sample_image, model,
                         train_dataset.classes if hasattr(train_dataset, 'classes') else None,
                         device)

print("\n" + "=" * 80)
print("END OF EXPERIMENT 3: IMAGE CLASSIFICATION USING CNN")
print("=" * 80)