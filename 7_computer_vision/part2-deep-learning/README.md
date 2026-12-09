# Part 2 — Deep Learning & Core Computer Vision Tasks

> **Notebook:** `02_cnn_and_classification_with_pytorch.ipynb`
> **Tools:** Python · PyTorch · Torchvision

In Part 1 you designed filters by hand (blur, Sobel, Canny). Here, the network **learns** the filters itself from data. This part covers neural network fundamentals, convolutional neural networks (CNNs), the classic architectures that shaped the field, transfer learning, and the three core vision tasks: **classification, detection and segmentation**.

---

## Table of Contents

1. [Setup](#1-setup)
2. [Neural network essentials](#2-neural-network-essentials)
3. [The training loop](#3-the-training-loop)
4. [Convolutional neural networks](#4-convolutional-neural-networks-cnns)
5. [Image classification](#5-image-classification)
6. [Architecture milestones: LeNet, VGG, ResNet](#6-architecture-milestones)
7. [Transfer learning and fine-tuning](#7-transfer-learning-and-fine-tuning)
8. [Object detection](#8-object-detection)
9. [Image segmentation](#9-image-segmentation)
10. [Regularization, augmentation and debugging](#10-regularization-augmentation-and-debugging)
11. [Evaluation metrics](#11-evaluation-metrics)
12. [Common pitfalls](#12-common-pitfalls)
13. [Exercises and further reading](#13-exercises-and-further-reading)

---

## 1. Setup

```bash
pip install torch torchvision matplotlib
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using:", device)
```

---

## 2. Neural Network Essentials

### 2.1 Tensors
A **tensor** is PyTorch's n-dimensional array, like NumPy but with GPU support and automatic differentiation.

```python
x = torch.randn(8, 3, 224, 224)   # (batch, channels, height, width)  <- channel-first!
x = x.to(device)
```

Remember the layout change from Part 1: OpenCV uses `(H, W, C)`; PyTorch uses `(N, C, H, W)`. `torchvision.transforms.ToTensor()` handles this and scales pixels to [0, 1].

### 2.2 Layers
- **Linear (fully connected)**: `y = Wx + b`. Every input connects to every output.
- **Convolutional**: slides learnable kernels across the image (section 4).
- **Pooling**: downsamples feature maps.
- **Normalization (BatchNorm)**: stabilizes and speeds up training.
- **Dropout**: randomly zeroes activations during training to reduce overfitting.

### 2.3 Activation functions
Without non-linearity, stacking layers collapses into a single linear transformation. Activations let networks model complex patterns.

| Activation | Formula | Notes |
|---|---|---|
| **ReLU** | `max(0, x)` | Default choice; fast, but neurons can "die" |
| **Leaky ReLU** | `max(0.01x, x)` | Avoids dead neurons |
| **GELU** | smooth ReLU variant | Used in transformers (Part 3) |
| **Sigmoid** | `1 / (1 + e^-x)` | Output in (0,1); binary outputs |
| **Softmax** | `e^xi / Σ e^xj` | Turns scores into class probabilities |
| **Tanh** | output in (-1, 1) | Older networks, RNNs |

### 2.4 Loss functions
The loss measures how wrong the prediction is. Training means minimizing it.

| Task | Loss |
|---|---|
| Multi-class classification | `nn.CrossEntropyLoss()` (expects raw logits and integer labels; it applies softmax internally) |
| Binary classification | `nn.BCEWithLogitsLoss()` |
| Regression (e.g., box coordinates) | `nn.MSELoss()`, `nn.SmoothL1Loss()` |
| Segmentation | Cross-entropy, Dice loss |

### 2.5 A first network (MLP)
```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.net(x)
```
An MLP must flatten the image, losing spatial structure and needing huge parameter counts. That is the motivation for CNNs.

---

## 3. The Training Loop

### 3.1 Core ideas
- **Forward pass:** input → prediction
- **Loss:** compare prediction to the label
- **Backpropagation:** compute the gradient of the loss with respect to every weight using the chain rule (`loss.backward()`)
- **Optimizer step:** nudge weights in the direction that reduces the loss (`optimizer.step()`)

### 3.2 Optimizers
| Optimizer | Notes |
|---|---|
| **SGD (+ momentum)** | Simple, generalizes well, needs LR tuning |
| **Adam / AdamW** | Adaptive learning rates; fast, a good default |
| **LR schedulers** | `StepLR`, `CosineAnnealingLR`, `OneCycleLR` reduce the learning rate over time |

The **learning rate** is the single most important hyperparameter: too high and the loss explodes or oscillates; too low and training crawls.

### 3.3 Data loading
```python
transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.1307,), (0.3081,))          # MNIST mean/std
])
train_ds = torchvision.datasets.MNIST("data", train=True,  download=True, transform=transform)
test_ds  = torchvision.datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=256)
```

Key terms: **epoch** (one pass over the whole dataset), **batch** (a subset processed together), **iteration** (one batch update).

### 3.4 Full training and evaluation code
```python
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()            # clear old gradients
        logits = model(xb)               # forward
        loss = criterion(logits, yb)
        loss.backward()                  # backprop
        optimizer.step()                 # update weights
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
    return total_loss / n, correct / n

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
    return total_loss / n, correct / n

model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    te_loss, te_acc = evaluate(model, test_loader, criterion)
    print(f"Epoch {epoch+1}: train {tr_acc:.3f} | test {te_acc:.3f}")
```

### 3.5 Reading the curves
| Symptom | Diagnosis | Fix |
|---|---|---|
| Train and val both poor | **Underfitting** | Bigger model, train longer, better LR |
| Train great, val poor | **Overfitting** | More data, augmentation, dropout, weight decay |
| Loss is `NaN` | Exploding gradients / LR too high | Lower LR, gradient clipping |
| Loss doesn't move | LR too low, bug, or dead ReLUs | Check data labels, LR, initialization |

Always use `model.train()` and `model.eval()` correctly (BatchNorm and Dropout behave differently), and `torch.no_grad()` during evaluation.

---

## 4. Convolutional Neural Networks (CNNs)

### 4.1 Why convolutions?
Images have two key properties:
1. **Locality** — nearby pixels are strongly related
2. **Translation invariance** — a cat is a cat wherever it appears

A convolutional layer exploits both via **weight sharing**: the same small kernel is applied everywhere, so it needs far fewer parameters than a fully connected layer.

*Example:* a 224×224×3 image into a fully connected layer of 1000 units needs ~150 million weights; a 3×3 conv with 64 filters needs only 3·3·3·64 = 1,728.

### 4.2 Filters and feature maps
```python
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
```
- Each of the 16 **filters** is a 3×3×3 learnable kernel
- Each filter produces one **feature map** (an activation map showing where that pattern appears)
- Output shape here: `(N, 16, H, W)`

Output size formula:
```
out = floor((in + 2*padding - kernel) / stride) + 1
```

| Parameter | Effect |
|---|---|
| **kernel_size** | Receptive area (3×3 is the modern default) |
| **stride** | Step size; stride 2 halves resolution |
| **padding** | `padding=1` with 3×3 keeps spatial size ("same") |
| **out_channels** | Number of patterns learned |

### 4.3 Hierarchy of features
Early layers learn edges and color blobs (just like Sobel from Part 1!). Middle layers combine them into textures and parts (eyes, wheels). Deep layers represent whole objects. The **receptive field** (the region of the original image influencing a unit) grows with depth.

### 4.4 Pooling
Reduces spatial size, adds small-shift tolerance, and cuts computation.

```python
nn.MaxPool2d(kernel_size=2, stride=2)       # keeps the strongest activation per 2x2 window
nn.AvgPool2d(2)
nn.AdaptiveAvgPool2d(1)                      # Global Average Pooling: any size -> 1x1
```
Many modern networks replace large fully connected heads with **global average pooling**, reducing parameters and overfitting.

### 4.5 Batch normalization
`nn.BatchNorm2d(C)` normalizes each channel over the batch, allowing higher learning rates and faster, more stable training. Typical block order: **Conv → BatchNorm → ReLU**.

### 4.6 A simple CNN
```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 28 -> 14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))
```
Tip: print the shape after each stage when designing a network; shape mismatches are the #1 beginner error.

### 4.7 Visualizing what the network learned
```python
w = model.features[0].weight.data.cpu()          # (32, 1, 3, 3) first-layer filters
# plot each as a small image: they often resemble edge detectors
```
You can also register **forward hooks** to capture and plot intermediate feature maps, and use **Grad-CAM** to see which regions drove a prediction.

---

## 5. Image Classification

**Task:** assign one label to the whole image (e.g., "cat" vs "dog" vs "car").

**Standard recipe**
1. Choose a dataset (MNIST → Fashion-MNIST → CIFAR-10 → custom folder with `ImageFolder`)
2. Apply transforms (resize, augment, normalize)
3. Build or load a model
4. Train with cross-entropy and Adam/SGD
5. Evaluate accuracy, confusion matrix and per-class metrics
6. Inspect mistakes

```python
train_tf = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet stats
])
val_tf = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
dataset = torchvision.datasets.ImageFolder("data/train", transform=train_tf)
```
Folder layout for `ImageFolder`: `data/train/<class_name>/*.jpg`.

**Inference on a single image**
```python
model.eval()
with torch.no_grad():
    probs = F.softmax(model(img_tensor.unsqueeze(0).to(device)), dim=1)
    conf, pred = probs.max(1)
```

---

## 6. Architecture Milestones

### 6.1 LeNet-5 (1998)
Yann LeCun's pioneering digit recognizer: `Conv → Pool → Conv → Pool → FC → FC → Output`. Only ~60k parameters. Proved the conv-pool-FC pattern works. The right architecture to start with on MNIST.

### 6.2 AlexNet (2012)
Won ImageNet by a huge margin using ReLU, dropout and GPUs, igniting the deep learning boom.

### 6.3 VGG (2014)
**Idea:** stack many small **3×3** convolutions. Two 3×3 convs have the same receptive field as one 5×5 but fewer parameters and more non-linearity.

```
[Conv3x3 ×2] → MaxPool → [Conv3x3 ×2] → MaxPool → [Conv3x3 ×3] → ... → FC → FC → FC
```
Very uniform and easy to understand (VGG-16, VGG-19), but heavy: ~138M parameters, mostly in the FC layers.

### 6.4 ResNet (2015)
**Problem:** simply stacking more layers made networks *harder to train* (the **degradation problem**: deeper models had higher training error, caused by vanishing gradients and optimization difficulty).

**Solution: residual (skip) connections.** Instead of learning a mapping `H(x)` directly, a block learns the **residual** `F(x) = H(x) - x`, and outputs:

```
output = F(x) + x
```

```
x ──────────────┐
│               │ (identity shortcut)
Conv-BN-ReLU    │
Conv-BN         │
│               │
└──── (+) ──────┘
       ReLU
```

Why it works:
- Gradients flow directly through the shortcut, so very deep networks (50, 101, 152+ layers) train well
- If a layer isn't useful, it can just learn `F(x) ≈ 0` and pass the input through
- Shortcut with a 1×1 conv (projection) is used when dimensions change

```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))       # the residual connection
```

ResNet-18/34 use these basic blocks; ResNet-50/101/152 use **bottleneck blocks** (1×1 → 3×3 → 1×1) for efficiency.

### 6.5 Later ideas (brief)
- **Inception/GoogLeNet** — parallel multi-scale convolutions
- **DenseNet** — each layer connects to all previous layers
- **MobileNet / EfficientNet** — lightweight designs (depthwise separable convolutions, compound scaling) for mobile and efficient inference

### 6.6 Comparison
| Model | Year | Depth | Key idea |
|---|---|---|---|
| LeNet-5 | 1998 | 5 | First practical CNN |
| AlexNet | 2012 | 8 | ReLU, dropout, GPU |
| VGG-16 | 2014 | 16 | Small 3×3 filter stacks |
| ResNet-50 | 2015 | 50 | Residual connections |

---

## 7. Transfer Learning and Fine-Tuning

Training from scratch needs lots of data and compute. Instead, reuse a model **pretrained on ImageNet** (1.2M images, 1000 classes). Early layers already detect general features (edges, textures) useful for almost any image task.

### Strategy 1 — Feature extraction (small dataset)
Freeze the backbone, train only a new classifier head.

```python
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False                       # freeze everything

model.fc = nn.Linear(model.fc.in_features, num_classes)   # new trainable head
model = model.to(device)

optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
```

### Strategy 2 — Fine-tuning (medium dataset)
Unfreeze some or all layers and train with a **small learning rate**, using a higher rate for the new head.

```python
for p in model.layer4.parameters():               # unfreeze last block
    p.requires_grad = True

optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(),     "lr": 1e-3},
])
```

### Which to choose?
| Your data | Similar to ImageNet | Very different |
|---|---|---|
| **Small** | Feature extraction | Fine-tune a few top layers carefully |
| **Large** | Fine-tune all | Fine-tune all (or train from scratch) |

**Remember:** use the same preprocessing (resize, normalization with ImageNet mean/std) the pretrained model was trained with. `weights.transforms()` gives you the right one.

---

## 8. Object Detection

**Task:** find *what* is in the image **and where** — output a set of `(class, bounding box, confidence)`.

### 8.1 Bounding boxes
Two common formats:
- **`(x_min, y_min, x_max, y_max)`** — corners (Torchvision's format)
- **`(x_center, y_center, width, height)`** — YOLO format (usually normalized to 0–1)

### 8.2 IoU (Intersection over Union)
Measures how well a predicted box overlaps the ground truth.

```
IoU = Area of Overlap / Area of Union      (0 = no overlap, 1 = perfect)
```

```python
def iou(a, b):                                    # boxes as (x1, y1, x2, y2)
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0
```
A detection is usually counted correct when IoU ≥ 0.5.

### 8.3 Key concepts
- **Anchor boxes:** predefined boxes of various sizes/aspect ratios the model refines
- **Non-Maximum Suppression (NMS):** many overlapping boxes fire for one object; NMS keeps the highest-confidence box and removes others with IoU above a threshold (`torchvision.ops.nms`)
- **Confidence threshold:** discard low-score detections
- **Detection loss** = classification loss + box regression loss (+ objectness)

### 8.4 Detector families
| Family | Approach | Characteristics |
|---|---|---|
| **R-CNN → Fast R-CNN → Faster R-CNN** | **Two-stage:** (1) propose regions (Region Proposal Network), (2) classify and refine each | More accurate, slower |
| **YOLO** (You Only Look Once) | **One-stage:** divide the image into a grid; each cell predicts boxes and classes in a single pass | Very fast, real-time |
| **SSD, RetinaNet** | One-stage with multi-scale feature maps / focal loss for class imbalance | Balanced speed and accuracy |
| **DETR** | Transformer-based, no anchors or NMS | Connects to Part 3 |

Evolution of R-CNN: *R-CNN* ran a CNN on ~2000 region crops (very slow) → *Fast R-CNN* shared one feature map across regions → *Faster R-CNN* learned the region proposals too.

### 8.5 Using a pretrained detector
```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
det = fasterrcnn_resnet50_fpn(weights=weights).eval().to(device)
preprocess = weights.transforms()

with torch.no_grad():
    out = det([preprocess(img_tensor).to(device)])[0]    # dict: boxes, labels, scores
keep = out["scores"] > 0.6
boxes, labels = out["boxes"][keep], out["labels"][keep]
```
For YOLO, the `ultralytics` package provides a simple training and inference API.

### 8.6 Metrics
**Precision**, **Recall**, **AP** (area under the precision-recall curve for one class), **mAP** (mean AP over classes, often at IoU 0.5 and 0.5:0.95).

---

## 9. Image Segmentation

**Task:** classify **every pixel**. A much finer-grained output than boxes.

| Type | What it does | Example |
|---|---|---|
| **Semantic segmentation** | Labels each pixel by class; all objects of a class share a label | All "person" pixels are one color, even for 5 people |
| **Instance segmentation** | Separates individual objects of the same class | Person #1, Person #2, … each get their own mask |
| **Panoptic segmentation** | Semantic + instance together | "Stuff" (sky, road) plus "things" (cars, people) |

### 9.1 Fully Convolutional Networks (FCN)
Replace the final fully connected layers with convolutions so the network outputs a spatial map instead of a single vector.

### 9.2 U-Net
Originally for biomedical imaging, now ubiquitous. An **encoder–decoder** with **skip connections**:

```
Input ─► [Encoder: conv + downsample] ─► Bottleneck ─► [Decoder: upsample + conv] ─► Mask
              │                                              ▲
              └──────── skip connections (concatenate) ──────┘
```

- **Encoder** (contracting path) captures *what* is in the image (context)
- **Decoder** (expanding path) recovers *where* (resolution) using transposed convolutions or interpolation
- **Skip connections** copy high-resolution features from encoder to decoder to restore fine boundary details
- Works well with small datasets plus augmentation

Output: `(N, num_classes, H, W)`; the loss is pixel-wise cross-entropy, often combined with **Dice loss** for imbalanced classes.

### 9.3 Mask R-CNN
Extends Faster R-CNN with a mask branch for **instance segmentation** (`torchvision.models.detection.maskrcnn_resnet50_fpn`).

### 9.4 Metrics
- **Pixel accuracy** — can be misleading with a large background
- **IoU / Jaccard per class** and **mIoU**
- **Dice coefficient** = `2|A∩B| / (|A| + |B|)`

---

## 10. Regularization, Augmentation and Debugging

**Fighting overfitting**
- Data augmentation (flips, crops, color jitter, rotations, MixUp/CutMix)
- Dropout and weight decay (`AdamW(..., weight_decay=1e-2)`)
- Early stopping (stop when val loss stops improving)
- More data, smaller model, transfer learning

**Practical tips**
- Overfit a tiny batch first; if the model can't memorize 10 images, you have a bug
- Set seeds for reproducibility: `torch.manual_seed(0)`
- Save the best checkpoint: `torch.save(model.state_dict(), "best.pt")`
- Use mixed precision (`torch.autocast`) for speed on GPUs
- Track runs with TensorBoard or Weights & Biases

---

## 11. Evaluation Metrics

| Task | Metrics |
|---|---|
| Classification | Accuracy, precision, recall, F1, confusion matrix, top-5 accuracy |
| Detection | IoU, precision/recall, AP, mAP |
| Segmentation | Pixel accuracy, mIoU, Dice |

For imbalanced data, accuracy alone is misleading (95% "no disease" images means a model that always says "no disease" scores 95%). Use precision/recall/F1.

---

## 12. Common Pitfalls

- Applying softmax before `CrossEntropyLoss` (it already includes it)
- Forgetting `optimizer.zero_grad()` so gradients accumulate across batches
- Forgetting `model.eval()` at inference (Dropout/BatchNorm misbehave)
- Evaluating on training data or **data leakage** between train and test
- Using different normalization at inference than at training
- Wrong tensor layout `(H, W, C)` instead of `(C, H, W)`
- Fine-tuning with too large a learning rate and destroying pretrained features
- Not shuffling the training set
- Mismatch between number of classes and final layer size

---

## 13. Exercises and Further Reading

**Exercises**
1. Train an MLP and a CNN on Fashion-MNIST; compare accuracy and parameter counts.
2. Visualize the first-layer filters and feature maps of your trained CNN.
3. Implement a `BasicBlock` and build a small ResNet; compare with the same network without skip connections.
4. Fine-tune ResNet-18 on a small custom dataset (e.g., 3 classes of your own photos) using both feature extraction and full fine-tuning.
5. Run a pretrained Faster R-CNN on your own images; tune the confidence and NMS thresholds.
6. Write your own IoU and NMS functions and verify against `torchvision.ops`.
7. Train a tiny U-Net on a binary segmentation dataset and report Dice score.

**Further reading**
- PyTorch tutorials (pytorch.org/tutorials)
- Stanford CS231n lecture notes
- *Deep Residual Learning for Image Recognition* (He et al., 2015)
- *U-Net* (Ronneberger et al., 2015)
- *You Only Look Once* (Redmon et al., 2016)
- *Dive into Deep Learning* (d2l.ai)

**Next:** Part 3 — Vision Transformers (`03_vision_transformer_with_pytorch.ipynb`)