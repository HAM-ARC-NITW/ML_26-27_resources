# Part 3 — Vision Transformers (ViT)

> **Notebook:** `03_vision_transformer_with_pytorch.ipynb`
> **Tools:** Python · PyTorch · Torchvision

Transformers revolutionized language modeling, and in 2020 the paper *"An Image is Worth 16x16 Words"* showed they can match or beat CNNs on images too. This part explains the ideas behind the Vision Transformer (ViT) step by step: attention, patches, embeddings, the encoder, the full architecture, how it compares with CNNs, and how to fine-tune a pretrained ViT.

---

## Table of Contents

1. [Setup](#1-setup)
2. [Why transformers for vision?](#2-why-transformers-for-vision)
3. [Attention and self-attention](#3-attention-and-self-attention)
4. [Multi-head attention](#4-multi-head-self-attention)
5. [Splitting an image into patches](#5-splitting-an-image-into-patches)
6. [Patch embeddings and positional embeddings](#6-patch-embeddings-and-positional-embeddings)
7. [The transformer encoder and the class token](#7-the-transformer-encoder-and-the-classification-token)
8. [The full ViT architecture](#8-the-full-vit-architecture)
9. [ViT variants and the wider family](#9-vit-variants-and-the-wider-family)
10. [CNNs vs ViTs](#10-cnns-vs-vits)
11. [Using a pretrained ViT](#11-using-a-pretrained-vit)
12. [Fine-tuning for classification](#12-fine-tuning-a-vit-for-image-classification)
13. [Visualizing attention](#13-visualizing-attention)
14. [Training tips and pitfalls](#14-training-tips-and-pitfalls)
15. [Further reading](#15-further-reading)

---

## 1. Setup

```bash
pip install torch torchvision matplotlib
# optional: pip install timm   (large library of pretrained vision models)
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```

A GPU is strongly recommended for fine-tuning; ViTs are heavier than small CNNs.

---

## 2. Why Transformers for Vision?

### Limits of CNNs
- **Local receptive fields:** a conv layer only sees a small neighborhood. Capturing global context (e.g., relating the left and right ends of an image) requires many stacked layers.
- **Built-in assumptions (inductive biases):** locality and translation equivariance are helpful with little data, but can restrict what a model can learn with a lot of data.

### What transformers offer
- **Global context from the first layer:** every patch can attend to every other patch immediately.
- **Scalability:** performance keeps improving as data and model size grow, following the same scaling behavior that made large language models successful.
- **Unified architecture:** the same transformer design works for text, images, audio and video, which makes multimodal models (like CLIP) natural.
- **Flexible, content-dependent weighting:** attention weights are computed from the input itself, unlike a conv kernel whose weights are fixed after training.

### The key insight
Treat an image like a **sentence**: cut it into patches and treat each patch like a **word (token)**.

---

## 3. Attention and Self-Attention

### 3.1 Intuition
When you read "The animal didn't cross the street because **it** was too tired", you figure out that "it" refers to "animal" by looking at other words. **Attention** lets a model weigh which other elements are relevant when processing each element.

In vision: while processing a patch of a dog's ear, the model might attend strongly to the patch containing the dog's face, and little to the background sky.

### 3.2 Queries, Keys and Values
Each token (patch) is projected into three vectors:

| Vector | Role | Analogy |
|---|---|---|
| **Query (Q)** | What am I looking for? | A search query |
| **Key (K)** | What do I contain / offer? | A document's label |
| **Value (V)** | The actual information to pass on | The document's content |

### 3.3 Scaled dot-product attention

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) · V
```

Step by step:
1. **Similarity:** `Q Kᵀ` gives a score for every pair of tokens (an N×N matrix)
2. **Scale:** divide by `√d_k` to keep values from growing too large (which would make softmax saturate)
3. **Softmax:** convert scores into weights that sum to 1 per row
4. **Weighted sum:** combine the Value vectors using these weights

```python
class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, x):                          # x: (B, N, dim)
        Q, K, V = self.q(x), self.k(x), self.v(x)
        attn = (Q @ K.transpose(-2, -1)) * self.scale   # (B, N, N)
        attn = attn.softmax(dim=-1)
        return attn @ V                             # (B, N, dim)
```

It is **self**-attention because Q, K and V all come from the same input sequence.

### 3.4 Cost
The attention matrix is `N × N`, so compute and memory grow **quadratically** with the number of tokens. This is why ViT uses patches (e.g., 196 tokens) rather than individual pixels (50,176 tokens for a 224×224 image).

---

## 4. Multi-Head Self-Attention

Instead of one attention operation, run **h** of them in parallel ("heads"), each with its own Q, K, V projections working in a smaller subspace (`d_head = dim / h`). Then concatenate and project.

Why: different heads can specialize, e.g., one tracks spatial neighbors, another tracks similar textures, another tracks object parts.

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # each (B, heads, N, dh)
        attn = (q @ k.transpose(-2, -1)) * self.dh ** -0.5    # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)     # merge heads
        return self.proj(out)
```

PyTorch also provides `nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)` and the fused `F.scaled_dot_product_attention`.

---

## 5. Splitting an Image into Patches

A ViT with patch size **P** divides an `H × W` image into a grid of non-overlapping `P × P` patches.

```
Image 224 × 224, patch size 16
→ (224 / 16) × (224 / 16) = 14 × 14 = 196 patches
Each patch: 16 × 16 × 3 = 768 raw values
```

- Number of tokens: `N = (H × W) / P²`
- Smaller patches → more tokens → finer detail but quadratically more attention cost
- Common choices: P = 16 (ViT-B/16) or P = 32 (ViT-B/32, cheaper)

```python
# Manual patchify with unfold
x = torch.randn(1, 3, 224, 224)
P = 16
patches = x.unfold(2, P, P).unfold(3, P, P)                  # (1, 3, 14, 14, 16, 16)
patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1, 196, 3 * P * P)
print(patches.shape)                                         # torch.Size([1, 196, 768])
```

Visualizing these patches as a grid on an image is a great first exercise in the notebook.

---

## 6. Patch Embeddings and Positional Embeddings

### 6.1 Patch embedding
Each flattened patch is mapped by a **learnable linear projection** to the model's embedding dimension `D` (e.g., 768). Efficient trick: a convolution whose **kernel size and stride both equal the patch size** does patchify + linear projection in a single step.

```python
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_ch=3, dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                     # (B, 3, 224, 224)
        x = self.proj(x)                      # (B, dim, 14, 14)
        return x.flatten(2).transpose(1, 2)   # (B, 196, dim)
```

### 6.2 Why positional embeddings?
Self-attention treats its input as an **unordered set**. If you shuffled the patches, the output would not care. But where a patch is located matters (sky is at the top, wheels at the bottom). So we add information about each patch's position.

- ViT uses **learnable 1D positional embeddings**, one vector per position, added to the patch embeddings: `z₀ = [patch embeddings] + E_pos`
- Alternatives: fixed sinusoidal encodings, 2D-aware embeddings, relative position biases (Swin), rotary embeddings
- When fine-tuning at a **different resolution**, the number of patches changes, and the positional embeddings must be **interpolated** (`F.interpolate` on the 2D grid)

```python
self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))   # +1 for the class token
nn.init.trunc_normal_(self.pos_embed, std=0.02)
```

---

## 7. The Transformer Encoder and the Classification Token

### 7.1 The [CLS] token
Borrowed from BERT: a **learnable vector** is prepended to the patch sequence. Through attention it gathers information from all patches, and its final output state serves as the **summary of the whole image**, which is fed to the classification head.

```
tokens = [ CLS | patch₁ | patch₂ | ... | patch₁₉₆ ]     # 197 tokens
```

(Some models skip the CLS token and use **global average pooling** over patch outputs instead. Both work.)

### 7.2 Encoder block
Each of the `L` identical blocks has:

1. **LayerNorm → Multi-Head Self-Attention → residual add**
2. **LayerNorm → MLP (feed-forward network) → residual add**

```
x = x + MSA( LN(x) )
x = x + MLP( LN(x) )
```

- **LayerNorm** normalizes across the feature dimension for each token (this "pre-norm" placement trains more stably)
- **MLP:** `Linear(D, 4D) → GELU → Linear(4D, D)`, applied to each token independently
- **Residual connections:** the same idea as ResNet from Part 2

```python
class EncoderBlock(nn.Module):
    def __init__(self, dim=768, heads=12, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = MultiHeadSelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(drop),
        )
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
```

---

## 8. The Full ViT Architecture

```
Image (3×224×224)
   ↓  split into 16×16 patches (196 patches)
   ↓  linear projection → patch embeddings (196 × D)
   ↓  prepend [CLS] token → (197 × D)
   ↓  add positional embeddings
   ↓  Transformer Encoder × L
        [ LN → MHSA → + ]
        [ LN → MLP  → + ]
   ↓  final LayerNorm
   ↓  take [CLS] output (D)
   ↓  MLP head (Linear) → class logits
```

### Complete minimal implementation
```python
class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_ch=3, num_classes=1000,
                 dim=768, depth=12, heads=12, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_ch, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.Sequential(*[EncoderBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)                              # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)               # (B, 1, D)
        x = torch.cat([cls, x], dim=1)                       # (B, N+1, D)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])                            # use the CLS token

model = ViT(img_size=32, patch_size=4, num_classes=10, dim=192, depth=6, heads=3)   # small, for CIFAR-10
print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")
```

### Standard sizes (from the original paper)
| Model | Layers (L) | Hidden dim (D) | MLP size | Heads | Params |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3072 | 12 | ~86M |
| ViT-Large | 24 | 1024 | 4096 | 16 | ~307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | ~632M |

Naming: **ViT-B/16** means Base model with 16×16 patches.

### A key result: data matters
Trained from scratch on a **small** dataset (like ImageNet-1k alone), ViTs perform *worse* than similarly sized ResNets, because they lack the locality prior. Pretrained on **large** datasets (ImageNet-21k, JFT-300M), they match or beat the best CNNs while using less compute to pretrain. This is why **pretrained ViTs plus fine-tuning** is the practical way to use them.

---

## 9. ViT Variants and the Wider Family

| Model | Main idea |
|---|---|
| **DeiT** | Data-efficient training of ViT on ImageNet-1k using strong augmentation and **knowledge distillation** (a distillation token) |
| **Swin Transformer** | Attention in **shifted local windows** with a hierarchical (multi-scale) structure; linear cost, good for detection and segmentation |
| **PVT / Hierarchical ViTs** | Pyramid structures like CNN feature pyramids |
| **MAE (Masked Autoencoders)** | Self-supervised pretraining: mask ~75% of patches and reconstruct them |
| **DINO / DINOv2** | Self-supervised ViT features with strong semantic quality (even visible object segmentation in attention) |
| **CLIP** | ViT image encoder trained with text to align images and captions; enables zero-shot classification |
| **DETR** | Transformer-based object detection without anchors or NMS |
| **SegFormer / Segmenter** | Transformers for semantic segmentation |
| **SAM** | ViT-based "Segment Anything" promptable segmentation |
| **ConvNeXt** | A modernized pure CNN borrowing transformer-era design choices, showing CNNs remain competitive |

---

## 10. CNNs vs ViTs

| Aspect | CNN | Vision Transformer |
|---|---|---|
| **Core operation** | Convolution (local, weight-shared) | Self-attention (global, content-dependent) |
| **Inductive bias** | Strong: locality, translation equivariance | Weak: learned mostly from data |
| **Receptive field** | Grows slowly with depth | Global from layer 1 |
| **Data needs** | Works well on small/medium datasets | Needs large-scale pretraining (or heavy augmentation / distillation) |
| **Compute scaling** | Linear in image size | Quadratic in number of tokens |
| **Scalability** | Gains saturate earlier | Keeps improving with data and model size |
| **Speed on small inputs** | Often faster and lighter | Heavier |
| **Long-range relationships** | Harder | Natural |
| **Interpretability** | Feature maps, Grad-CAM | Attention maps (with caveats) |
| **Multimodal fit** | Needs adaptation | Same architecture as text transformers |
| **Best for** | Edge devices, small datasets, real-time tasks | Large-scale tasks, transfer learning, multimodal systems |

### When to use which
- **Small dataset, no pretrained weights, mobile or embedded:** a CNN (ResNet, MobileNet, EfficientNet)
- **Pretrained available, accuracy matters, GPU available:** fine-tune a ViT (or Swin/ConvNeXt)
- **Dense prediction (detection, segmentation):** hierarchical models (Swin) or hybrids
- **Image-text tasks:** CLIP-style ViT encoders

**Reality check:** the gap is narrower than hype suggests. Well-trained modern CNNs (ConvNeXt, EfficientNetV2) are competitive, and **hybrids** (conv stem plus transformer blocks) combine the best of both.

---

## 11. Using a Pretrained ViT

### Torchvision
```python
from torchvision.models import vit_b_16, ViT_B_16_Weights

weights = ViT_B_16_Weights.DEFAULT
model = vit_b_16(weights=weights).to(device).eval()
preprocess = weights.transforms()          # resize 256 -> center crop 224 + ImageNet normalization

from PIL import Image
img = Image.open("cat.jpg").convert("RGB")
x = preprocess(img).unsqueeze(0).to(device)

with torch.no_grad():
    probs = model(x).softmax(dim=1)
top5 = probs.topk(5)
categories = weights.meta["categories"]
for p, i in zip(top5.values[0], top5.indices[0]):
    print(f"{categories[i]:<25} {p.item():.3f}")
```

### Inspecting the model
```python
print(model)                       # encoder layers, class_token, pos_embedding, heads
print(model.heads)                 # classification head
print(model.hidden_dim, model.patch_size, model.image_size)
```

### Alternative: `timm`
```python
import timm
model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)
```
`timm` offers hundreds of pretrained ViT, DeiT, Swin, and more, with a consistent API.

---

## 12. Fine-tuning a ViT for Image Classification

### Step 1: Data
```python
weights = ViT_B_16_Weights.DEFAULT
mean, std = weights.transforms().mean, weights.transforms().std

train_tf = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean, std),
])
val_tf = T.Compose([
    T.Resize(256), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(mean, std),
])

train_ds = torchvision.datasets.ImageFolder("data/train", transform=train_tf)
val_ds   = torchvision.datasets.ImageFolder("data/val",   transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=2)
num_classes = len(train_ds.classes)
```
(For a quick demo you can use CIFAR-10 or Oxford Pets and resize images to 224×224.)

### Step 2: Replace the head
```python
model = vit_b_16(weights=weights)
model.heads = nn.Linear(model.hidden_dim, num_classes)    # new classification head
model = model.to(device)
```

### Step 3: Choose a strategy
| Strategy | How | When |
|---|---|---|
| **Linear probing** | Freeze the backbone, train only the head | Tiny datasets, fastest, cheap |
| **Partial fine-tuning** | Unfreeze last few encoder blocks + head | Medium data |
| **Full fine-tuning** | Train everything with a small LR | Larger data, best accuracy |

```python
# Linear probing
for p in model.parameters():
    p.requires_grad = False
for p in model.heads.parameters():
    p.requires_grad = True

# Or: unfreeze the last 2 blocks as well
for blk in model.encoder.layers[-2:]:
    for p in blk.parameters():
        p.requires_grad = True
```

### Step 4: Optimizer and schedule
```python
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.05)      # small LR for full fine-tuning
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```
Typical learning rates: ~1e-3 for a new head only; ~1e-5 to 5e-5 for the backbone. A short **warmup** helps stability.

### Step 5: Train and evaluate
```python
def run_epoch(loader, train=True):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)      # gradient clipping
            optimizer.step()
        loss_sum += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return loss_sum / total, correct / total

best = 0
for epoch in range(10):
    tr = run_epoch(train_loader, True)
    va = run_epoch(val_loader, False)
    scheduler.step()
    print(f"Epoch {epoch+1}: train acc {tr[1]:.3f} | val acc {va[1]:.3f}")
    if va[1] > best:
        best = va[1]; torch.save(model.state_dict(), "vit_best.pt")
```

### Different resolution?
Fine-tuning at a higher resolution (e.g., 384) often boosts accuracy; the positional embeddings are interpolated automatically in many libraries (`timm` handles this via `img_size=`).

### Memory tips
Reduce batch size, use mixed precision (`torch.autocast(device_type="cuda", dtype=torch.float16)` with `GradScaler`), use gradient accumulation, or choose a smaller model (ViT-Small, DeiT-Tiny).

---

## 13. Visualizing Attention

Understanding what the model attends to is a highlight of ViTs.

**Approach 1: CLS-token attention.** Extract attention weights from the last block (using a hook or `timm`'s attention outputs), take the row for the CLS token over the patch tokens, average over heads, reshape to the `14×14` grid, upsample to image size, and overlay on the image.

```python
# Conceptual outline
attn = last_block_attention            # (heads, 197, 197)
cls_attn = attn[:, 0, 1:].mean(0)      # CLS -> patches, averaged over heads
heat = cls_attn.reshape(14, 14)
heat = F.interpolate(heat[None, None], size=(224, 224), mode="bilinear")[0, 0]
plt.imshow(img); plt.imshow(heat.cpu(), alpha=0.5, cmap="jet")
```

**Approach 2: Attention rollout.** Multiply attention matrices across layers (adding the identity for residuals) to trace information flow from input to output.

**Approach 3: Grad-CAM adaptations** for transformers.

Caveat: attention maps are a useful hint, not a full explanation of the model's reasoning.

You can also visualize learned **positional embeddings** by plotting the cosine similarity between each position's embedding and all others; they typically form 2D-grid-like structure even though they were never told about rows and columns.

---

## 14. Training Tips and Pitfalls

- **Don't train a big ViT from scratch on a small dataset.** Use pretrained weights, or use a small ViT with heavy augmentation (RandAugment, MixUp, CutMix) and long training.
- **Match preprocessing:** same input size and normalization as the pretrained weights.
- **Use a low learning rate** for fine-tuning and **AdamW** with weight decay; SGD tends to be less stable for transformers.
- **Warmup + cosine decay** schedule is standard.
- **Layer-wise learning rate decay** (lower LR for earlier layers) often improves fine-tuning.
- **Gradient clipping** helps stability.
- **Replace the head** and make sure the number of outputs equals the number of classes.
- **Mind memory:** attention cost scales with N²; halving the patch size quadruples the tokens and multiplies attention cost by 16.
- **Positional embeddings** must be interpolated when changing resolution.
- Use `model.eval()` and `torch.no_grad()` for inference; LayerNorm doesn't depend on batch stats, but Dropout does.
- Check for **class imbalance**; use weighted loss or sampling if needed.

---

## 15. Further Reading

**Further reading**
- *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (Dosovitskiy et al., 2020)
- *Attention Is All You Need* (Vaswani et al., 2017)
- *Training data-efficient image transformers & distillation through attention* (DeiT, 2021)
- *Swin Transformer* (Liu et al., 2021)
- *Masked Autoencoders Are Scalable Vision Learners* (He et al., 2021)
- *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, 2021)
- The Illustrated Transformer (Jay Alammar)
- Hugging Face and `timm` documentation

**Course recap**
- **Part 1:** how images are represented and processed with hand-crafted operations
- **Part 2:** how CNNs learn features automatically and solve classification, detection and segmentation
- **Part 3:** how Vision Transformers replace convolutions with global self-attention