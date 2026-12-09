# Part 1 — Image Representation, Processing & Feature Extraction

> **Notebook:** `01_image_processing_with_opencv.ipynb`
> **Tools:** Python · NumPy · Matplotlib · OpenCV

Before a model can "see", an image has to be understood as data. This part builds that foundation: what an image really is, how to change it, how to clean it up, and how to pull out useful structure (edges, shapes, keypoints) using classical computer vision. Everything here is also the groundwork for Parts 2 and 3, where neural networks learn these operations on their own.

---

## Table of Contents

1. [Setup](#1-setup)
2. [Digital images: pixels, resolution, channels](#2-digital-images-pixels-resolution-and-channels)
3. [Images as arrays, matrices and tensors](#3-images-as-arrays-matrices-and-tensors)
4. [Color spaces: Grayscale, RGB/BGR, HSV](#4-color-spaces)
5. [Color channel inspection and manipulation](#5-color-channel-inspection-and-manipulation)
6. [Geometric transforms](#6-geometric-transforms)
7. [Brightness, contrast and histograms](#7-brightness-contrast-and-histograms)
8. [Image arithmetic, thresholding, bitwise operations](#8-image-arithmetic-thresholding-and-bitwise-operations)
9. [Filtering and blurring](#9-filtering-blur-and-sharpening)
10. [Convolution, kernels and gradients](#10-convolution-kernels-and-image-gradients)
11. [Edge detection](#11-edge-detection-sobel-and-canny)
12. [Morphological operations and contours](#12-morphological-operations-and-contours)
13. [Feature detection and matching](#13-feature-detection-and-matching)
14. [Typical pipeline](#14-a-typical-classical-pipeline)
15. [Common pitfalls](#15-common-pitfalls)
16. [Further reading](#16-further-reading)

---

## 1. Setup

```bash
pip install numpy matplotlib opencv-python
```

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("image.jpg")          # loads as BGR, uint8
if img is None:
    raise FileNotFoundError("Check the image path")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb); plt.axis("off"); plt.show()
```

**Important:** OpenCV loads images in **BGR** order, while Matplotlib expects **RGB**. Forgetting this conversion is the most common cause of "why does my image look blue?".

---

## 2. Digital Images: Pixels, Resolution and Channels

A digital image is a grid of tiny samples called **pixels** (picture elements). Each pixel stores one or more numbers describing intensity or color.

| Concept | Meaning |
|---|---|
| **Pixel** | Smallest unit of an image; holds intensity value(s) |
| **Dimensions** | Height × Width (in pixels), e.g. 1080 × 1920 |
| **Resolution** | How many pixels describe the scene. More pixels = more detail (and more memory). Also used for DPI/PPI when printing |
| **Channels** | Number of values per pixel. Grayscale = 1, color (RGB) = 3, color + transparency (RGBA) = 4 |
| **Bit depth** | Bits per value. Standard is 8-bit → integers 0–255 (`uint8`). Medical/RAW images may use 12/16-bit |

```python
print(img.shape)   # (height, width, channels)  e.g. (480, 640, 3)
print(img.dtype)   # uint8
print(img.size)    # total number of values = H * W * C
```

Memory for an uncompressed 8-bit image = `H × W × C` bytes. A 1920×1080 RGB image is about 6 MB in memory, regardless of whether the JPEG file on disk is only 300 KB (compression only applies to the file).

---

## 3. Images as Arrays, Matrices and Tensors

To a computer, an image is just a NumPy array.

- **Grayscale image** → 2D matrix `(H, W)`
- **Color image** → 3D array `(H, W, C)`
- **Batch of images** → 4D array `(N, H, W, C)`
- **Deep learning frameworks (PyTorch)** use channel-first order: `(N, C, H, W)`

```python
pixel = img[100, 200]        # [B, G, R] at row 100, col 200
patch = img[50:150, 80:220]  # slicing = cropping (rows first, then columns!)
img[0:50, 0:50] = [0, 255, 0] # paint a green square (BGR)
```

### Flattening
Classical ML models (SVM, logistic regression) need a 1D vector:

```python
flat = img.flatten()          # shape (H*W*C,)
```
Flattening destroys spatial structure, which is one reason CNNs (Part 2) work better on images.

### Normalization
Neural networks train best when inputs are small and centered.

```python
img_float = img.astype(np.float32) / 255.0            # scale to [0, 1]
mean, std = img_float.mean(), img_float.std()
img_std = (img_float - mean) / std                     # standardization (zero mean, unit variance)
```

Always convert to `float` **before** arithmetic. `uint8` arithmetic wraps around (250 + 10 = 4 in NumPy), which silently corrupts images.

---

## 4. Color Spaces

A **color space** is a way of organizing the numbers that describe color.

### 4.1 Grayscale
Single channel representing brightness only. Reduces data by 3× and is enough for many tasks (edges, shapes, text).

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```
Conversion uses a weighted sum matching human perception:
`Gray = 0.299·R + 0.587·G + 0.114·B` (green contributes most because our eyes are most sensitive to it).

### 4.2 RGB / BGR
Additive model: every color is a mix of **Red, Green, Blue** intensities. Great for displays, but the three channels are all affected by lighting, so it is poor for "find all red objects" kind of tasks.

### 4.3 HSV
Separates *what color it is* from *how bright it is*:

| Channel | Meaning | OpenCV range |
|---|---|---|
| **H**ue | The color type (red, green, blue…) as an angle | 0–179 |
| **S**aturation | Color purity (0 = gray/white, max = vivid) | 0–255 |
| **V**alue | Brightness | 0–255 |

HSV is far better for **color-based segmentation** because lighting mostly changes V while hue stays roughly stable.

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Isolate blue objects
lower = np.array([100, 150, 50])
upper = np.array([130, 255, 255])
mask = cv2.inRange(hsv, lower, upper)
result = cv2.bitwise_and(img, img, mask=mask)
```

Note that red wraps around the hue circle (near 0 and near 179), so it needs two ranges combined.

Other spaces worth knowing: **LAB** (perceptually uniform, good for color distance), **YCrCb** (used in JPEG and skin detection).

---

## 5. Color Channel Inspection and Manipulation

```python
b, g, r = cv2.split(img)             # separate channels
merged = cv2.merge([b, g, r])        # recombine

# Visualize each channel as grayscale
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, ch, name in zip(axes, (r, g, b), ("Red", "Green", "Blue")):
    ax.imshow(ch, cmap="gray"); ax.set_title(name); ax.axis("off")
plt.show()
```

Things you can do with channels:

- **Swap channels** (`cv2.merge([r, g, b])`) to create color-shifted effects
- **Zero out a channel** to remove a color: `img2 = img.copy(); img2[:, :, 2] = 0` removes red
- **Boost one channel** to warm or cool an image
- **Inspect which channel has the best contrast** for your task (often the green channel for natural scenes)
- **Per-channel histograms** to see color balance (section 7)

---

## 6. Geometric Transforms

These change *where* pixels are, not their values.

```python
h, w = img.shape[:2]

# Resize
small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)   # best for shrinking
big   = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # good for enlarging

# Crop (pure slicing)
crop = img[100:300, 150:400]

# Flip: 0 = vertical, 1 = horizontal, -1 = both
flipped = cv2.flip(img, 1)

# Rotate around the center by 45 degrees
M = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 1.0)
rotated = cv2.warpAffine(img, M, (w, h))

# Translate (shift) by 50px right and 30px down
M = np.float32([[1, 0, 50], [0, 1, 30]])
shifted = cv2.warpAffine(img, M, (w, h))
```

**Interpolation** decides how new pixel values are estimated when resizing: `INTER_NEAREST` (fastest, blocky), `INTER_LINEAR` (default), `INTER_CUBIC` (smoother, slower), `INTER_AREA` (best for downscaling).

**Transform families:**

| Transform | Preserves | Needs |
|---|---|---|
| Rigid (rotate + translate) | Distances and angles | 2 points |
| Affine | Parallel lines | 3 point pairs (`getAffineTransform`) |
| Perspective (homography) | Straight lines only | 4 point pairs (`getPerspectiveTransform`) |

Perspective transforms are how document scanners "flatten" a photographed page.

These same operations are used for **data augmentation** in deep learning: flips, rotations and crops create extra training samples.

---

## 7. Brightness, Contrast and Histograms

### Brightness and contrast
```python
# new_pixel = alpha * pixel + beta
# alpha (>1 raises contrast), beta (shifts brightness)
adjusted = cv2.convertScaleAbs(img, alpha=1.3, beta=40)
```

### Histograms
A histogram counts how many pixels have each intensity value. It reveals exposure problems at a glance:

- Mass on the **left** → underexposed (dark)
- Mass on the **right** → overexposed (washed out)
- **Narrow** peak → low contrast

```python
plt.hist(gray.ravel(), bins=256, range=(0, 256))
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
```

### Histogram equalization
Redistributes intensities so they span the full range, which boosts global contrast.

```python
equalized = cv2.equalizeHist(gray)
```

For color images, equalize only the brightness channel (e.g., the V in HSV or Y in YCrCb) to avoid color distortion.

### CLAHE (adaptive equalization)
Plain equalization can amplify noise and over-brighten. **CLAHE** works on small tiles and limits contrast amplification:

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
better = clahe.apply(gray)
```

### Gamma correction
Non-linear brightness change: `out = 255 * (in / 255) ** gamma`. Gamma < 1 brightens dark regions, gamma > 1 darkens.

---

## 8. Image Arithmetic, Thresholding and Bitwise Operations

### Arithmetic
```python
added   = cv2.add(img1, img2)                       # saturated addition (clips at 255)
blended = cv2.addWeighted(img1, 0.7, img2, 0.3, 0)  # alpha blend
diff    = cv2.absdiff(img1, img2)                   # change detection / motion
```
`cv2.add` **saturates** (250 + 10 = 255), whereas NumPy `img1 + img2` **wraps around** (250 + 10 = 4). Prefer OpenCV functions.

### Thresholding
Converts grayscale to a binary image (foreground/background).

```python
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
_, otsu   = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
adaptive  = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 11, 2)
```

| Method | Use when |
|---|---|
| **Global** (fixed value) | Lighting is uniform |
| **Otsu** | Histogram has two clear peaks; picks the threshold automatically |
| **Adaptive** | Lighting varies across the image (e.g., photographed documents) |

### Bitwise operations
Work on binary masks and are the backbone of masking, cut-outs and overlays: `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`.

```python
masked = cv2.bitwise_and(img, img, mask=mask)   # keep only pixels where mask is white
```

---

## 9. Filtering, Blur and Sharpening

Filtering replaces each pixel with a function of its neighborhood. The main goals are **noise removal** and **detail enhancement**.

```python
mean_blur   = cv2.blur(img, (5, 5))
gauss_blur  = cv2.GaussianBlur(img, (5, 5), 0)
median_blur = cv2.medianBlur(img, 5)
bilateral   = cv2.bilateralFilter(img, 9, 75, 75)
```

| Filter | How it works | Best for |
|---|---|---|
| **Mean (box)** | Average of the neighborhood | Quick smoothing; blurs edges too |
| **Gaussian** | Weighted average, center pixels count more | General noise reduction, pre-step before edge detection |
| **Median** | Takes the median of the neighborhood | **Salt-and-pepper noise**; preserves edges well |
| **Bilateral** | Averages only similar-intensity neighbors | Smoothing while keeping edges sharp (slower) |

Larger kernels = stronger blur. Kernel sizes should be odd (3, 5, 7…).

### Sharpening
Sharpening boosts high-frequency detail (edges).

```python
kernel = np.array([[ 0, -1,  0],
                   [-1,  5, -1],
                   [ 0, -1,  0]])
sharp = cv2.filter2D(img, -1, kernel)

# Unsharp masking: original + amount * (original - blurred)
blur = cv2.GaussianBlur(img, (9, 9), 10)
unsharp = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
```

---

## 10. Convolution, Kernels and Image Gradients

### Convolution
A small matrix called a **kernel** (or filter) slides across the image. At every position, multiply the kernel with the pixels beneath it and sum the result into one output pixel.

```
Image patch      Kernel          Output pixel
[1 2 3]          [0 1 0]
[4 5 6]    *     [1 -4 1]   ->   sum(patch * kernel)
[7 8 9]          [0 1 0]
```

Different kernels produce different effects: blur, sharpen, edge detect, emboss. Key parameters: **kernel size**, **stride** (step size), and **padding** (how borders are handled, e.g. `BORDER_REFLECT`).

```python
custom = cv2.filter2D(gray, -1, np.ones((5, 5), np.float32) / 25)  # same as a 5x5 mean blur
```

> **Why this matters:** a CNN (Part 2) is made of convolutions too, but instead of hand-designed kernels, the network *learns* the kernel values from data.

### Image gradients
A gradient measures how fast intensity changes. Large gradients = edges.

- **Gradient magnitude:** `G = sqrt(Gx² + Gy²)`
- **Gradient direction:** `θ = arctan(Gy / Gx)`

```python
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)   # horizontal changes -> vertical edges
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)   # vertical changes -> horizontal edges
magnitude = cv2.magnitude(gx, gy)
```

Use `CV_64F` (or `CV_32F`) so negative gradients aren't clipped, then take absolute values or magnitude before displaying.

---

## 11. Edge Detection: Sobel and Canny

**Edges** are boundaries where intensity changes sharply. They outline objects and carry most of an image's structural information.

### Sobel
Computes first-order derivatives with 3×3 (or larger) kernels:

```
Gx = [-1 0 1]     Gy = [-1 -2 -1]
     [-2 0 2]          [ 0  0  0]
     [-1 0 1]          [ 1  2  1]
```
Simple and fast, but gives thick, noisy edges.

### Laplacian
Second-order derivative; detects edges in all directions but is very noise-sensitive: `cv2.Laplacian(gray, cv2.CV_64F)`.

### Canny (the standard)
A multi-stage algorithm:

1. **Gaussian blur** to reduce noise
2. **Gradient computation** (magnitude + direction)
3. **Non-maximum suppression**: thin edges to 1 pixel by keeping only local maxima along the gradient direction
4. **Double thresholding**: strong edges (above high threshold), weak edges (between thresholds), discarded (below low)
5. **Edge tracking by hysteresis**: keep weak edges only if connected to strong ones

```python
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, threshold1=50, threshold2=150)
```

A common rule of thumb: high threshold ≈ 2–3× the low threshold. Tune by looking at the output, or derive from the median pixel intensity.

---

## 12. Morphological Operations and Contours

### Morphology
Shape-based operations on **binary** images using a **structuring element** (kernel shape: rectangle, ellipse, cross).

```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
erosion  = cv2.erode(binary, kernel, iterations=1)
dilation = cv2.dilate(binary, kernel, iterations=1)
opening  = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
closing  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
```

| Operation | Effect | Typical use |
|---|---|---|
| **Erosion** | Shrinks white regions | Remove small specks, separate touching objects |
| **Dilation** | Grows white regions | Fill gaps, join broken parts |
| **Opening** (erode → dilate) | Removes small white noise, keeps size | Noise cleanup |
| **Closing** (dilate → erode) | Fills small black holes | Close gaps inside objects |
| **Gradient** (dilate − erode) | Outline of objects | Boundary extraction |
| **Top-hat / Black-hat** | Small bright / dark details | Uneven illumination fixes |

### Contours
A **contour** is a curve joining continuous boundary points of the same intensity. Use them to find and measure shapes.

```python
contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

out = img.copy()
for c in contours:
    area = cv2.contourArea(c)
    if area < 500:            # ignore tiny noise
        continue
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)   # simplified polygon
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    print(f"area={area:.0f}, vertices={len(approx)}")     # 3=triangle, 4=rectangle, many=circle
cv2.drawContours(out, contours, -1, (0, 0, 255), 1)
```

Useful measurements: area, perimeter, bounding box, minimum enclosing circle, centroid (via `cv2.moments`), convex hull.

**Typical object counting pipeline:** grayscale → blur → threshold → morphological cleanup → find contours → filter by area → count.

---

## 13. Feature Detection and Matching

**Features** (keypoints) are distinctive, repeatable image locations (corners, blobs) with a **descriptor** (a numeric fingerprint of the surrounding patch) so the same point can be recognized in another image, even if it is rotated, scaled or lit differently.

### Corners
- **Harris corner detector**: `cv2.cornerHarris(gray, 2, 3, 0.04)`
- **Shi-Tomasi** ("good features to track"): `cv2.goodFeaturesToTrack(gray, 100, 0.01, 10)`

Corners are good features because shifting a window in *any* direction changes the content, unlike flat areas or straight edges.

### SIFT (Scale-Invariant Feature Transform)
Robust to scale, rotation and moderate lighting changes. Produces 128-dimensional float descriptors. Accurate but slower. (Patent expired; available in main OpenCV as `cv2.SIFT_create()`.)

### ORB (Oriented FAST and Rotated BRIEF)
Fast, free, and uses compact **binary** descriptors, so it is ideal for real-time and mobile applications. Slightly less robust than SIFT.

```python
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

# Binary descriptors -> Hamming distance
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)

vis = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None, flags=2)
```

For SIFT use `cv2.NORM_L2`, and apply **Lowe's ratio test** (keep a match only if best distance < 0.75 × second-best) to remove false matches.

### What matching enables
- **Panorama stitching** and image alignment (estimate a homography with `cv2.findHomography` + RANSAC)
- **Object recognition** by template/keypoint matching
- **Visual tracking** and **SLAM** / 3D reconstruction

### Overview table

| Detector | Speed | Robustness | Descriptor | Matching norm |
|---|---|---|---|---|
| Harris / Shi-Tomasi | Very fast | Not scale-invariant | none | n/a |
| SIFT | Slow | Excellent | 128-D float | L2 |
| ORB | Very fast | Good | 256-bit binary | Hamming |

---

## 14. A Typical Classical Pipeline

```
Load image
   ↓
Resize / normalize
   ↓
Convert color space (gray / HSV)
   ↓
Denoise (Gaussian / median)
   ↓
Enhance (CLAHE / threshold)
   ↓
Extract structure (edges / contours / keypoints)
   ↓
Measure, match or classify
```

---

## 15. Common Pitfalls

- **BGR vs RGB** confusion when mixing OpenCV and Matplotlib
- `uint8` **overflow** when using NumPy arithmetic; convert to float or use `cv2.add`
- **Rows come first:** `img[y, x]`, but OpenCV point/size arguments use `(x, y)` and `(width, height)`
- `cv2.imread` returns `None` silently on a wrong path
- Forgetting to **blur before edge detection or thresholding**, which leads to noisy outputs
- Applying histogram equalization **per RGB channel**, which shifts colors
- Using a fixed threshold on unevenly lit images (use adaptive or Otsu)
- Slicing returns a **view**, not a copy: use `.copy()` before editing

---

## 16. Further Reading


**Further reading**
- OpenCV Python tutorials (docs.opencv.org)
- *Computer Vision: Algorithms and Applications* — Richard Szeliski (free online)
- *Digital Image Processing* — Gonzalez & Woods

**Next:** Part 2 — Deep Learning & Core Computer Vision Tasks (`02_cnn_and_classification_with_pytorch.ipynb`)