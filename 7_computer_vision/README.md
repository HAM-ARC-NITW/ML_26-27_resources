# Computer Vision

Computer vision is a field of artificial intelligence that trains machines to see, interpret, and make decisions from digital images and video. Instead of just capturing pixels, models spot patterns, identify objects, and extract meaning from visual data.

## Repository structure

```text
computer_vision/
├── README.md
├── requirements.txt
├── part-1-image-processing-opencv/
│   └── 01_image_processing_with_opencv.ipynb
├── part-2-deep-learning-pytorch/
│   └── 02_cnn_and_classification_with_pytorch.ipynb
└── part-3-vision-transformers/
    └── 03_vision_transformer_with_pytorch.ipynb
```

## Part 1 — Image Representation, Processing & Feature Extraction
**Tools: Python, NumPy, Matplotlib, OpenCV**

- Digital images: pixels, dimensions, resolution and channels
- Images as arrays, matrices and tensors; flattening and normalization
- Grayscale, RGB/BGR and HSV color spaces
- Color channel inspection and manipulation
- Resizing, cropping, flipping, rotation and basic geometric transforms
- Brightness, contrast and histogram equalization
- Image arithmetic, thresholding and bitwise operations
- Filtering: mean, Gaussian and median blur; sharpening
- Convolution kernels and image gradients
- Edge detection: Sobel and Canny
- Morphological operations and contours
- Feature detection and matching: overview of corners, SIFT/ORB

**Notebook:** `01_image_processing_with_opencv.ipynb`

## Part 2 — Deep Learning & Core Computer Vision Tasks
**Tools: Python, PyTorch, Torchvision**

- Neural network essentials: tensors, layers, activations and loss
- Training loop, optimizers, backpropagation and evaluation
- Convolutional neural networks (CNNs): filters, feature maps and pooling
- Image classification
- Common architecture ideas: LeNet, VGG, ResNet and residual connections
- Transfer learning and fine-tuning
- Object detection: bounding boxes, IoU and the YOLO/R-CNN family
- Image segmentation: semantic vs instance segmentation; U-Net overview

**Notebook:** `02_cnn_and_classification_with_pytorch.ipynb`

## Part 3 — Vision Transformers (ViT)
**Tools: Python, PyTorch, Torchvision**

- Why transformers for vision?
- Attention and self-attention intuition
- Splitting an image into patches
- Patch embeddings and positional embeddings
- Transformer encoder and classification token
- Vision Transformer (ViT) architecture
- CNNs vs ViTs: strengths, limitations and use cases
- Using a pretrained ViT and fine-tuning for image classification

**Notebook:** `03_vision_transformer_with_pytorch.ipynb`

## Getting started

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open the notebooks in order. Part 1 uses a local image file; replace `IMAGE_PATH` in the notebook with the path to an image on your machine. Parts 2 and 3 use torchvision datasets and pretrained model weights, so the first run may download data/model files.

## Learning approach

1. Read the short concept notes in each notebook.
2. Run each cell and inspect the visual output.
3. Change parameters and observe how the result changes.
4. Complete the small exercises at the end of each notebook.

## Requirements

Python 3.10+ is recommended. A GPU is helpful for deep-learning notebooks but not required for the small examples.
