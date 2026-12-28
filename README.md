# Deepfake Image Detection

Face is real or fake? This project answers that using **DenseNet121** and transfer learning.

## How it works

```
video → frames → find the face → align and crop → label → DenseNet121 → real or fake
```

- **Faces:** found and aligned with MTCNN
- **Labels:** `0` is real, `1` is fake
- **Model:** DenseNet121 pretrained on ImageNet, with a small classifier on top

## Results

| Notebook | Dataset | Accuracy | F1 score |
|---|---|---|---|
| `kaggle_densenet.ipynb` | Kaggle faces (validation split) | **92.8%** | 0.928 |
| `custom_densenet.ipynb` | My own set: 500 real, 500 fake | **73.5%** | 0.781 |

## What's inside

| Path | What it does |
|---|---|
| `pre-processing/extract_frame.py` | Pulls frames out of videos |
| `pre-processing/detect_face.py` | Finds and aligns faces |
| `pre-processing/resize_label.py` | Resizes and labels each face |
| `kaggle_densenet.ipynb` | Trains and tests on the Kaggle dataset |
| `custom_densenet.ipynb` | Trains and tests on my own dataset |

The datasets and trained models aren't included.

## Built with

Python · TensorFlow · OpenCV · scikit-learn · MTCNN
