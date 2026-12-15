
# DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on Edge Devices

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official implementation of the paper:

**DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on Edge Devices with Dual-Branch Lightweight Attention**

Submitted in IEEE Access (2025).

The proposed DBLA-MobileNetV2 architecture achieves **98.30% accuracy** on the Rice Leaf Diseases dataset while running at **12.4 FPS** on NVIDIA Jetson Nano with TensorRT FP16 quantization.

## Highlights
- Dual-branch architecture with independent SE attention modules
- Lightweight design: only +6.84% parameters and +6.67% FLOPs over MobileNetV2 baseline
- Real-time performance on Jetson Nano (12.4 FPS, 97.9% accuracy)
- Custom arm-mounted hardware prototype for field deployment
- Tested on >1,200 live images in real rice fields
- Training notebook and pretrained Keras weights included

## Repository Contents
- `rice-leaf-disease-mobilenetv2_1.ipynb`: training and evaluation notebook (data loading, MobileNetV2 baseline, DBLA-MobileNetV2, ablations, Grad-CAM).
- `models/dbla_rice_model.keras`: pretrained DBLA-MobileNetV2 (FP32, Keras format). This is the checkpoint evaluated in the notebook (98.30% test accuracy).
- `inference.py`: minimal single-image inference example.
- `class_names.json`: class order of the output layer.
- `results/dbla_mobilenetv2_history.pkl`: training history.
- `images/`: hardware prototype, GUI screenshot and figures.
- `requirements.txt`: Python dependencies.

## Pretrained Model
`models/dbla_rice_model.keras` is a full Keras model (architecture and weights). Load it with:
```python
import tensorflow as tf
model = tf.keras.models.load_model("models/dbla_rice_model.keras")
```
Trained and tested with TensorFlow/Keras 2.19.0.

**Input and preprocessing**
- RGB image, resized to 224 x 224 (3 channels), batch size 32 during training.
- `tf.keras.applications.mobilenet_v2.preprocess_input` is applied (pixel values scaled from [0, 255] to [-1, 1]). Do not rescale by 1/255.
- Output: softmax over 5 classes.

**Class order** (output index, alphabetical folder order, also in `class_names.json`)

| Index | Class |
|---|---|
| 0 | brown_spot |
| 1 | healthy |
| 2 | leaf_blast |
| 3 | leaf_scald |
| 4 | tungro |

Example:
```bash
python inference.py path/to/leaf.jpg
```

## Hardware Prototype
![Hardware Prototype](images/dev_stick.PNG)

Custom arm-mounted stick-shaped device with:
- NVIDIA Jetson Nano (4GB)
- Logitech C310 HD Webcam
- 7-inch display
- 20,000 mAh power bank (~8-10 hours operation)

## Graphical User Interface
![GUI](images/guitum.png)

## Quick Start

1. Clone the repository:
```bash
git clone https://github.com/mtasci42/DBLA-MobileNetV2.git
cd DBLA-MobileNetV2
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run single-image inference with the pretrained model:
```bash
python inference.py path/to/leaf.jpg
```

4. Or open the notebook for training/experiments:
```bash
jupyter notebook rice-leaf-disease-mobilenetv2_1.ipynb
```
The notebook expects the dataset split under `./output/train/` and `./output/test/` (5 class sub-folders each; 5000 training and 1000 test images).

## Dataset
The model was trained on the publicly available Rice Leaf Diseases dataset from Kaggle (6000 images in total, 5 classes):
- Brown Spot
- Healthy
- Leaf Blast
- Leaf Scald
- Tungro

Dataset links:
- [Dataset 1](https://www.kaggle.com/datasets/vbookshelf/rice-leaf-diseases)
- [Dataset 2](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset)

## Citation

If you use this code or model in your research, please cite:

```bibtex
@article{tasci2026dbla,
  title={DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on Edge Devices with Dual-Branch Lightweight Attention},
  author={Tasci, Mustafa},
  journal={IEEE Access},
  year={2026},
  doi={10.1109/ACCESS.2026.3662799},
  publisher={IEEE}
}
```

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact
Mustafa Tasci - mtasci@bandirma.edu.tr

Project Link: https://github.com/mtasci42/DBLA-MobileNetV2
