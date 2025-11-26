# EfficientViT Edge

EfficientViT Edge is a lightweight and efficient vision transformer implementation designed for edge devices. This repository provides a minimal starter codebase for training and evaluating the EfficientViT model on image classification tasks.

## Features

- **Efficient Attention**: Implements a compact attention mechanism using depthwise convolutions for token mixing.
- **Customizable Model**: Easily configurable model depth, embedding dimensions, and number of heads.
- **Dataset Support**: Preconfigured for CIFAR-10 and CIFAR-100 datasets.
- **Training Pipeline**: Includes training, validation, and checkpoint saving utilities.

## Repository Structure
├── configs/
│   └── default.yaml # Configuration file for training  
├── data/
│   └── datasets.py # Dataset and dataloader utilities  
├── models/
│   └── efficientvit.py # EfficientViT model implementation  
├── utils/
│   └── utils.py # Utility functions (e.g., validation, checkpoint saving)  
├── train.py # Training script  
├── requirements.txt # Python dependencies  
├── LICENSE # MIT License  
└── README.md # Project documentation  

## Requirements

- Python 3.8 or higher
- PyTorch 2.0 or higher
- Additional dependencies listed in `requirements.txt`

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Configuration

The training configuration is defined in `configs/default.yaml`. Key parameters include:

```yaml
dataset: cifar10          # Dataset name (e.g., cifar10 or cifar100)
img_size: 32             # Input image size
batch_size: 64           # Batch size for training
epochs: 100              # Number of training epochs
lr: 0.001                # Learning rate
device: cuda             # Device to use (cuda or cpu)
```

## Training

To train the EfficientViT model, run:

```bash
python train.py --config configs/default.yaml
```

## Pretrained Models

Pretrained models for CIFAR-10 and CIFAR-100 are available for quick evaluation. Download the pretrained weights from the [Releases](https://github.com/your-repo/releases) section and place them in the `checkpoints/` directory.

## Evaluation

To evaluate a pretrained model, use the following command:

```bash
python train.py --config configs/default.yaml --evaluate --weights checkpoints/model.pth
```

Replace `checkpoints/model.pth` with the path to your pretrained model.

## Contributing

We welcome contributions to improve EfficientViT Edge! To contribute:

1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Submit a pull request with a clear description of your changes.

Please ensure your code adheres to the repository's coding style and includes relevant tests.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.