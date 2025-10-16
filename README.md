CIFAR-10 Image Classifier (ResNet18 and Transfer Learning)

This project is a complete deep learning image classifier built with PyTorch using transfer learning. It trains a pretrained ResNet18 model on the CIFAR-10 dataset, evaluates its performance, and visualizes predictions. The goal is to demonstrate practical machine learning skills and build a real-world portfolio project from start to finish.

What This Project Does
	•	Loads and preprocesses the CIFAR-10 image dataset
	•	Uses a pretrained ResNet18 model for transfer learning
	•	Trains a classifier to recognize 10 image categories
	•	Evaluates accuracy on a test dataset
	•	Saves the trained model for future use
	•	Visualizes sample predictions with true vs. predicted labels

Project Structure

ai_portfolio/
├─ app/                     (Optional) Streamlit or API app for deployment
├─ data/                    Automatically downloaded dataset
├─ models/                  Saved trained models
├─ notebooks/
│  └─ 01_image_classifier.ipynb   Main notebook with all training code
├─ src/                     Future Python scripts (optional)
├─ tests/                   Optional unit tests
├─ requirements.txt         Dependencies
├─ Makefile                 Handy commands for training and running
└─ README.md                This file

Quickstart Guide
	1.	Create and activate the environment:
conda create -n ai-portfolio python=3.10 -y
conda activate ai-portfolio

2.	Install dependencies:
⁠pip install pandas numpy scikit-learn matplotlib jupyter ipykernel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name ai-portfolio --display-name "ai-portfolio"

3.	Run the notebook:
jupyter notebook notebooks/01_image_classifier.ipynb

Model Training Details
	•	Dataset: CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html)
60,000 color images (32x32 pixels), 10 classes
	•	Transforms: Resize to 224x224, normalization to ImageNet statistics, random horizontal flip
	•	Model: torchvision.models.resnet18 pretrained on ImageNet
All layers frozen except the final classification layer
	•	Optimizer: Adam, learning rate 1e-3
	•	Loss: CrossEntropyLoss
	•	Epochs: 3 (increase this for better accuracy)
	•	Batch Size: 32 (can increase if using GPU)



Example Results

Replace the placeholder below with your actual test results:

Test Accuracy: XX.XX%

Saving and Loading the Model

After training, the model is saved to:
models/cifar10_resnet18.pth

Load the model later with:
import torch
from torchvision import models

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
model.fc = torch.nn.Linear(model.fc.in_features, 10)

model.load_state_dict(torch.load("models/cifar10_resnet18.pth", map_location="cpu"))
model.eval()



GPU Acceleration (Optional, NVIDIA Only)

If you have an NVIDIA GPU, install the CUDA-enabled PyTorch version for faster training:
conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

Check that PyTorch detects your GPU:
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

The notebook will automatically use the GPU if available:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Tips for Reproducibility
	•	Run all notebook cells top-to-bottom the first time
	•	Move heavy logic to Python scripts inside src/ once stable
	•	Set seeds for reproducibility if needed:
import torch, random, numpy as np
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

Bonus: Streamlit inference app

A small web app to upload images and get CIFAR-10 predictions.

Setup:
```bash
conda create -n cifarapp python=3.12 -y
conda activate cifarapp
pip install -r requirements.txt

Roadmap (Ideas for Improvement)
	•	Move training loop to src/train.py script
	•	Add confusion matrix and per-class accuracy
	•	Build a Streamlit app for image upload and prediction
	•	Try unfreezing more layers for higher accuracy
	•	Experiment with custom datasets

Credits
	•	Dataset: CIFAR-10 (Krizhevsky, 2009)
	•	Pretrained Model: ResNet18 from torchvision.models
	•	Framework: PyTorch (https://pytorch.org/)