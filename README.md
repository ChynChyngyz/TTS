# TTS Model Project

This project implements a full text-to-speech (TTS) pipeline similar to
Tacotron.\
It includes dataset conversion, model architecture, training loop,
inference tools, and visualization utilities.

## 📁 Project Structure

    project/
    │
    ├── config.py
    ├── convert_dataset.py
    ├── dataset.py
    ├── model.py
    ├── trainer.py
    ├── tester.py
    ├── inference.py
    ├── train.py
    ├── update_config.py
    ├── test.py

------------------------------------------------------------------------

## 📄 File Descriptions

### **config.py**

Holds all configuration parameters for the model, training process, and
dataset.

### **convert_dataset.py**

Converts raw `.txt + .wav` dataset into numeric format (`.npy` files)
and creates: - mel spectrograms\
- vocabulary\
- metadata\
- train/val splits

### **dataset.py**

Defines PyTorch Datasets and DataLoaders for training/validation.

### **model.py**

Defines the entire neural TTS model: - TextEncoder\
- Attention\
- Decoder\
- TTSModel wrapper

### **trainer.py**

Implements training loop, validation, losses, scheduler, checkpoints.

### **tester.py**

Tools for debugging: - visualize mel - visualize attention - test
inference - compare predicted vs target mel

### **train.py**

Main script to start full training.

### **inference.py**

Runs text‑to‑speech inference and generates audio using Griffin-Lim.

### **update_config.py**

Updates config based on generated vocabulary.

### **test.py**

Quick model test on synthetic input.

------------------------------------------------------------------------

## 🚀 How to Train

    python train.py   --train_dir converted_dataset/train   --val_dir converted_dataset/val   --vocab_path converted_dataset/vocab.json   --epochs 100   --batch_size 16

------------------------------------------------------------------------

## 🎤 How to Run Inference

    python inference.py --model trained_model.pt --text "Hello world"
