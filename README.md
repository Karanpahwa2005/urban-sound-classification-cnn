# Urban Sound Classification using Deep Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Analysis-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-yellow)

A Deep Learning project that classifies environmental sounds into 10 categories (e.g., Dog Barking, Sirens, Drilling) using Mel Spectrograms and Convolutional Neural Networks (CNN).

## 📌 Overview
This project processes raw audio files from the **UrbanSound8K** dataset, converts them into visual representations (Mel Spectrograms), and trains a CNN to classify the sound source.

**The 10 Classes:**
* Air Conditioner, Car Horn, Children Playing, Dog Bark, Drilling, Engine Idling, Gun Shot, Jackhammer, Siren, Street Music.

## 📂 Project Structure
```text
Sound_Project/
├── UrbanSound8K/       # Raw Dataset (Not uploaded to GitHub)
├── preprocessing.py    # Script to convert Audio -> Spectrograms
├── main.py             # CNN Training & Evaluation script
├── X_data.npy          # Processed features (Not uploaded)
├── y_data.npy          # Processed labels (Not uploaded)
├── accuracy_plot.png   # Training performance graph
├── confusion_matrix.png # Model evaluation matrix
└── README.md           # Project documentation
📊 Methodology
Feature Extraction: Used librosa to convert audio waveforms into Mel Spectrograms.

Preprocessing: Converted amplitude to Decibels (log scale) to match human hearing.

Model Architecture: A 4-block CNN with Conv2D, MaxPooling, and Dropout layers.

📈 Results
Accuracy
The model achieves approximately 90% accuracy on the test set.

Confusion Matrix
The matrix below shows model performance across all 10 classes. Distinct sounds like "Gun Shot" and "Siren" have high accuracy, while mechanical sounds like "Drilling" and "Jackhammer" can occasionally be confused.

🚀 How to Run
Clone the repository:

Bash

git clone [https://github.com/YOUR_USERNAME/urban-sound-classification-cnn.git](https://github.com/YOUR_USERNAME/urban-sound-classification-cnn.git)
cd urban-sound-classification-cnn
Install dependencies:

Bash

pip install -r requirements.txt
Download Dataset: Download UrbanSound8K from Kaggle and place it in the project folder.

Run Processing:

Bash

python preprocessing.py
Train Model:

Bash

python main.py
Created by [Karan Pahwa]