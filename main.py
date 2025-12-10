import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import os

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ==========================================
# 1. LOAD DATA
# ==========================================
print("Loading preprocessed data...")

# Check if files exist before loading
if not os.path.exists('X_data.npy') or not os.path.exists('y_data.npy'):
    print("❌ Error: X_data.npy or y_data.npy not found!")
    print("Please wait for preprocessing.py to finish completely.")
    exit()

X = np.load('X_data.npy')
y = np.load('y_data.npy')

print(f"Features shape: {X.shape}") 
print(f"Labels shape: {y.shape}")

# One-hot encode labels (We have 10 sound classes)
y = to_categorical(y, num_classes=10)

# Split into Train (80%) and Test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 2. BUILD THE AUDIO CNN MODEL
# ==========================================
model = Sequential([
    # Block 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 174, 1)),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # Block 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # Block 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # Block 4 (Extra depth for complex audio patterns)
    Conv2D(256, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # Flatten and Dense
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax') # 10 Urban Sound Categories
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

model.summary()

# ==========================================
# 3. TRAIN
# ==========================================
print("\n--- Starting Training ---")
batch_size = 32
epochs = 40 

history = model.fit(X_train, y_train, 
                    validation_data=(X_test, y_test),
                    batch_size=batch_size, 
                    epochs=epochs)

# Save the model
model.save('audio_classifier.h5')
print("Model saved as audio_classifier.h5")

# ==========================================
# 4. EVALUATE & PLOT
# ==========================================

# A. Accuracy Plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_plot.png')
# plt.show() # Commented out so it saves automatically without pausing

# B. Confusion Matrix
class_names = ['AC', 'Horn', 'Kids', 'Dog', 'Drill', 
               'Engine', 'Gun', 'Hammer', 'Siren', 'Music']

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Sound')
plt.xlabel('Predicted Sound')
plt.savefig('confusion_matrix.png')
# plt.show() # Commented out so it saves automatically

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred_classes, target_names=class_names))