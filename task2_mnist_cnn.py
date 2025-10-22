# task2_mnist_cnn.py
# Deep Learning with TensorFlow: CNN on MNIST handwritten digits.

"""
This script:
- Loads the MNIST dataset (0–9 handwritten digits)
- Preprocesses images (normalize & reshape)
- Builds a CNN model using TensorFlow/Keras
- Trains and evaluates the model
- Visualizes a few sample predictions
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1. Load MNIST dataset
# ---------------------------
# TensorFlow provides MNIST directly via keras.datasets
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Data loaded successfully!")
print(f"Training samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}\n")

# ---------------------------
# 2. Preprocess data
# ---------------------------
# Normalize pixel values (0–255 → 0–1)
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape to (samples, height, width, channels)
# CNN expects 4D input: (batch_size, 28, 28, 1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

print(f"Training data shape: {x_train.shape}")
print(f"Testing data shape: {x_test.shape}\n")

# ---------------------------
# 3. Build CNN model
# ---------------------------
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")  # 10 classes (digits 0–9)
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------------------
# 4. Train model
# ---------------------------
print("\nTraining model...\n")
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=2
)

# ---------------------------
# 5. Evaluate model
# ---------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# ---------------------------
# 6. Visualize sample predictions
# ---------------------------
predictions = model.predict(x_test[:5])

plt.figure(figsize=(10, 5))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Pred: {np.argmax(predictions[i])}\nTrue: {y_test[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
