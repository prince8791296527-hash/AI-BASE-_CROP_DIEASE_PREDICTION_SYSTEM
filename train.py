import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

# Dataset Path
dataset_path = "dataset/plantvillage dataset/color"

if not os.path.exists(dataset_path):
    print("Dataset path not found!")
    print("Current path:", os.getcwd())
    exit()

# Data Generator
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Training Data
train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=64,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

# Validation Data
val_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=64,
    class_mode="categorical",
    subset="validation",
    shuffle=True
)

print("Classes:", train_data.class_indices)

# Save class labels in the exact index order used by this trained model.
import json
class_names = [
    name for name, index in sorted(
        train_data.class_indices.items(), key=lambda item: item[1]
    )
]
os.makedirs("models", exist_ok=True)
with open("models/class_names.json", "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=2)


# Lightweight CNN Model
model = Sequential([
    Conv2D(16, (3,3), activation="relu", input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(32, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(64, activation="relu"),
    Dropout(0.3),

    Dense(train_data.num_classes, activation="softmax")
])


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# Stop early if no improvement
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=1,
    restore_best_weights=True
)


# Training
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=3,
    callbacks=[early_stop]
)


# Save Model
os.makedirs("models", exist_ok=True)

model.save("models/crop_disease_model.keras")

print("=================================")
print("Model Trained Successfully!")
print("Model Saved!")
print("=================================")

import matplotlib.pyplot as plt

# Accuracy Graph
plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Loss Graph
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()