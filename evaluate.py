import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load Model
model = tf.keras.models.load_model("models/crop_disease_model.keras")

# Dataset Path
dataset_path = "dataset/plantvillage dataset/color"

# Validation Data
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate Model
loss, accuracy = model.evaluate(val_data)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy)