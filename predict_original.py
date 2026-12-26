import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

# Load model
model = tf.keras.models.load_model("models/crop_disease_model.keras")

# Dataset path
dataset_path = "dataset/plantvillage dataset/color"

# Load class names
datagen = ImageDataGenerator(rescale=1./255)
data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=1,
    class_mode="categorical",
    shuffle=False
)

class_names = list(data.class_indices.keys())

# Load image
img = image.load_img("test_image/leaf.jpg", target_size=(128,128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)

print("Predicted Disease:", class_names[predicted_class])
print("Confidence:", np.max(prediction) * 100, "%")