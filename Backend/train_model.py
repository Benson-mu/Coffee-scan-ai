import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import numpy as np

# Define dataset paths
# Assuming your data is structured like:
# /dataset/
#   /Coffee_Rust/
#     image1.jpg
#     image2.jpg
#   /Red_Spider_Mite/
#     image3.jpg
#     image4.jpg
#   /Healthy/
#     ...
DATA_DIR = 'coffee disease dataset'
MODEL_SAVE_FILENAME = 'best_coffee_dataset.h5'

# Model parameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20  # You can adjust this number
NUM_CLASSES = 3  # Adjust based on your dataset (e.g., 3 if you have 3 classes)

# Set up data augmentation and generators
# This helps in increasing the diversity of your training data
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # Use 20% of data for validation
)

# Create training and validation generators
train_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Check the class labels
print("Class labels:", train_generator.class_indices)

# Build the CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5), # Add dropout for regularization
    Dense(NUM_CLASSES, activation='softmax')
])

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE
)

# Save the trained model
model_name = 'coffee_disease_model.h5'
model.save(model_name)
print(f"Model saved as {model_name}")

# Optional: You can also save the class names to a file
# This is a good practice for when you need to use the model later
class_names = train_generator.class_indices
with open('class_names.txt', 'w') as f:
    f.write(str(class_names))

print("Training complete. The model is ready to be used in the API.")