import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ======================================================
# PATHS
# ======================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "archive")
MODEL_PATH = os.path.join(BASE_DIR, "emotion_model.h5")
LABEL_PATH = os.path.join(BASE_DIR, "emotion_labels.txt")

# ======================================================
# IMAGE SETTINGS
# ======================================================
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 25

# ======================================================
# DATA GENERATORS
# ======================================================
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.1
)

train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

NUM_CLASSES = train_gen.num_classes
print("Detected classes:", train_gen.class_indices)

# ======================================================
# CNN MODEL
# ======================================================
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.4),

    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================================
# TRAIN
# ======================================================
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ======================================================
# SAVE LABELS (CRITICAL)
# ======================================================
with open(LABEL_PATH, "w") as f:
    for label, index in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
        f.write(label + "\n")

print("✅ Emotion labels saved at:", LABEL_PATH)

# ======================================================
# SAVE MODEL
# ======================================================
model.save(MODEL_PATH)
print("✅ Emotion CNN trained and saved at:", MODEL_PATH)
