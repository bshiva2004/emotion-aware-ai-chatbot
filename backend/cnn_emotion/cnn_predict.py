import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_model.h5")
LABEL_PATH = os.path.join(BASE_DIR, "emotion_labels.txt")

# Load model
model = load_model(MODEL_PATH)

# Load labels in correct order
with open(LABEL_PATH, "r") as f:
    EMOTIONS = [line.strip() for line in f.readlines()]

print("Loaded emotion labels:", EMOTIONS)

def predict_emotion(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return "neutral"

    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize
    gray = cv2.resize(gray, (48, 48))

    # Normalize
    gray = gray / 255.0

    # Reshape: (1, 48, 48, 1)
    gray = gray.reshape(1, 48, 48, 1)

    preds = model.predict(gray, verbose=0)[0]
    emotion_index = int(np.argmax(preds))
    emotion = EMOTIONS[emotion_index]

    # Debug logs (KEEP for now)
    print("CNN probs:", preds)
    print("Predicted emotion:", emotion)

    return emotion
