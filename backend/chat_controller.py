from seq2seq_chat import decode_sequence, get_seed_answer
from emotion_router import apply_emotion_tone
from cnn_emotion.cnn_predict import predict_emotion

print("✅ cnn_predict imported successfully")

# ==================================
# Emotion-based replies (BASE)
# ==================================
EMOTION_REPLIES = {
    "sad": "I’m sorry you’re feeling sad. Want to talk about it?",
    "angry": "That sounds frustrating. I’m here to listen.",
    "happy": "That’s great to hear! 😊 What made you happy?",
    "fearful": "It’s okay to feel afraid sometimes. Want to talk?",
    "surprised": "Oh! That sounds unexpected. What happened?",
    "disgusted": "That doesn’t sound pleasant. I’m listening.",
}

# ==================================
# Helpers
# ==================================
def detect_text_emotion(text):
    keywords = {
        "happy": ["happy", "excited", "glad", "great", "good"],
        "sad": ["sad", "down", "unhappy", "tired", "depressed", "cry"],
        "angry": ["angry", "mad", "furious", "annoyed"],
        "fearful": ["afraid", "scared", "worried", "nervous"],
        "surprised": ["surprised", "shocked", "amazed"],
        "disgusted": ["disgusted", "gross", "hate"]
    }

    for emotion, words in keywords.items():
        if any(w in text for w in words):
            return emotion
    return None


def is_question(text):
    question_words = [
        "what", "why", "how", "who", "when", "where",
        "define", "explain", "tell"
    ]
    return any(q in text.split() for q in question_words)


# ==================================
# MAIN CONTROLLER
# ==================================
def chat_reply(text=None, image_path=None):
    user_input = (text or "").strip().lower()
    reply = None
    emotion = None
    used_emotion_reply = False  # 🔑 prevents duplication

    # 1️⃣ Emotion from image
    if image_path:
        try:
            emotion = predict_emotion(image_path)
        except Exception as e:
            print("❌ Emotion prediction failed:", e)

    # 2️⃣ Emotion from text
    if not emotion and user_input:
        emotion = detect_text_emotion(user_input)

    # 3️⃣ Image-only or weak-text image mode
    if image_path and len(user_input.split()) <= 2:
        reply = EMOTION_REPLIES.get(emotion, "I’m here. How can I help you?")
        used_emotion_reply = True

    # 4️⃣ Text handling
    if not reply and user_input:

        # Greetings only
        if user_input in ["hi", "hello", "hey"]:
            reply = "Hello! How can I help you?"

        # Emotion statements
        elif emotion and len(user_input.split()) <= 4:
            reply = EMOTION_REPLIES.get(emotion, "I’m here with you.")
            used_emotion_reply = True

        # Questions OR meaningful text → MODEL
        elif is_question(user_input) or len(user_input.split()) > 3:

    # 🔹 FIRST check QA seed dataset
            seed_reply = get_seed_answer(user_input)

            if seed_reply:
                reply = seed_reply

            else:
        # 🔹 fallback to seq2seq model
                model_reply = decode_sequence(user_input)

                if model_reply and model_reply.strip():
                    reply = model_reply

        else:
            reply = "Hello! How can I help you?"

    # 5️⃣ Final fallback
    if not reply:
        reply = "I’m here with you."

    # 6️⃣ Apply emotion tone ONLY if needed
    if emotion and not used_emotion_reply:
        reply = apply_emotion_tone(reply, emotion)

    return {
        "reply": reply,
        "emotion": emotion or "neutral"
    }
