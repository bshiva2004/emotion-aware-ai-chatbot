def apply_emotion_tone(reply, emotion):
    """
    Modifies chatbot reply based on detected emotion
    """
    if not reply or reply.strip() == "":
        reply = "i am not sure, but i am here with you."

    emotion = emotion.lower()

    if emotion == "sad":
        return "i am sorry you are feeling sad. " + reply

    if emotion == "angry":
        return "i understand this might be frustrating. let us take it calmly. " + reply

    if emotion == "fearful":
        return "it is okay to feel afraid sometimes. " + reply

    if emotion == "happy":
        return "that is great to hear! " + reply

    if emotion == "surprised":
        return "oh, that sounds unexpected! " + reply

    if emotion == "disgusted":
        return "that does not sound pleasant. " + reply

    # neutral or unknown
    return reply
