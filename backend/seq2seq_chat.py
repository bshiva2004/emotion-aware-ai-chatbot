import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ======================================================
# 1. LOAD ENCODER / DECODER MODELS
# ======================================================
print("Loading models...")

encoder_model = load_model("seq2seq_encoder.keras", compile=False)
decoder_model = load_model("seq2seq_decoder.keras", compile=False)

with open("seq2seq_tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("seq2seq_config.pkl", "rb") as f:
    max_q_len, max_a_len = pickle.load(f)

index_word = {v: k for k, v in tokenizer.word_index.items()}
word_index = tokenizer.word_index

start_token_id = word_index["startseq"]
end_token_id = word_index["endseq"]

# ======================================================
# 2. LOAD HIGH-PRIORITY QA SEED DATA
# ======================================================
qa_dict = {}

with open("data/qa_seed.txt", "r", encoding="utf-8") as f:
    for line in f:
        if "|" in line:
            q, a = line.lower().split("|", 1)
            qa_dict[q.strip()] = a.strip()

def get_seed_answer(user_input):
    """
    Priority matcher:
    1. Exact match
    2. Soft substring match
    """
    user_input = user_input.lower().strip()

    # Exact match
    if user_input in qa_dict:
        return qa_dict[user_input]

    # Soft match
    for q in qa_dict:
        if q in user_input or user_input in q:
            return qa_dict[q]

    return None

# ======================================================
# 3. SEQ2SEQ DECODE FUNCTION
# ======================================================
def decode_sequence(input_text):
    seq = tokenizer.texts_to_sequences([input_text.lower()])
    seq = pad_sequences(seq, maxlen=max_q_len, padding="post")

    # Encode
    states = encoder_model.predict(seq, verbose=0)

    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = start_token_id

    decoded_words = []

    for _ in range(max_a_len):
        output_tokens, h, c = decoder_model.predict(
            [target_seq] + states, verbose=0
        )

        sampled_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = index_word.get(sampled_index, "")

        if sampled_word == "endseq" or sampled_word == "":
            break

        decoded_words.append(sampled_word)

        target_seq[0, 0] = sampled_index
        states = [h, c]

    return " ".join(decoded_words)

# ======================================================
# 4. CHAT LOOP (PRIORITY → MODEL)
# ======================================================
# print("🤖 Chatbot ready (type 'exit' to quit)")

# while True:
#     user_input = input("You: ").strip().lower()

#     if user_input == "exit":
#         print("Bot: goodbye 👋")
#         break

#     # 1️⃣ Priority QA seed
#     seed_reply = get_seed_answer(user_input)

#     if seed_reply:
#         reply = seed_reply
#     else:
#         # 2️⃣ Seq2Seq model fallback
#         reply = decode_sequence(user_input)

#     # 3️⃣ Final safety fallback
#     if reply.strip() == "":
#         reply = "i am not sure, but i am listening."

#     print("Bot:", reply)
# ======================================================
# 4. CHAT LOOP (PRIORITY → MODEL)
# ======================================================
if __name__ == "__main__":

    print("🤖 Chatbot ready (type 'exit' to quit)")

    while True:
        user_input = input("You: ").strip().lower()

        if user_input == "exit":
            print("Bot: goodbye 👋")
            break

        # 1️⃣ Priority QA seed
        seed_reply = get_seed_answer(user_input)

        if seed_reply:
            reply = seed_reply
        else:
            # 2️⃣ Seq2Seq model fallback
            reply = decode_sequence(user_input)

        # 3️⃣ Final safety fallback
        if reply.strip() == "":
            reply = "i am not sure, but i am listening."

        print("Bot:", reply)
