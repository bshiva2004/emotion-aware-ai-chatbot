import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# SETTINGS (Laptop Safe)
# -----------------------------
MAX_QA_PAIRS = 25000
LATENT_DIM = 128
EMB_DIM = 100
BATCH_SIZE = 64
EPOCHS = 30

START = "startseq"
END = "endseq"

# -----------------------------
# 1. LOAD Q→A SEED DATA
# -----------------------------
questions = []
answers = []

with open("data/qa_seed.txt", "r", encoding="utf-8") as f:
    for line in f:
        if "|" in line:
            q, a = line.lower().split("|")
            questions.append(q.strip())
            answers.append(f"{START} {a.strip()} {END}")

# -----------------------------
# 2. EXTRACT Q→A FROM DAILYDIALOG
# -----------------------------
with open("data/chat.txt", "r", encoding="utf-8") as f:
    raw = f.read().lower()

dialogs = raw.split("__eou__")

for i in range(len(dialogs) - 1):
    q = dialogs[i].strip()
    a = dialogs[i + 1].strip()

    if 3 < len(q) < 150 and 3 < len(a) < 150:
        questions.append(q)
        answers.append(f"{START} {a} {END}")

# LIMIT SIZE
questions = questions[:MAX_QA_PAIRS]
answers = answers[:MAX_QA_PAIRS]

print("Total Q→A pairs:", len(questions))

# -----------------------------
# 3. TOKENIZER
# -----------------------------
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(questions + answers)

q_seq = tokenizer.texts_to_sequences(questions)
a_seq = tokenizer.texts_to_sequences(answers)

max_q_len = max(len(x) for x in q_seq)
max_a_len = max(len(x) for x in a_seq)

q_pad = pad_sequences(q_seq, maxlen=max_q_len, padding="post")
a_pad = pad_sequences(a_seq, maxlen=max_a_len, padding="post")

vocab_size = len(tokenizer.word_index) + 1

# -----------------------------
# 4. BUILD SEQ2SEQ MODEL
# -----------------------------
# Encoder
enc_inputs = Input(shape=(max_q_len,))
enc_emb = Embedding(vocab_size, EMB_DIM, mask_zero=True)(enc_inputs)
enc_lstm = LSTM(LATENT_DIM, return_state=True)
_, state_h, state_c = enc_lstm(enc_emb)
enc_states = [state_h, state_c]

# Decoder
dec_inputs = Input(shape=(max_a_len - 1,))
dec_emb = Embedding(vocab_size, EMB_DIM, mask_zero=True)(dec_inputs)
dec_lstm = LSTM(LATENT_DIM, return_sequences=True, return_state=True)
dec_outputs, _, _ = dec_lstm(dec_emb, initial_state=enc_states)
dec_dense = Dense(vocab_size, activation="softmax")
dec_outputs = dec_dense(dec_outputs)

model = Model([enc_inputs, dec_inputs], dec_outputs)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy"
)

# -----------------------------
# 5. TRAIN
# -----------------------------
decoder_input = a_pad[:, :-1]
decoder_target = np.expand_dims(a_pad[:, 1:], -1)

model.fit(
    [q_pad, decoder_input],
    decoder_target,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS
)

# -----------------------------
# 6. SAVE MODELS
# -----------------------------
# Encoder model
encoder_model = Model(enc_inputs, enc_states)

# Decoder inference model
dec_state_h = Input(shape=(LATENT_DIM,))
dec_state_c = Input(shape=(LATENT_DIM,))
dec_states_inputs = [dec_state_h, dec_state_c]

dec_emb2 = model.layers[3](dec_inputs)
dec_outputs2, h2, c2 = dec_lstm(
    dec_emb2, initial_state=dec_states_inputs
)
dec_outputs2 = dec_dense(dec_outputs2)

decoder_model = Model(
    [dec_inputs] + dec_states_inputs,
    [dec_outputs2, h2, c2]
)

encoder_model.save("seq2seq_encoder.keras")
decoder_model.save("seq2seq_decoder.keras")
model.save("seq2seq_training.keras")

with open("seq2seq_tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

with open("seq2seq_config.pkl", "wb") as f:
    pickle.dump((max_q_len, max_a_len), f)

print("✅ Training complete")
