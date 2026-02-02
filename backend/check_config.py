import pickle

config_path = "seq2seq_config.pkl"

with open(config_path, "rb") as f:
    config = pickle.load(f)

print("Config type:", type(config))
print("Config contents:", config)
