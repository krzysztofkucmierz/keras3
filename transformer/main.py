import argparse
import pathlib
import random
import re
import string
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers, ops

# Transformer model hyperparameters
hidden_dim = 256
intermediate_dim = 2048
num_heads = 8
epochs = 10

def get_samples():
    # getting the dataset zip file and extracting it
    zip_path = keras.utils.get_file(
        origin=(
            "http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip"
        ),
        fname="spa-eng",
        extract=True,
    )
    text_path = pathlib.Path(zip_path) / "spa-eng" / "spa.txt"

    with open(text_path) as f:
        lines = f.read().split("\n")[:-1]
    text_pairs = []
    for line in lines:
        english, spanish = line.split("\t")
        spanish = "[start] " + spanish + " [end]"
        text_pairs.append((english, spanish))
    return text_pairs

def custom_standardization(input_string):
    strip_chars = string.punctuation + "¿"
    strip_chars = strip_chars.replace("[", "")
    strip_chars = strip_chars.replace("]", "")    
    lowercase = tf.strings.lower(input_string)
    return tf.strings.regex_replace(
        lowercase, f"[{re.escape(strip_chars)}]", ""
    )

# Tokenizer and dataset hyperparameters
vocab_size = 15000
sequence_length = 20
batch_size = 64

english_tokenizer = layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length,
)
spanish_tokenizer = layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length + 1,
    standardize=custom_standardization,
)

def format_dataset(eng, spa):
    eng = english_tokenizer(eng)
    spa = spanish_tokenizer(spa)
    features = {"english": eng, "spanish": spa[:, :-1]}
    labels = spa[:, 1:]
    sample_weights = labels != 0
    return features, labels, sample_weights

def make_dataset(pairs):
    eng_texts, spa_texts = zip(*pairs)
    eng_texts = list(eng_texts)
    spa_texts = list(spa_texts)
    dataset = tf.data.Dataset.from_tensor_slices((eng_texts, spa_texts))
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(format_dataset, num_parallel_calls=4)
    return dataset.shuffle(2048).cache()


class TransformerEncoder(keras.Layer):
    def __init__(self, hidden_dim, intermediate_dim, num_heads):
        super().__init__()
        key_dim = hidden_dim // num_heads
        # Self-attention layers
        self.self_attention = layers.MultiHeadAttention(num_heads, key_dim)
        self.self_attention_layernorm = layers.LayerNormalization()
        # Feedforward layers
        self.feed_forward_1 = layers.Dense(intermediate_dim, activation="relu")
        self.feed_forward_2 = layers.Dense(hidden_dim)
        self.feed_forward_layernorm = layers.LayerNormalization()

    def call(self, source, source_mask):
        # Self-attention computation
        residual = x = source
        mask = source_mask[:, None, :]
        x = self.self_attention(query=x, key=x, value=x, attention_mask=mask)
        x = x + residual
        x = self.self_attention_layernorm(x)
        # Feedforward computation
        residual = x
        x = self.feed_forward_1(x)
        x = self.feed_forward_2(x)
        x = x + residual
        x = self.feed_forward_layernorm(x)
        return x
    
class TransformerDecoder(keras.Layer):
    def __init__(self, hidden_dim, intermediate_dim, num_heads):
        super().__init__()
        key_dim = hidden_dim // num_heads
        # Self-attention layers
        self.self_attention = layers.MultiHeadAttention(num_heads, key_dim)
        self.self_attention_layernorm = layers.LayerNormalization()
        # Cross-attention layers
        self.cross_attention = layers.MultiHeadAttention(num_heads, key_dim)
        self.cross_attention_layernorm = layers.LayerNormalization()
        # Feedforward layers
        self.feed_forward_1 = layers.Dense(intermediate_dim, activation="relu")
        self.feed_forward_2 = layers.Dense(hidden_dim)
        self.feed_forward_layernorm = layers.LayerNormalization()

    def call(self, target, source, source_mask):
        # Self-attention computation
        residual = x = target
        x = self.self_attention(query=x, key=x, value=x, use_causal_mask=True)
        x = x + residual
        x = self.self_attention_layernorm(x)
        # Cross-attention computation
        residual = x
        mask = source_mask[:, None, :]
        x = self.cross_attention(
            query=x, key=source, value=source, attention_mask=mask
        )
        x = x + residual
        x = self.cross_attention_layernorm(x)
        # Feedforward computation
        residual = x
        x = self.feed_forward_1(x)
        x = self.feed_forward_2(x)
        x = x + residual
        x = self.feed_forward_layernorm(x)
        return x

class PositionalEmbedding(keras.Layer):
    def __init__(self, sequence_length, input_dim, output_dim):
        super().__init__()
        self.token_embeddings = layers.Embedding(input_dim, output_dim)
        self.position_embeddings = layers.Embedding(sequence_length, output_dim)

    def call(self, inputs):
        # Computes incrementing positions [0, 1, 2...] for each
        # sequence in the batch
        positions = ops.cumsum(ops.ones_like(inputs), axis=-1) - 1
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions


def create_transformer(sequence_length, vocab_size, hidden_dim, intermediate_dim, num_heads):

    source = keras.Input(shape=(None,), dtype="int32", name="english")
    x = PositionalEmbedding(sequence_length, vocab_size, hidden_dim)(source)
    encoder_output = TransformerEncoder(hidden_dim, intermediate_dim, num_heads)(
        source=x,
        source_mask=source != 0,
    )

    target = keras.Input(shape=(None,), dtype="int32", name="spanish")
    x = PositionalEmbedding(sequence_length, vocab_size, hidden_dim)(target)
    x = TransformerDecoder(hidden_dim, intermediate_dim, num_heads)(
        target=x,
        source=encoder_output,
        source_mask=source != 0,
    )
    x = layers.Dropout(0.5)(x)
    target_predictions = layers.Dense(vocab_size, activation="softmax")(x)
    transformer = keras.Model([source, target], target_predictions)

    transformer.summary()
    return transformer

def save_model(model, name):
    model_path = Path(__file__).resolve().parent / name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    keras.saving.save_weights(
        model,
        filepath=model_path,
        objects_to_skip=[model.optimizer],
    )

def load_model(model, name):
    model_path = Path(__file__).resolve().parent / name
    model.load_weights(model_path)
    return model

def generate_translation(input_sentence, spa_index_lookup, transformer, english_tokenizer, spanish_tokenizer, sequence_length):
    tokenized_input_sentence = english_tokenizer([input_sentence])
    decoded_sentence = "[start]"
    for i in range(sequence_length):
        tokenized_target_sentence = spanish_tokenizer([decoded_sentence])
        tokenized_target_sentence = tokenized_target_sentence[:, :-1]
        inputs = [tokenized_input_sentence, tokenized_target_sentence]
        next_token_predictions = transformer.predict(inputs, verbose=0)
        sampled_token_index = np.argmax(next_token_predictions[0, i, :])
        sampled_token = spa_index_lookup[sampled_token_index]
        decoded_sentence += " " + sampled_token
        if sampled_token == "[end]":
            break
    return decoded_sentence

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="inference")

    args = parser.parse_args()
    if args.mode == "train":

        text_pairs = get_samples()
        random.shuffle(text_pairs)
        val_samples = int(0.15 * len(text_pairs))
        train_samples = len(text_pairs) - 2 * val_samples
        train_pairs = text_pairs[:train_samples]
        val_pairs = text_pairs[train_samples : train_samples + val_samples]
        test_pairs = text_pairs[train_samples + val_samples :]

        train_english_texts = [pair[0] for pair in train_pairs]
        train_spanish_texts = [pair[1] for pair in train_pairs]
        english_tokenizer.adapt(train_english_texts)
        spanish_tokenizer.adapt(train_spanish_texts)        
        train_ds = make_dataset(train_pairs)
        val_ds = make_dataset(val_pairs)

        transformer = create_transformer(sequence_length=sequence_length, vocab_size=vocab_size, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads)

        transformer.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            weighted_metrics=["accuracy"],
        )
        history = transformer.fit(train_ds, epochs=epochs, validation_data=val_ds)

        save_model(transformer, "transformer.weights.h5")

        loss = history.history["loss"]
        val_loss = history.history["val_loss"]
        epochs_range = range(1, len(loss) + 1)

        plt.plot(epochs_range, loss, "r--", label="Training loss")
        plt.plot(epochs_range, val_loss, "b", label="Validation loss")
        plt.title("Training, validation, and test loss")
        plt.legend()
        plt.show()  
    
    elif args.mode == "inference":
        transformer = create_transformer(sequence_length=sequence_length, vocab_size=vocab_size, hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, num_heads=num_heads)
        transformer = load_model(transformer, "transformer.weights.h5")

        text_pairs = get_samples()
        random.shuffle(text_pairs)
        val_samples = int(0.15 * len(text_pairs))
        train_samples = len(text_pairs) - 2 * val_samples
        train_pairs = text_pairs[:train_samples]
        test_pairs = text_pairs[train_samples + val_samples :]   
        train_spanish_texts = [pair[1] for pair in train_pairs]
        train_english_texts = [pair[0] for pair in train_pairs]
        spanish_tokenizer.adapt(train_spanish_texts)
        english_tokenizer.adapt(train_english_texts)                  
        spa_vocab = spanish_tokenizer.get_vocabulary()
        spa_index_lookup = dict(zip(range(len(spa_vocab)), spa_vocab))
        

        test_eng_texts = [pair[0] for pair in test_pairs]
        if not test_eng_texts:
            print("No test samples available.")
        for _ in range(5):
            input_sentence = random.choice(test_eng_texts)
            print("-")
            print(input_sentence)
            print(generate_translation(input_sentence, spa_index_lookup, transformer, english_tokenizer, spanish_tokenizer, sequence_length))   