import os

#os.environ["KERAS_BACKEND"] = "jax"
import random
import string

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow
import tensorflow.data as tf_data
import tensorflow.strings as tf_strings
from keras import layers, ops
from keras.layers import TextVectorization


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation="relu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs):
        attention_output = self.att(inputs, inputs, use_causal_mask=True)
        attention_output = self.dropout1(attention_output)
        out1 = self.layernorm1(inputs + attention_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output)

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = ops.shape(x)[-1]
        positions = ops.arange(0, maxlen, 1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions


vocab_size = 20000  # Only consider the top 20k words
maxlen = 80  # Max sequence size
embed_dim = 256  # Embedding size for each token
num_heads = 4  # Number of attention heads
feed_forward_dim = 1024  # Hidden layer size in feed forward network inside transformer


def create_model():
    inputs = layers.Input(shape=(maxlen,), dtype="int32")
    embedding_layer = TokenAndPositionEmbedding(maxlen, vocab_size, embed_dim)
    x = embedding_layer(inputs)
    transformer_block = TransformerBlock(embed_dim, num_heads, feed_forward_dim)
    x = transformer_block(x)
    outputs = layers.Dense(vocab_size)(x)
    model = keras.Model(inputs=inputs, outputs=[outputs, x])
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(
        "adam",
        loss=[loss_fn, None],
    )  # No loss and optimization based on word embeddings from transformer block
    return model

# Prepare training dataset
print("Preparing training dataset...")

batch_size = 128

# The dataset contains each review in a separate text file.
training_filenames = []
training_directories = [
    "../datasets/aclImdb/train/pos",
    "../datasets/aclImdb/train/neg",
]
for dir in training_directories:
    for f in os.listdir(dir):
        training_filenames.append(os.path.join(dir, f))

# Split the original test files 80/10/10 and add 80% to training.
test_source_filenames = []
for directory in [
    "../datasets/aclImdb/test/pos",
    "../datasets/aclImdb/test/neg",
]:
    for filename in os.listdir(directory):
        test_source_filenames.append(os.path.join(directory, filename))

random.shuffle(test_source_filenames)
test_train_size = int(len(test_source_filenames) * 0.8)
validation_size = int(len(test_source_filenames) * 0.1)
training_filenames.extend(test_source_filenames[:test_train_size])
validation_filenames = test_source_filenames[
    test_train_size : test_train_size + validation_size
]
test_filenames = test_source_filenames[test_train_size + validation_size :]

print(
    f"{len(training_filenames)} training files, "
    f"{len(validation_filenames)} validation files, "
    f"{len(test_filenames)} test files"
)

train_text_ds = tf_data.TextLineDataset(training_filenames)
train_text_ds = train_text_ds.shuffle(buffer_size=256).batch(batch_size)
validation_text_ds = tf_data.TextLineDataset(validation_filenames)
validation_text_ds = validation_text_ds.batch(batch_size)
test_text_ds = tf_data.TextLineDataset(test_filenames)
test_text_ds = test_text_ds.batch(batch_size)


def custom_standardization(input_string):
    """Remove html line-break tags and handle punctuation"""
    lowercased = tf_strings.lower(input_string)
    stripped_html = tf_strings.regex_replace(lowercased, "<br />", " ")
    return tf_strings.regex_replace(stripped_html, f"([{string.punctuation}])", r" \1")


# Create a vectorization layer and adapt it to the text
print("Adapting vectorization layer...")
vectorize_layer = TextVectorization(
    standardize=custom_standardization,
    max_tokens=vocab_size - 1,
    output_mode="int",
    output_sequence_length=maxlen + 1,
)
vectorize_layer.adapt(train_text_ds)
vocab = vectorize_layer.get_vocabulary()  # To get words back from token indices


def prepare_lm_inputs_labels(text):
    """
    Shift word sequences by 1 position so that the target for position (i) is
    word at position (i+1). The model will use all words up till position (i)
    to predict the next word.
    """
    text = tensorflow.expand_dims(text, -1)
    tokenized_sentences = vectorize_layer(text)
    x = tokenized_sentences[:, :-1]
    y = tokenized_sentences[:, 1:]
    return x, y

print("Preparing language model inputs and labels...")
train_text_ds = train_text_ds.map(
    prepare_lm_inputs_labels, num_parallel_calls=tf_data.AUTOTUNE
).prefetch(tf_data.AUTOTUNE)
validation_text_ds = validation_text_ds.map(
    prepare_lm_inputs_labels, num_parallel_calls=tf_data.AUTOTUNE
).prefetch(tf_data.AUTOTUNE)
test_text_ds = test_text_ds.map(
    prepare_lm_inputs_labels, num_parallel_calls=tf_data.AUTOTUNE
).prefetch(tf_data.AUTOTUNE)


## callback

class TextGenerator(keras.callbacks.Callback):
    """A callback to generate text from a trained model.
    1. Feed some starting prompt to the model
    2. Predict probabilities for the next token
    3. Sample the next token and add it to the next input

    Arguments:
        max_tokens: Integer, the number of tokens to be generated after prompt.
        start_tokens: List of integers, the token indices for the starting prompt.
        index_to_word: List of strings, obtained from the TextVectorization layer.
        top_k: Integer, sample from the `top_k` token predictions.
        print_every: Integer, print after this many epochs.
    """

    def __init__(
        self, max_tokens, start_tokens, index_to_word, top_k=10, print_every=1
    ):
        self.max_tokens = max_tokens
        self.start_tokens = start_tokens
        self.index_to_word = index_to_word
        self.print_every = print_every
        self.k = top_k

    def sample_from(self, logits):
        logits, indices = ops.top_k(logits, k=self.k, sorted=True)
        indices = np.asarray(indices).astype("int32")
        preds = keras.activations.softmax(ops.expand_dims(logits, 0))[0]
        preds = np.asarray(preds).astype("float32")
        return np.random.choice(indices, p=preds)

    def detokenize(self, number):
        return self.index_to_word[number]

    def on_epoch_end(self, epoch, logs=None):
        start_tokens = [_ for _ in self.start_tokens]
        if (epoch + 1) % self.print_every != 0:
            return
        num_tokens_generated = 0
        tokens_generated = []
        while num_tokens_generated <= self.max_tokens:
            pad_len = maxlen - len(start_tokens)
            sample_index = len(start_tokens) - 1
            if pad_len < 0:
                x = start_tokens[-maxlen:]
                sample_index = maxlen - 1
            elif pad_len > 0:
                x = start_tokens + [0] * pad_len
            else:
                x = start_tokens
            x = np.array([x])
            y, _ = self.model.predict(x, verbose=0)
            sample_token = self.sample_from(y[0][sample_index])
            tokens_generated.append(sample_token)
            start_tokens.append(sample_token)
            num_tokens_generated = len(tokens_generated)
        txt = " ".join(
            [self.detokenize(_) for _ in self.start_tokens + tokens_generated]
        )
        print(f"generated text:\n{txt}\n")


early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    restore_best_weights=True,
    patience=2,
)

# Tokenize starting prompt
print("Creating input for the trained LLM and generating start tokens...")
word_to_index = {}
for index, word in enumerate(vocab):
    word_to_index[word] = index

start_prompt = "this movie is"
start_tokens = [word_to_index.get(_, 1) for _ in start_prompt.split()]
num_tokens_generated = 50
text_gen_callback = TextGenerator(num_tokens_generated, start_tokens, vocab)

print("Training the model...")
model=create_model()
model.summary()
history = model.fit(
    train_text_ds,
    validation_data=validation_text_ds,
    verbose=2,
    epochs=20,
    callbacks=[text_gen_callback, early_stopping],
)
test_loss = model.evaluate(test_text_ds, verbose=2)
print(f"Test loss: {test_loss:.4f}")


loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs = range(1, len(loss) + 1)

plt.plot(epochs, loss, "r--", label="Training loss")
plt.plot(epochs, val_loss, "b", label="Validation loss")
plt.axhline(test_loss, color="green", linestyle=":", label="Test loss")
plt.title("Training, validation, and test loss")
plt.legend()
plt.show()  
