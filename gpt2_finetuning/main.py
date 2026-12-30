import os
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"  # or "tensorflow" or "torch"

import time

import keras
import keras_hub
import tensorflow as tf
import tensorflow_datasets as tfds

keras.mixed_precision.set_global_policy("mixed_float16")

# To speed up training and generation, we use preprocessor of length 128
# instead of full length 1024.
def create_model():
    preprocessor = keras_hub.models.GPT2CausalLMPreprocessor.from_preset(
        "gpt2_base_en",
        sequence_length=128,
    )
    return keras_hub.models.GPT2CausalLM.from_preset(
        "gpt2_base_en", preprocessor=preprocessor
    )


gpt2_lm = create_model()

def generate_sample_text(model):
    start = time.time()

    output = model.generate("I like science fiction books, especially by Polish authors", max_length=200)
    print("\nGPT-2 output:")
    print(output)

    end = time.time()
    print(f"TOTAL TIME ELAPSED: {end - start:.2f}s")

# generate_sample_text()

# Load Reddit TIFU dataset for fine-tuning the GPT-2 model
reddit_ds = tfds.load("reddit_tifu", split="train", as_supervised=True)

for document, title in reddit_ds:
    print(document.numpy())
    print(title.numpy())
    break

train_ds = (
    reddit_ds.map(lambda document, _: document)
    .shuffle(1600, reshuffle_each_iteration=True)
    .take(25 * 32)
    .cache()
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)

# Training the GPT-2 model on Reddit TIFU dataset

num_epochs = 10

early_stopping = keras.callbacks.EarlyStopping(
    monitor="loss",
    restore_best_weights=True,
    patience=2,
)

# Linearly decaying learning rate.
learning_rate = keras.optimizers.schedules.PolynomialDecay(
    5e-5,
    decay_steps=train_ds.cardinality() * num_epochs,
    end_learning_rate=0.0,
)
loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
gpt2_lm.compile(
    optimizer=keras.optimizers.Adam(learning_rate),
    loss=loss,
    weighted_metrics=["accuracy"],
)

gpt2_lm.fit(train_ds, epochs=num_epochs, callbacks=[early_stopping])


def save_model(model, name):
    model_path = Path(__file__).resolve().parent / name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Keras 3.16 includes tracked optimizer variables in save_weights(); skip
    # the optimizer explicitly because this file is for inference only.
    keras.saving.save_weights(
        model,
        filepath=model_path,
        objects_to_skip=[model.optimizer],
    )


def load_model(name):
    model_path = Path(__file__).resolve().parent / name
    model = create_model()
    model.load_weights(model_path)
    return model

save_model(gpt2_lm, "fine_tuned_gpt2.weights.h5")
gpt2_lm_loaded = load_model("fine_tuned_gpt2.weights.h5")
generate_sample_text(gpt2_lm_loaded)

