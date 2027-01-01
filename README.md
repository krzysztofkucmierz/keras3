# Keras 3 training workspace

This project lives in the Ubuntu WSL2 filesystem at ~/projects/keras3. Open it from Ubuntu with: cd ~/projects/keras3 && code . (requires the VS Code WSL extension).

Python is pinned with uv to 3.12. Dependencies are declared in pyproject.toml and locked in uv.lock. Run uv sync to restore them.

Projects in this repository:

- gpt2_finetuning - full fine tuning of the GPT-2 casual LM with Reddit dataset
- miniatureGPT - training a very small transformer model (11 mln parameters) using IMDB review dataset
- transformer - building and training a simple transformer based on [the code examples from `Deep Learning with Python`](https://deeplearningwithpython.io/chapters/chapter15_language-models-and-the-transformer/)