"""Fine-tuning vs RAG vs prompting: a controlled study."""

import os

# transformers 5 swaps some layers for kernels it downloads from the Hugging Face Hub when a model loads, by default.
# The study keeps the plain PyTorch layers on every machine instead: the same code on the laptop, HPC and Nautilus,
# no code fetched and run at run time, and no C compiler needed for Triton (the first Nautilus run, 2026-12-22, died
# on that: python:3.12-slim has none). USE_HUB_KERNELS=1 turns them back on.
os.environ.setdefault("USE_HUB_KERNELS", "0")

__version__ = "0.1.0"
