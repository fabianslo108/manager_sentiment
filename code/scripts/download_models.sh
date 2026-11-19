#!/usr/bin/env bash
# Model weights are not stored in this repository.
# Download them yourself into ./models and point the extraction notebook at that
# directory (or pass the Hugging Face id and let transformers cache the files).
#
# Llama 3.1 8B is a gated model. Accept the license at
# https://huggingface.co/meta-llama/Meta-Llama-3.1-8B
# and log in before the download:
#
#   huggingface-cli login
#
# code/document processing/run_extraction.ipynb expects
# meta-llama/Meta-Llama-3.1-8B as a causal LM. The measures re-run from here
# are growth and financial risk (financial uncertainty); both use this model.
#
# From the repository root:
#
#   huggingface-cli download meta-llama/Meta-Llama-3.1-8B \
#       --local-dir models/Meta-Llama-3.1-8B
#
# Then set MODEL_ID in the notebook to that directory or to the Hugging Face id.
