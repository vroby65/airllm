# AirLLM Terminal

A local terminal chat and benchmark for Qwen2.5-7B-Instruct. Compare standard layer-streamed inference with an experimental **Loop Transformer** mode, using the same checkpoint for both. This project uses [AirLLM](https://github.com/lyogavin/airllm) as a dependency; it is not the upstream AirLLM package.

[Italian documentation](README.it.md) · [Bootable live edition](https://github.com/vroby65/airllm.asm)

## Install

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir Qwen2.5-7B-Instruct
```

This example installs CPU PyTorch. The scripts use CUDA automatically if available in the installed PyTorch build. Online access is needed for setup; chat and benchmark use the local checkpoint. Allow additional disk space for AirLLM's layer-split copy.

## Chat

```bash
./chat.sh           # standard mode
./chat.sh --loop    # experimental loop
./chat.sh --loop 'Spiegami cosa fa il loop.'
```

The prompt and replies default to Italian. Interactive chat retains history until Ctrl+D. With a positional question and non-interactive input, it prints a single reply.

The loop runs decoder layers at indices 11–16 three times, blends each pass into the running hidden state by one third, and preserves the KV cache from the first pass. The loop changes inference, not the weights. It takes extra compute; the project does not assume it improves answer quality.

## Benchmark

```bash
./bench.sh
./bench.sh --case percorso
```

The same Italian cases run in standard and loop mode with greedy decoding. Each run writes a Markdown report under `rapporti/` with response lengths, timing, generated tokens and factual checks. The checks are specific to these cases, not a general model-quality score.

```bash
.venv/bin/python -m unittest discover -v
```

This repository includes the scripts and tests, not the [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), generated reports or local Python environment.
