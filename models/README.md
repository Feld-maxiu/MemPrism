# Models

This directory contains helpers for choosing and downloading model weights.

## Default Model

The default model name is:

```bash
Qwen2.5-VL-3B-Instruct
```

Training and evaluation scripts resolve model paths in this order:

1. Use `MODEL_PATH` directly if it is set.
2. Look for `${MODEL_ROOT}/${MODEL_NAME}`. `MODEL_ROOT` defaults to
   `MEMPRISM_MODEL_CACHE`, then `HF_HOME`, then `~/.cache/memprism/models`.
3. Fall back to the Hugging Face id `Qwen/${MODEL_NAME}`.

For example, with no cache environment variables the scripts first try:

```bash
~/.cache/memprism/models/Qwen2.5-VL-3B-Instruct
```

If that directory does not contain `config.json`, they use:

```bash
Qwen/Qwen2.5-VL-3B-Instruct
```

## Training Examples

Use the default 3B VLM:

```bash
bash train_alfworld.sh
```

Choose another model by short name:

```bash
MODEL_NAME=Qwen2.5-VL-7B-Instruct bash train_alfworld.sh
MODEL_NAME=Qwen2.5-3B-Instruct bash train_alfworld.sh
```

Use an exact local path:

```bash
MODEL_PATH=/data/models/my-qwen bash train_alfworld.sh
```

Change the local model root:

```bash
MODEL_ROOT=/mnt/models MODEL_NAME=Qwen2.5-VL-3B-Instruct bash train_alfworld.sh
```

## Download

Download the default model to `${MODEL_ROOT:-~/.cache/memprism/models}/Qwen2.5-VL-3B-Instruct`:

```bash
pip install huggingface_hub
python models/download_qwen.py
```

Download another model:

```bash
python models/download_qwen.py --model-name Qwen2.5-VL-7B-Instruct
python models/download_qwen.py --model-name Qwen2.5-3B-Instruct
```

Use ModelScope instead:

```bash
pip install modelscope
python models/download_qwen.py --source modelscope --model-name Qwen2.5-VL-3B-Instruct
```
