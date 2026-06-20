# Digital Marketing Practice Final Project

## Introduction

This repository contains the code for the final project of the **Digital Marketing Practice** course at **Renmin University of China**.

The project implements a small end-to-end language model training pipeline. It starts from GPT-style pretraining, then performs supervised fine-tuning, and finally applies a preference optimization stage similar to RLHF. The goal is to make the whole training process easier to understand and reproduce in a course project setting.

The repository includes three main stages:

1. **Pretraining**: trains a GPT-style causal language model on raw English text.
2. **SFT**: fine-tunes the pretrained model on instruction and reasoning data.
3. **RLHF / DPO**: further optimizes the SFT model with preference pairs.

The output model from each stage is used as the starting point for the next stage.

## Data

The pretraining dataset is not included in this repository because it is too large. Then you have to prepare a similar data.

By default, `pretrain.py` expects the pretraining data at:

```bash
raw_data/000_00000.parquet
```

The parquet file should contain a column named:

```text
text
```

Each row in this column should be one English text document or paragraph. Other metadata columns are allowed, but they are not required by the training code.

An example structure is:

| text | id | url | language | token_count |
|---|---|---|---|---|
| The Independent Jane ... | ... | ... | en | ... |

The SFT and RLHF datasets are downloaded automatically from Hugging Face:

- SFT uses `unsloth/OpenMathReasoning-mini` and `mlabonne/FineTome-100k`.
- RLHF uses `xinlai/Math-Step-DPO-10K`.

## Installation

Install the required packages first:

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Pretraining

Run:

```bash
python pretrain.py
```

This stage reads the parquet file, tokenizes the `text` column, caches token shards, and trains the base GPT model.

The main outputs are saved in:

```bash
runs/pretrain/
```

Important files include:

```text
runs/pretrain/raw_model.pt
runs/pretrain/model_final.pt
runs/pretrain/metrics.csv
```

### 2. Supervised Fine-Tuning

After pretraining finishes, run:

```bash
python sft.py
```

This stage loads:

```bash
runs/pretrain/model_final.pt
```

and fine-tunes it on the SFT datasets.

The main outputs are saved in:

```bash
runs/sft/
```

Important files include:

```text
runs/sft/model_final.pt
runs/sft/metrics.csv
```

### 3. RLHF / DPO

After SFT finishes, run:

```bash
python rlhf.py
```

This stage loads:

```bash
runs/sft/model_final.pt
```

and trains it with preference pairs from the DPO dataset.

The main outputs are saved in:

```bash
runs/rlhf/
```

Important files include:

```text
runs/rlhf/model_final.pt
runs/rlhf/metrics.csv
```

## Testing the Models

After training, run:

```bash
python test_model.py
```

This script tests the following checkpoints:

```text
runs/pretrain/raw_model.pt
runs/pretrain/model_final.pt
runs/sft/model_final.pt
runs/rlhf/model_final.pt
```

The generated outputs are saved in:

```bash
test_results/
```

To change the test prompt, edit the `prompt` string inside the `test_model` function in:

```bash
test_model.py
```

By default, the prompt is:

```text
Solve the equation (x + 2)^2 = 0. Give me the answer.
```

## Device Note

The training and testing scripts print the device being used, for example:

```text
using device: cuda
```

or:

```text
Using device: cuda
```

CUDA is recommended for this project. The code can fall back to MPS or CPU in some cases, but training will be much slower without CUDA.

