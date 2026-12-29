# GPT-2 from Scratch

**English** · [简体中文](README.zh-CN.md)

I built GPT-2 in PyTorch to learn how a language model works, from byte-pair encoding to multi-GPU training. I first checked the implementation against OpenAI's released weights, then trained a **124M-parameter model from scratch on 9.85 billion FineWeb-Edu tokens**.

**[Read the 124M training report (PDF)](reports/stage6-baseline/report.pdf)** · [45M data-order reanalysis](reports/data-order/README.md) · [Quick start](#quick-start) · [Learning path](#learning-path)

## Training and evaluation

The run took **about 84 minutes on 8 H100s**, including validation and checkpointing. Each of the [18,794 updates](reports/stage6-baseline/data/run_summary.json) used 524,288 tokens across all eight GPUs.

| Model | FineWeb-Edu loss ↓ | ARC-Easy ↑ | PIQA ↑ |
| --- | ---: | ---: | ---: |
| OpenAI GPT-2 124M | 3.2999 | 43.81% | 62.89% |
| From scratch, step 17,000 | 3.0747 | 52.53% | 61.59% |
| From scratch, final step 18,794 | 3.1000 | 54.29% | 61.37% |

[Evaluation data](reports/stage6-baseline/data/evaluation.json) · Loss is next-token cross-entropy in nats on this run's validation split. ARC-Easy and PIQA report zero-shot accuracy without length normalization.

**The best checkpoint depends on the task.** From step 17,000 to the end, validation loss rose while ARC-Easy accuracy improved by 1.8 percentage points. The final model scored 10.5 points above OpenAI's GPT-2 on ARC-Easy and 1.5 points below it on PIQA. The PIQA gap is small relative to the measurement uncertainty.

![Training and validation loss over the full run and its final third. Validation loss reaches 3.0741 at step 17,500 and ends at 3.1000.](notes/qa/figures/06-loss.png)

**Why did validation loss rise?** Validation loss reached **3.0741 at step 17,500** and then climbed to 3.1000. The [pretokenized export](https://huggingface.co/datasets/minhnguyent546/fineweb-edu-10BT-for-modern-gpt/tree/7d0b4f4b204a22cb132c3d3f8cf7d088b0d0c895) sorted documents by increasing educational score. Near the end, the model improved on unseen text similar to the highest-scoring documents while losing ground on the mixed validation set. [See how the benchmark scores changed during training.](notes/qa/figures/06-trajectory.png)

**Limits.** This was one run with one seed. The FineWeb-Edu validation split favors this model because it comes from the same source as the training data. Checks for duplicates across the two splits are incomplete. I excluded Karpathy's validation split from the table because an estimated 99% of its documents appeared in this training stream.

### Training speed

In a separate [single-A100 benchmark](notes/qa/figures/06-speedup.png), throughput rose from **15,323 to 135,671 tokens/s (8.85×)** over the FP32 baseline. TF32 and `torch.compile` contributed the largest gains. The benchmark also included BF16, PyTorch's scaled dot-product attention (SDPA), vocabulary padding and fused AdamW. The H100 run used standard AdamW.

## Model architecture

[`GPT2`](gpt2/model.py) maps token IDs `(B, T)` to next-token logits `(B, T, V)` for each position. The model adds learned token and position embeddings, passes them through 12 pre-LayerNorm Transformer blocks, then applies a final LayerNorm and an output projection that shares the token embedding weights.

| Context | Hidden width | Heads per block | MLP width | Vocabulary |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 tokens | 768 | 12 | 3,072 | 50,257 tokens |

The 124M training run padded the shared embedding table to 50,304 rows for speed. Evaluation used the original vocabulary.

<details>
<summary>Forward pass and residual connections (diagrams labeled in Chinese)</summary>

| Full model | One Transformer block |
| :---: | :---: |
| ![Token and position embeddings feed 12 blocks and a tied output projection](notes/qa/figures/gpt2-forward.svg) | ![Causal self-attention and the MLP each have a pre-LayerNorm and a residual connection](notes/qa/figures/gpt2-transformer-block.svg) |

</details>

**Correctness check.** With OpenAI's 124M weights, the largest absolute logit difference from Hugging Face Transformers was `3.43e-5` across five CPU FP32 test cases. Both implementations picked the same top token at all 92 positions. [Comparison procedure and results (Chinese)](notes/qa/03-weights.md#阶段-3-验收报告)

## Quick start

Run commands from the repository root with Python 3.13. The [pinned dependencies](requirements.txt) include PyTorch 2.14.1. The tests run without downloading a dataset or pretrained weights.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

<details>
<summary>Apple Silicon and Windows with NVIDIA GPUs</summary>

**Apple Silicon.** Use the commands above. If `python3 --version` reports 3.13, you can use `python3` to create the environment. Check MPS after installation.

```bash
python -c "import torch; print(torch.__version__); assert torch.backends.mps.is_available(), 'MPS unavailable'"
```

**Windows x64 with CUDA 12.6.** This example targets an RTX 3060 and still needs verification on Windows. Check the NVIDIA driver with `nvidia-smi`, then run these commands in PowerShell. Install the [CUDA build](https://download.pytorch.org/whl/cu126/torch/) first. For other GPUs, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); x = torch.ones(3, device='cuda', requires_grad=True); (x * x).sum().backward(); torch.cuda.synchronize()"
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Use `.\.venv\Scripts\python.exe` in place of `python` below if the environment is inactive. Create a separate virtual environment on each machine.

</details>

### Generate text with OpenAI's weights

Save [encoder.json](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json), [vocab.bpe](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe) and [model.safetensors](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) (548 MB) in `data/gpt2/`. Run this Python example on CPU.

```python
from pathlib import Path

import torch

from gpt2.model import GPT2
from gpt2.tokenizer import GPT2Tokenizer
from gpt2.weights import load_gpt2_weights

root = Path("data/gpt2")
tokenizer = GPT2Tokenizer(root / "encoder.json", root / "vocab.bpe")
model = GPT2().eval()
load_gpt2_weights(model, root / "model.safetensors")

prompt = torch.tensor([tokenizer.encode("The capital of France is")])
output = model.generate(prompt, max_new_tokens=16)
print(tokenizer.decode(output[0].tolist()))
```

### Train a small character model

Save [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as `data/input.txt`. These commands train for two updates, reload the checkpoint and run two more. The trainer selects CUDA, MPS or CPU in that order.

```bash
python -m gpt2.train --checkpoint checkpoints/demo.pt --batch-size 1 --eval-batches 1 --stop-after 2
python -m gpt2.train --checkpoint checkpoints/demo.pt --batch-size 1 --eval-batches 1 --resume --stop-after 4
```

For the full 1,200-step run, `python -m gpt2.train` uses `checkpoints/shakespeare.pt`. If that file exists, use `--resume` or choose a new path with `--checkpoint`. See the [guide to performance logs (Chinese)](notes/qa/05-training.md#43-查看性能记录).

### Pretrain GPT-2 124M

[`gpt2.pretrain`](gpt2/pretrain.py) defaults to CUDA and requires separate training and validation manifests plus a checkpoint path. Prepare the `.npy` shards first. The [stage 6 instructions (Chinese)](notes/qa/06-performance.md#准备完整语料和执行入口) cover manifest creation, snapshots and resuming. Inspect the options without starting a run.

```bash
python -m gpt2.shards --help
python -m gpt2.pretrain --help
```

## Learning path

Stages 0–6 are complete. The [prerequisites](docs/prerequisites.md) and [step-by-step notes](notes/README.md) are in Chinese.

| Stage | What I built and checked | Code |
| --- | --- | --- |
| [0 · Bigram](notes/qa/00-bigram.md) | A character-level baseline on Tiny Shakespeare | [bigram.py](warmup/bigram.py) |
| [1 · Tokenization](notes/qa/01-tokenizer.md) | BPE training and GPT-2 byte-level encoding | [tokenizer.py](gpt2/tokenizer.py) |
| [2 · Transformer](notes/qa/02-model.md) | Causal attention, residual blocks and weight tying | [model.py](gpt2/model.py) |
| [3 · Weights](notes/qa/03-weights.md) | Safetensors loading and reference logits | [weights.py](gpt2/weights.py) |
| [4 · Generation](notes/qa/04-generation.md) | Greedy decoding, temperature, top-k and top-p sampling | [generation tests](tests/test_gpt2_generate.py) |
| [5 · Training](notes/qa/05-training.md) | A small GPT, validation and checkpoint recovery | [train.py](gpt2/train.py) |
| [6 · Pretraining](notes/qa/06-performance.md) | Sharded data, distributed training and evaluation | [pretrain.py](gpt2/pretrain.py) · [speedup.py](gpt2/speedup.py) |

## Reports and experiments

### [124M baseline report (PDF)](reports/stage6-baseline/report.pdf)

The report covers training, scaling, cost and evaluation. The [report directory](reports/stage6-baseline/README.md) includes [per-step metrics](reports/stage6-baseline/data/metrics.csv), [A100 measurements](reports/stage6-baseline/data/speedup.json), figure scripts and LaTeX source. Raw logs, datasets and checkpoints are outside the repository.

### [45M data-order reanalysis](reports/data-order/README.md)

I reanalyzed 48 public training logs from [Noé Flandre](https://huggingface.co/NoeFlandre/gpt2-fineweb-edu-curriculum-learning). Across six seeds, **the ranking depended on how the evaluation weighted the text**. When the four score buckets counted equally, saving the highest-scoring 20% for last (cooldown) gave the lowest mean loss. When each bucket counted in proportion to its estimated share of corpus tokens, shuffling gave the lowest mean loss.

These results are exploratory. See the [breakdown by score](reports/data-order/figures/45m-final.png) and the [plan for controlled experiments on the 124M model (Chinese)](docs/research-data-order.md).

## Repository layout

| Directory | Contents |
| --- | --- |
| [`warmup/`](warmup/) · [`gpt2/`](gpt2/) | Bigram model, tokenizer, Transformer and training tools |
| [`tests/`](tests/) | Unit tests, checkpoint recovery and two-process CPU training checks |
| [`notes/qa/`](notes/qa/) · [`docs/`](docs/) | Learning notes, research plan and [decision log](docs/dev-log.md) |
| [`reports/`](reports/) · [`research/`](research/) | Experiment reports, analysis scripts and a neuron pilot study |

## References and license

This independent learning project draws on [OpenAI's GPT-2](https://github.com/openai/gpt-2), [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language-models.pdf) and Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt). The repository uses the [MIT License](LICENSE).
