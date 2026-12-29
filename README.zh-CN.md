# 从零实现 GPT-2

[English](README.md) · **简体中文**

为了弄清楚语言模型是怎么工作的，我用 PyTorch 从字节级 BPE 分词器一路写到多卡训练。先加载 OpenAI 发布的权重，核对模型每个位置的输出，再从随机初始化开始，用 **98.5 亿个 FineWeb-Edu token 训练了一个 124M 参数的 GPT-2**。

**[124M 预训练完整报告（英文 PDF）](reports/stage6-baseline/report.pdf)** · [45M 数据顺序重分析](reports/data-order/README.md) · [快速开始](#快速开始) · [学习路线](#学习路线)

## 训练与评测

这次训练用了 **8 张 H100，耗时约 84 分钟**，包括验证和保存断点的时间。全程共 [18,794 步](reports/stage6-baseline/data/run_summary.json)，每步 8 张卡合计处理 524,288 个 token。

| 模型 | FineWeb-Edu 验证 loss ↓ | ARC-Easy ↑ | PIQA ↑ |
| --- | ---: | ---: | ---: |
| OpenAI GPT-2 124M | 3.2999 | 43.81% | 62.89% |
| 从零训练，第 17,000 步 | 3.0747 | 52.53% | 61.59% |
| 从零训练，最终第 18,794 步 | 3.1000 | 54.29% | 61.37% |

[评测数据](reports/stage6-baseline/data/evaluation.json) · loss 是在本次训练单独划出的验证集上算的下一 token 交叉熵，单位为 nat。ARC-Easy 和 PIQA 采用零样本准确率，按选项的总对数概率打分，未做长度归一化。

**选哪一步的模型，要看任务。** 从第 17,000 步到训练结束，验证 loss 回升了，ARC-Easy 的准确率却又提高了约 1.8 个百分点。和官方 GPT-2 比，最终模型在 ARC-Easy 科学题上高约 10.5 个百分点，在 PIQA 日常物理常识题上低约 1.5 个百分点。考虑到评测误差，PIQA 的差距还不足以下定论。

![左图是全程训练和验证 loss，右图放大了最后三分之一。验证 loss 在第 17,500 步降至 3.0741，最终回升到 3.1000。](notes/qa/figures/06-loss.png)

**为什么训练到最后，验证 loss 反而升了？** 验证 loss 在**第 17,500 步降至最低点 3.0741**，随后回升到 3.1000。这次用的[预分词数据](https://huggingface.co/datasets/minhnguyent546/fineweb-edu-10BT-for-modern-gpt/tree/7d0b4f4b204a22cb132c3d3f8cf7d088b0d0c895)按文档的教育质量分从低到高排列。到训练末段，模型在没见过的同类高分文本上表现更好，在混合了不同分数的验证集上却退步了。[查看下游准确率随训练进度的变化](notes/qa/figures/06-trajectory.png)

**结果的局限。** 这次只用一个随机种子训练了一次。验证集和训练集都来自 FineWeb-Edu，对自己的模型有利，文档也还没有做完整的跨集去重。另据估算，Karpathy 验证集约 99% 的文档出现在了本次训练数据里，因此表中没有采用那份验证集的结果。

### 训练速度

在单独做的 [A100 单卡测速](notes/qa/figures/06-speedup.png)中，吞吐量从 FP32 的 **15,323 token/s 提高到 135,671 token/s，达到原来的 8.85 倍**。提升最大的是 TF32 和 `torch.compile`。测速还逐项加入了 BF16、PyTorch 缩放点积注意力（SDPA）、词表补齐和融合 AdamW。H100 正式训练用的是普通 AdamW。

## 模型结构

[`GPT2`](gpt2/model.py) 接收形状为 `(B, T)` 的 token ID，为每个位置输出下一 token 的分数，形状为 `(B, T, V)`。模型先将 token 向量与可学习的位置向量相加，经过 12 个采用前置 LayerNorm 的 Transformer 块，再做一次 LayerNorm，最后用与 token 嵌入层共享的权重给词表里的每个候选打分。

| 上下文长度 | 隐藏层宽度 | 每层注意力头数 | MLP 中间层宽度 | 词表大小 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 token | 768 | 12 | 3,072 | 50,257 token |

为了加速矩阵乘法，124M 预训练时把共享的嵌入表补齐到了 50,304 行。评测时仍使用原始词表。

<details>
<summary>查看完整前向过程和残差连接图</summary>

| 完整模型 | 单个 Transformer 块 |
| :---: | :---: |
| ![token 和位置嵌入经过 12 个块，再用共享权重输出分数](notes/qa/figures/gpt2-forward.svg) | ![因果自注意力和 MLP 分别有前置 LayerNorm 和残差连接](notes/qa/figures/gpt2-transformer-block.svg) |

</details>

**如何确认实现正确？** 加载 OpenAI 的 124M 权重后，我在 CPU 上用 FP32 和 Hugging Face Transformers 对照了 5 组输入。logits 最大绝对误差为 `3.43e-5`，全部 92 个位置上得分最高的 token 都一致。[对照方法与验收结果](notes/qa/03-weights.md#阶段-3-验收报告)

## 快速开始

在仓库根目录使用 Python 3.13 运行以下命令。[依赖清单](requirements.txt)固定了 PyTorch 2.14.1 等版本。运行测试无需下载语料或预训练权重。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

<details>
<summary>Apple Silicon 和 Windows NVIDIA 显卡的环境配置</summary>

**Apple Silicon。** 使用上面的命令即可。如果 `python3 --version` 显示 3.13，可以直接用 `python3` 创建虚拟环境。安装后检查 MPS 是否可用。

```bash
python -c "import torch; print(torch.__version__); assert torch.backends.mps.is_available(), 'MPS unavailable'"
```

**Windows x64，CUDA 12.6。** 以下组合面向 RTX 3060，仍待 Windows 实机验证。先用 `nvidia-smi` 确认显卡和驱动可识别，再在 PowerShell 中运行。先安装指定的 [CUDA 构建](https://download.pytorch.org/whl/cu126/torch/)，其他显卡可参考 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); x = torch.ones(3, device='cuda', requires_grad=True); (x * x).sum().backward(); torch.cuda.synchronize()"
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

如果没有激活虚拟环境，下文命令中的 `python` 换成 `.\.venv\Scripts\python.exe`。每台机器单独创建虚拟环境。

</details>

### 加载官方权重生成文本

把 [encoder.json](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json)、[vocab.bpe](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe) 和 [model.safetensors](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors)（548 MB）保存到 `data/gpt2/`。下面的 Python 示例在 CPU 上运行。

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

### 从零训练字符级小模型

把 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 保存为 `data/input.txt`。第一条命令训练两步并保存断点，第二条读档再训练两步。程序依次尝试 CUDA、MPS 和 CPU。

```bash
python -m gpt2.train --checkpoint checkpoints/demo.pt --batch-size 1 --eval-batches 1 --stop-after 2
python -m gpt2.train --checkpoint checkpoints/demo.pt --batch-size 1 --eval-batches 1 --resume --stop-after 4
```

完整训练 1,200 步可运行 `python -m gpt2.train`，默认断点路径为 `checkpoints/shakespeare.pt`。如果文件已存在，可加 `--resume` 续训，或用 `--checkpoint` 指定新路径。[查看训练与性能日志](notes/qa/05-training.md#43-查看性能记录)

### 预训练 GPT-2 124M

[`gpt2.pretrain`](gpt2/pretrain.py) 默认使用 CUDA，需要指定训练清单、验证清单和断点路径。先准备好 `.npy` 分片，清单生成、历史快照和断点续训见[阶段 6 操作说明](notes/qa/06-performance.md#准备完整语料和执行入口)。以下命令只查看参数，不会启动训练。

```bash
python -m gpt2.shards --help
python -m gpt2.pretrain --help
```

## 学习路线

阶段 0 到 6 都已完成。可以先看[前置知识大纲](docs/prerequisites.md)，再跟着[分阶段笔记](notes/README.md)读代码。

| 阶段 | 实现与验证内容 | 代码 |
| --- | --- | --- |
| [0 · Bigram 热身](notes/qa/00-bigram.md) | 用 Tiny Shakespeare 训练字符级基线 | [bigram.py](warmup/bigram.py) |
| [1 · 分词器](notes/qa/01-tokenizer.md) | 训练 BPE，实现 GPT-2 字节级编码 | [tokenizer.py](gpt2/tokenizer.py) |
| [2 · Transformer](notes/qa/02-model.md) | 因果注意力、残差块和权重共享 | [model.py](gpt2/model.py) |
| [3 · 加载权重](notes/qa/03-weights.md) | 读取 Safetensors，和参考实现对照 logits | [weights.py](gpt2/weights.py) |
| [4 · 文本生成](notes/qa/04-generation.md) | 贪心解码、温度、top-k 和 top-p 采样 | [生成测试](tests/test_gpt2_generate.py) |
| [5 · 小规模训练](notes/qa/05-training.md) | 字符级 GPT 的训练、验证与断点续训 | [train.py](gpt2/train.py) |
| [6 · 正式预训练](notes/qa/06-performance.md) | 分片读取、多卡训练与评测 | [pretrain.py](gpt2/pretrain.py) · [speedup.py](gpt2/speedup.py) |

## 报告与实验

### [124M 基线训练报告（英文 PDF）](reports/stage6-baseline/report.pdf)

报告记录了训练配置、多卡扩展效率、成本和评测结果。[报告目录](reports/stage6-baseline/README.md)提供[每步训练指标](reports/stage6-baseline/data/metrics.csv)、[A100 测速数据](reports/stage6-baseline/data/speedup.json)、绘图脚本和 LaTeX 源文件。原始日志、语料和模型断点保存在仓库之外。

### [45M 数据顺序重分析](reports/data-order/README.md)

我重新分析了 [Noé Flandre](https://huggingface.co/NoeFlandre/gpt2-fineweb-edu-curriculum-learning) 公开的 48 次训练日志。在 6 个随机种子上取平均后，**哪种数据顺序表现最好，取决于评测时怎么给文本加权**。四个分数段等权时，把得分最高的 20% 留到最后读（cooldown），平均 loss 最低。按各段 token 在语料中的估计占比加权时，随机打乱的平均 loss 最低。

这些结论来自探索性分析。详见[各分数段的结果](reports/data-order/figures/45m-final.png)和 [124M 后续对照实验计划](docs/research-data-order.md)。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [`warmup/`](warmup/) · [`gpt2/`](gpt2/) | Bigram、分词器、Transformer 和训练工具 |
| [`tests/`](tests/) | 单元测试、断点恢复与 CPU 双进程训练对照 |
| [`notes/qa/`](notes/qa/) · [`docs/`](docs/) | 学习笔记、研究计划和[开发日志](docs/dev-log.md) |
| [`reports/`](reports/) · [`research/`](research/) | 实验报告、分析脚本和神经元先导实验 |

## 参考资料与许可证

这个独立的个人学习项目参考了 [OpenAI 官方 GPT-2 仓库](https://github.com/openai/gpt-2)、论文 [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language-models.pdf) 和 Andrej Karpathy 的 [build-nanogpt](https://github.com/karpathy/build-nanogpt)。本仓库使用 [MIT License](LICENSE)。
