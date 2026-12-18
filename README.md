<div align="center">

# Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in VLMs

[Zeyuan Yang](https://miicheyang.github.io/)<sup>*</sup>,
Zhuohao Chen<sup>*</sup>,
[Jiaben Chen](https://jiabenchen.github.io/),
Yao Zhang,
[Maohao Shen](https://maohaos2.github.io/Maohao/),
[Chuang Gan](https://people.csail.mit.edu/ganchuang/)

**ICLR 2027** · <sup>*</sup> Equal contribution

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=white)](https://arxiv.org/pdf/2610.21380)
[![arXiv](https://img.shields.io/badge/arXiv-2610.21380-B31B1B?style=flat)](https://arxiv.org/abs/2610.21380)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat)](./LICENSE)

</div>

<p align="center">
  <img src="./asset/teaser.png" width="100%" alt="Two models get the same question wrong. One misreads the table and the other makes a calculation error.">
</p>

## Installation

```shell
git clone https://github.com/UMass-Embodied-AGI/PARA.git
cd PARA
conda create -n para python=3.11 -y
conda activate para
python -m pip install -r requirements.txt
```

GRAD uses PyTorch. The PARA example below uses vLLM on a GPU and an OpenAI vision model.

```shell
python -m pip install torch vllm openai
```

## PARA

[Perception and Reasoning Attribution](./para/run_para.py) measures how often better visual
information or stronger reasoning helps a model correct its errors.

Prepare 200 questions from [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar).

```shell
python -m para.make_items \
    --dataset Lin-Chen/MMStar --config val --split val \
    --question question --answer answer --image image \
    --multiple_choice --n 200 --out items/mmstar
```

Set `OPENAI_API_KEY` and `ORACLE_MODEL` to your API key and a vision model ID. Run PARA
with [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) as the target.

```shell
python -m para.run_para \
    --items items/mmstar/items.jsonl \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle "openai:${ORACLE_MODEL:?Set ORACLE_MODEL first}" \
    --out para_out/mmstar
```

Repeat `--oracle` to combine reference models. The output directory contains scores,
per-question results, and cached responses. Use a new directory for each evaluation setup.

## GRAD

[Group-Relative Attention Distillation](./grad.py) adds an attention loss to a GRPO trainer.
The highest-reward sibling supplies the attention target. The shortest response wins a tie.

Use `visual_attention(response_q, visual_k)` for each rollout's last-layer response queries
and image keys. Exclude padding and keep each prompt's rollout group together.

```python
from grad import grad_loss

# current, old: [prompts, rollouts, visual tokens]
# rewards, advantages, lengths: [prompts, rollouts]
loss = grpo_loss + grad_loss(current, old, rewards, advantages, lengths)
```

The loss updates only valid rollouts with negative advantages. It uses the current policy's
attention for students and detached old-policy attention for targets.
