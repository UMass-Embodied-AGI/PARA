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
[![Evaluation Guide](https://img.shields.io/badge/Evaluation-Guide-blue?style=flat)](./para/README.md)

</div>

<p align="center">
  <img src="./asset/teaser.png" width="100%" alt="Two models get the same question wrong. One misreads the table and the other makes a calculation error.">
</p>

## Introduction

**Two models can fail the same question for different reasons.** In the example above, one model misreads
a table entry and applies the formula correctly. The other reads the table correctly but makes
a calculation error. An accuracy reward treats both responses alike.

**Perception and Reasoning Attribution (PARA)** measures how often a model can correct its errors
with better visual information or stronger reasoning. Across four models and 17 benchmarks, we find
that reinforcement learning yields smaller gains when more errors are recoverable through perception.
This motivates **Group-Relative Attention Distillation (GRAD)**, which uses the best rollout in a
group to guide the visual attention of weaker rollouts.

## News

- **[2026-12]** Our paper was accepted at **ICLR 2027**.
- **[2026-10]** Our [preprint](https://arxiv.org/abs/2610.21380) appeared on arXiv.

## Documentation

- [Installation](#installation)
- [Evaluation](#evaluation) · [Input format and model backends](./para/README.md)
- [Interpreting the results](#interpreting-the-results) · [Scoring](./para/scoring.py)
- [GRAD](#grad) · [PyTorch implementation](./grad.py)
- [Citation](#citation) · [License](#license)

## Installation

```shell
git clone https://github.com/UMass-Embodied-AGI/PARA.git
cd PARA
conda create -n para python=3.11 -y
conda activate para
python -m pip install -r requirements.txt
```

The example uses a local [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
target and an OpenAI vision model as the reference. Install their backends on a machine with a
GPU that supports vLLM, or [use API endpoints for both models](./para/README.md#model-backends).

```shell
python -m pip install vllm openai
```

## Evaluation

### 1. Prepare the benchmark

[make_items.py](./para/make_items.py) saves images and one JSON record per question. This example
selects 200 items from the [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) validation split.

```shell
python -m para.make_items \
    --dataset Lin-Chen/MMStar --config val --split val \
    --question question --answer answer --image image \
    --multiple_choice --n 200 --out items/mmstar
```

### 2. Run PARA

Set `OPENAI_API_KEY` and `ORACLE_MODEL` in your environment. Choose a vision model that can
answer questions and describe images. The reference model receives benchmark images and prompts.

```shell
python -m para.run_para \
    --items items/mmstar/items.jsonl \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle "openai:${ORACLE_MODEL:?Set ORACLE_MODEL first}" \
    --limit 5 --out para_out/mmstar
```

Remove `--limit 5` for all 200 questions. Repeat `--oracle` to combine reference models.
[run_para.py](./para/run_para.py) caches each stage in `--out` so you can resume an interrupted run.
Use a fresh directory when changing the data, prompts, token budgets, or model weights.

### 3. Read the output

- `para.<target>.json` contains baseline accuracy, the number of errors (`n_F`), aggregate scores,
  and a breakdown by reference model.
- `para.<target>.per_sample.jsonl` records which interventions recovered each error.

## Interpreting the results

Both interventions start with the target model's errors. The model describing the image never
sees the question.

- **Perceptual headroom** (`PARA_PH`) measures the fraction recovered when the target receives a
  reference description, either alone or alongside the image.
- **Reasoning headroom** (`PARA_RH`) measures the fraction recovered when the reference answers
  from the target's description alone. The reference must also answer correctly from the image.

<p align="center">
  <img src="./asset/para_main.png" width="100%" alt="PARA interventions and headroom across four models on PerceptionBench, MMMU, MathVista, and MME.">
</p>

On MME, stronger reasoning recovers 70% of Qwen3-VL-2B's errors and better visual information
recovers 55%. For Gemma-3-27B, the pattern reverses (51% and 79%, respectively). The two
percentages can sum to more than 100% because both interventions can recover the same error.

## GRAD

[grad.py](./grad.py) implements the attention objective in Section 5 with PyTorch.
It takes tensors from a GRPO trainer. The trainer supplies rollouts, rewards, advantages,
and the policy loss.

1. For each rollout, pass last-layer response queries and image keys to `visual_attention`.
   Use tensors shaped `[heads, tokens, head_dim]` after rotary embeddings and key-head expansion.
   Exclude padding. The function normalizes over image keys per head, then averages over heads
   and response tokens.
2. Stack the distributions as `[prompts, siblings, visual_tokens]`. Keep each prompt's complete
   group together. Siblings must share the same visual layout. Use zero padding across prompts.
3. Supply the old policy's attention as `old` and the current policy's differentiable attention
   as `current`. Rewards, GRPO advantages, and response lengths each have shape `[prompts, siblings]`.

```python
from grad import grad_loss

loss = grpo_loss + grad_loss(current, old, rewards, advantages, lengths)
```

The highest-reward valid sibling supplies the detached target. The shortest response wins a tie.
The loss averages advantage-weighted Jensen–Shannon divergence over valid negative-advantage
students, with a default coefficient of 1 in the example above. For distributed training, select
targets before splitting groups and normalize the summed loss by the global student count.

Run the [CPU tests](./tests/test_grad.py) with `python -m pytest -q tests/test_grad.py` after
installing PyTorch and pytest.

## Citation

```bibtex
@inproceedings{yang2027perception,
  title     = {Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in {VLMs}},
  author    = {Yang, Zeyuan and Chen, Zhuohao and Chen, Jiaben and Zhang, Yao and Shen, Maohao and Gan, Chuang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.21380}
}
```

## License

[Apache 2.0](./LICENSE).
