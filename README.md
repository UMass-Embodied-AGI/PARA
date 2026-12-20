<div align="center">

# Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in VLMs

Zeyuan Yang<sup>*</sup>, Zhuohao Chen<sup>*</sup>, Jiaben Chen, Yao Zhang, Maohao Shen, Chuang Gan

**ICLR 2027** · <sup>*</sup> Equal contribution

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=white)](https://arxiv.org/pdf/2610.21380)
[![arXiv](https://img.shields.io/badge/arXiv-2610.21380-B31B1B?style=flat)](https://arxiv.org/abs/2610.21380)

</div>

<p align="center">
  <img src="./asset/teaser.png" width="100%" alt="Two models get the same question wrong. One misreads the table and the other makes a calculation error.">
</p>

## Installation

```shell
git clone https://github.com/UMass-Embodied-AGI/PARA.git
cd PARA
```

For PARA, install the evaluation tools and the backends used in the example.

```shell
conda create -n para python=3.11 -y
conda activate para
python -m pip install -r requirements.txt
python -m pip install torch vllm openai
```

For GRAD, use a separate Linux environment with CUDA 12.8.

```shell
conda create -n grad python=3.12 -y
conda activate grad
bash grad/install.sh
```

## PARA

**Perception and Reasoning Attribution (PARA)** measures how often better visual
information or stronger reasoning helps a model correct its errors.

Prepare `N` questions from MMStar. Replace `N` with the desired sample size.

```shell
python -m para.make_items \
    --dataset Lin-Chen/MMStar --config val --split val \
    --question question --answer answer --image image \
    --multiple_choice --n N --out items/mmstar
```

This example evaluates Qwen3-VL-4B-Instruct locally with GPT-6 Astra as the reference model.
Set `OPENAI_API_KEY` before running it.

```shell
python -m para.run_para \
    --items items/mmstar/items.jsonl \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle openai:gpt-6-astra \
    --out para_out/mmstar
```

Replace the `--oracle` model name to use a different reference model.

## GRAD

**Group-Relative Attention Distillation (GRAD)** adds a visual attention loss to GRPO.
Within each prompt group, the highest-reward valid rollout teaches the rollouts with
negative advantages. The shortest response breaks ties.

Train Qwen3-VL-4B-Instruct on Vision-SR1-47K with eight GPUs.

```shell
bash grad/train.sh
```

For Qwen3-VL-2B-Instruct, use the same eight-GPU script with a separate checkpoint directory.

```shell
bash grad/train.sh \
    worker.actor.model.model_path=Qwen/Qwen3-VL-2B-Instruct \
    trainer.experiment_name=grad_qwen3vl2b
```

The default recipe uses 128 prompts per optimizer batch, eight rollouts per prompt and
a GRAD coefficient of 1.0.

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

Licensed under Apache-2.0. See [LICENSE](./LICENSE) and [NOTICE](./NOTICE).
