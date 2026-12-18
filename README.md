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
git clone https://github.com/UMass-Embodied-AGI/PARA-GRAD.git
cd PARA-GRAD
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

Prepare 200 questions from MMStar.

```shell
python -m para.make_items \
    --dataset Lin-Chen/MMStar --config val --split val \
    --question question --answer answer --image image \
    --multiple_choice --n 200 --out items/mmstar
```

This example evaluates Qwen3-VL-4B-Instruct locally and uses GPT-5.4 mini as the reference model.
Set `OPENAI_API_KEY` to your OpenAI API key before running the command.

```shell
python -m para.run_para \
    --items items/mmstar/items.jsonl \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle openai:gpt-5.4-mini \
    --out para_out/mmstar
```

In `openai:gpt-5.4-mini`, `openai` selects the provider and `gpt-5.4-mini` selects the model.
Replace the model name to use another OpenAI vision model. Repeat `--oracle` to use multiple references.

Scores, per-question results, and cached responses are saved in `para_out/mmstar/`.
Use a new output directory when changing the evaluation setup.

## GRAD

**Group-Relative Attention Distillation (GRAD)** adds a visual attention loss to GRPO.
Within each prompt group, the highest-reward valid rollout teaches the rollouts with
negative advantages. The shortest response breaks ties.

The training code builds on Vision-SR1, EasyR1 and veRL. The [GRAD implementation](./grad)
contains the attention hook, loss and training configuration.

Train Qwen3-VL-4B-Instruct on Vision-SR1-47K with four GPUs.

```shell
bash grad/train.sh
```

For Qwen3-VL-2B-Instruct, use the same settings with a separate checkpoint directory.

```shell
bash grad/train.sh \
    worker.actor.model.model_path=Qwen/Qwen3-VL-2B-Instruct \
    trainer.experiment_name=grad_qwen3vl2b
```

The default recipe uses 128 prompts per optimizer batch, eight rollouts per prompt and
a GRAD coefficient of 1.0. Checkpoints are saved in `saves/<experiment_name>/` every
15 steps through step 270.

## Citation

If you use PARA or GRAD in your research, please cite our paper.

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

The PARA and GRAD code in this repository is licensed under the **Apache License, Version 2.0**
(Apache-2.0). See [LICENSE](./LICENSE) for the full terms and `NOTICE` for upstream credits.
Third-party models and datasets are subject to their respective licenses.
