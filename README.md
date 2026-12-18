<h1 align="center">Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in VLMs</h1>

<p align="center">
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://miicheyang.github.io/">Zeyuan Yang</a><sup>1,*</sup>,
  Zhuohao Chen<sup>1,*</sup>,
  <a href="https://jiabenchen.github.io/">Jiaben Chen</a><sup>1</sup>,
  Yao Zhang<sup>2</sup>,
  <a href="https://maohaos2.github.io/Maohao/">Maohao Shen</a><sup>3</sup>,
  <a href="https://people.csail.mit.edu/ganchuang/">Chuang Gan</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> UMass Amherst &nbsp;&nbsp; <sup>2</sup> UIUC &nbsp;&nbsp; <sup>3</sup> MIT<br>
  <sup>*</sup> Equal contribution
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.21380"><img src="https://img.shields.io/badge/arXiv-2610.21380-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2610.21380"></a>
  <a href="https://arxiv.org/pdf/2610.21380"><img src="https://img.shields.io/badge/Paper-PDF-0076B6" alt="Paper PDF"></a>
  <a href="para/README.md"><img src="https://img.shields.io/badge/Evaluation-Guide-20856E" alt="Evaluation guide"></a>
</p>

This repository contains the official implementation of **Perception and Reasoning Attribution (PARA)**.

**Why did a vision-language model get the answer wrong?** In the example below, one model misreads a table entry but applies the formula correctly. The other reads the table correctly but makes a mistake in the calculation. Both receive the same reward.

<p align="center">
  <img src="asset/teaser.png" width="100%" alt="Two models answer the same finance question incorrectly. One misreads the table, while the other makes a calculation error.">
</p>

PARA measures how often better visual information or stronger reasoning helps a model correct its mistakes. Across four models and 17 benchmarks, we find that reinforcement learning yields smaller gains as perceptual headroom grows. This motivates **Group-Relative Attention Distillation (GRAD)**, which uses the best rollout in each group to guide the visual attention of weaker rollouts.

<details open>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li><a href="#news">News</a></li>
    <li><a href="#how-para-works">How PARA Works</a></li>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#data-preparation">Data Preparation</a></li>
    <li><a href="#evaluation">Evaluation</a></li>
    <li><a href="#citation">Citation</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

## News

- **December 2026** · Our paper was accepted at **ICLR 2027**.
- **October 2026** · Our [preprint](https://arxiv.org/abs/2610.21380) is available on arXiv.

## How PARA Works

PARA starts with the questions that a target model answered incorrectly. It then tests two ways to recover those errors. In both tests, the model describing the image sees it **without the question**.

- **Perceptual headroom (PH).** A reference model describes the image. The target model tries again with the description alone and with the description alongside the image. Either correct answer counts as a recovery.
- **Reasoning headroom (RH).** The target model describes the image. A reference model answers from that description alone. A recovery counts only if the reference model also answers correctly from the original image.

<p align="center">
  <img src="asset/para_main.png" width="100%" alt="PARA interventions and measured perceptual and reasoning headroom for four models on PerceptionBench, MMMU, MathVista, and MME.">
</p>

On MME, Qwen3-VL-2B benefits more from stronger reasoning (70% of errors recovered) than from better visual information (55%). Gemma-3-27B shows the opposite pattern (51% for reasoning and 79% for perception). The same error can be recovered by both interventions, so the percentages can sum to more than 100%.

## Installation

```bash
git clone https://github.com/MiicheYang/PARA.git
cd PARA
conda create -n para python=3.11 -y
conda activate para
python -m pip install -r requirements.txt
```

The example below uses [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) locally through vLLM and a vision-capable OpenAI model as the reference. Install the two backends in a GPU environment that supports vLLM.

```bash
python -m pip install vllm openai
```

You can also run both models through APIs. See the [evaluation guide](para/README.md) for OpenAI-compatible endpoints, Anthropic, AWS Bedrock, and local vLLM.

## Data Preparation

Prepare 200 multiple-choice questions from the [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) validation split.

```bash
python -m para.make_items \
    --dataset Lin-Chen/MMStar --config val --split val \
    --question question --answer answer --image image \
    --multiple_choice --n 200 --out items/mmstar
```

For a custom benchmark, create an `items.jsonl` file with one record per line. Use unique IDs and image paths relative to the JSONL file. Include all choices in the question for multiple-choice items.

```json
{"id":"0","question":"Which bar is taller? A. Blue B. Orange","answer":"B","images":["chart.png"],"multiple_choice":true}
```

## Evaluation

Set `OPENAI_API_KEY` in your environment and set `ORACLE_MODEL` to a vision model ID available to your account. The reference model receives benchmark images and prompts. Start with five items to check the setup.

```bash
python -m para.run_para \
    --items items/mmstar/items.jsonl \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle "openai:${ORACLE_MODEL:?Set ORACLE_MODEL first}" \
    --limit 5 \
    --out para_out/mmstar
```

Remove `--limit 5` to evaluate all 200 items. The same command reuses cached responses in `--out`. Choose a new output directory if you change the dataset, prompt settings, or model endpoint. To combine multiple reference models, repeat `--oracle`. PARA counts each recovered question once per intervention across all references.

### Reading the results

| File in `para_out/mmstar/` | Contents |
| --- | --- |
| `para.<target>.json` | Baseline accuracy, error count (`n_F`), aggregate scores, and scores for each reference model |
| `para.<target>.per_sample.jsonl` | One record per original error with perception (`P`) and reasoning (`R`) recovery flags |
| Stage-specific JSONL files | Cached model responses for resuming an evaluation |

`PARA_PH` and `PARA_RH` divide the respective recovery counts by `n_F`. The [evaluation guide](para/README.md) defines the reasoning bottleneck index (`BI_R`) and reasoning share (`RS`).

<details>
  <summary><strong>Run the offline tests</strong></summary>

The tests use scripted model responses and generated images. They run on CPU without API keys or benchmark downloads.

```bash
python -m pip install pytest
python -m pytest -q tests/test_para.py
```

</details>

## Citation

If you use PARA in your research, please cite our paper.

```bibtex
@inproceedings{yang2027perception,
  title     = {Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in {VLMs}},
  author    = {Yang, Zeyuan and Chen, Zhuohao and Chen, Jiaben and Zhang, Yao and Shen, Maohao and Gan, Chuang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.21380}
}
```

## Acknowledgments

We thank Bairu Hou, Yuncong Yang, Ziwei Liu, Haoyu Zhen, Sunli Chen, Lixing Fang, and our friends for their helpful feedback and insightful discussions. We also thank the teams behind [Qwen](https://huggingface.co/Qwen), [vLLM](https://github.com/vllm-project/vllm), and [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) for making their models, software, and data available.

This repository is licensed under [Apache 2.0](LICENSE).
