# PARA: Perception and Reasoning Attribution

PARA takes the items a model gets wrong on a benchmark and measures how many it would get right with
better perception (an oracle's description of the image) and how many with better reasoning (an oracle
reasoning from the model's own description).

For target model M, failure set F (n_F = |F|) and oracles o:

| set | an item i in F is in it when |
|---|---|
| P_o | M answers i correctly given o's question-blind description, from the description alone **or** from the image plus the description |
| R_o | o answers i correctly from M's own question-blind description (no image), **and** o answers i correctly from the image (solvability check) |

P = ∪_o P_o and R = ∪_o R_o. The scores are:

    PARA_PH = |P| / n_F      PARA_RH = |R| / n_F      BI_R = |R| / |P ∪ R|      RS = |R| / (|P| + |R|)

## Models are swappable

The target and every oracle are given as a spec string, so any API or local model can be plugged in:

| spec | backend | credentials |
|---|---|---|
| `openai:<model>` | OpenAI chat API | `OPENAI_API_KEY` |
| `openai:<model>@<base_url>` | any OpenAI-compatible server, e.g. `vllm serve` | `OPENAI_API_KEY` (any value for a local server) |
| `anthropic:<model>` | Anthropic Messages API | `ANTHROPIC_API_KEY` |
| `bedrock:<model_id>` | AWS Bedrock Converse API | AWS credential chain, `AWS_REGION` |
| `vllm:<hf_model_path>` | local offline vLLM | — |

To add a provider, subclass `para.backends.Backend` and register it in `make_backend`.

## Run

Install the [base requirements](../requirements.txt) from the repository root. The example uses a local vLLM target and two API oracles. Replace the model names with ones available to your accounts. For Bedrock, install `boto3`.

```bash
python -m pip install openai anthropic vllm  # for the example below

# 1. items: a JSONL of {"id", "question", "answer", "images": [paths], "multiple_choice"}
python -m para.make_items --dataset Lin-Chen/MMStar --split val --question question --answer answer \
    --image image --multiple_choice --n 200 --out items/mmstar

# 2. PARA
# Set ANTHROPIC_API_KEY and OPENAI_API_KEY in your environment first.
python -m para.run_para --items items/mmstar/items.jsonl --out para_out/mmstar \
    --target vllm:Qwen/Qwen3-VL-4B-Instruct \
    --oracle anthropic:claude-opus-4-8 --oracle openai:gpt-5.6-luna
```

Output in `--out`:
- `para.<target>.json`: the scores for the oracle union, plus each oracle alone under `per_oracle`.
- `para.<target>.per_sample.jsonl`: the P, S and R membership of every failure.
- One cache file per stage. Re-running resumes from the cache, and adding an oracle runs only that oracle's calls.

Settings used in the paper:
- 200 items per benchmark.
- The multiple-choice instruction on natively multiple-choice benchmarks (`multiple_choice: true`) and the plain instruction elsewhere (`--instruction auto`).
- 1024 tokens for descriptions and 4096 for answers.
- Local models decode greedily. API models run with their default sampling.
- [Answer scoring](scoring.py) extracts a `\boxed{}` answer when present and applies normalization, yes/no, option-letter, numeric, and substring matching.
