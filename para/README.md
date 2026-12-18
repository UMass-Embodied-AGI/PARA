# PARA evaluation guide

See the [MMStar walkthrough](../README.md#evaluation) for a complete example.

## Input format

Use one JSON object per line with a unique ID. Image paths are relative to the JSONL file.
Include the choices in the question for multiple-choice items.

```json
{"id":"0","question":"Which bar is taller? A. Blue B. Orange","answer":"B","images":["chart.png"],"multiple_choice":true}
```

Use `multiple_choice: false` for free-form questions. For binary labels encoded as 1 and 0,
set `"question_type": "yes_no"` to map yes/true to 1 and no/false to 0.

## Model backends

Pass one `--target` and one or more `--oracle` arguments. Install the client for each backend you use.

| Model specification | Python package | Credentials |
| --- | --- | --- |
| `openai:<model>` | `openai` | `OPENAI_API_KEY` |
| `openai:<model>@<base_url>` | `openai` | `OPENAI_API_KEY` if required by the server |
| `anthropic:<model>` | `anthropic` | `ANTHROPIC_API_KEY` |
| `bedrock:<model_id>` | `boto3` | AWS credential chain and `AWS_REGION` |
| `vllm:<model_or_path>` | `vllm` | Local weights or Hugging Face access |

For an API-only run, set the model IDs and credentials in your environment.

```shell
python -m para.run_para --items items/mmstar/items.jsonl \
    --target "openai:${TARGET_MODEL:?Set TARGET_MODEL first}" \
    --oracle "anthropic:${ORACLE_MODEL:?Set ORACLE_MODEL first}" \
    --out para_out/mmstar-api
```

## Protocol

The paper uses 200 questions per benchmark and takes the union of recoveries from Claude Opus 4.8
and GPT-5.6-Luna. The examples use one reference for a quick start. To use both, repeat `--oracle`
with the corresponding model IDs from your providers.

[Prompts](./prompts.py) use the same answer instruction across conditions for each item.
The defaults allow 1,024 tokens for descriptions and 4,096 for answers. Local vLLM uses greedy
decoding. API backends use provider sampling defaults.

[Scoring](./scoring.py) compares the final balanced `\boxed{...}` answer with the gold label after
normalizing case, whitespace, and trailing periods. Missing or malformed boxes count as errors.
Failed requests stop the run so that you can retry them with the same command.

## Scores

Let **F** be the original errors, **P** the errors recovered by perception, and **R** those
recovered by reasoning. Each set counts an item only once across all reference models.
The per-reference flag **S** records whether the reference answered correctly from the original image.

| Output | Numerator | Denominator |
| --- | --- | --- |
| `PARA_PH` | Size of P | Size of F |
| `PARA_RH` | Size of R | Size of F |
| `BI_P` | Size of P | Size of P ∪ R |
| `BI_R` | Size of R | Size of P ∪ R |
| `RS` | Size of R | Size of P plus size of R |

The implementation returns zero for a zero denominator.

## Offline tests

Run from the repository root. These tests use scripted responses and require no API keys or GPU.

```shell
python -m pip install pytest
python -m pytest -q tests/test_para.py
```
