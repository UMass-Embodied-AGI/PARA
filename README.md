# PARA · Perception and Reasoning Attribution

[Perception or Reasoning? Diagnosing and Tackling Reinforcement Learning Bottlenecks in VLMs](https://arxiv.org/abs/2610.21380) · ICLR 2027

Zeyuan Yang, Zhuohao Chen, Jiaben Chen, Yao Zhang, Maohao Shen, Chuang Gan

PARA estimates how many of a vision-language model's errors can be recovered by providing more visual information or by using a stronger reasoner. This release contains the PARA diagnostic. The GRAD training code will follow separately.

## Getting started

Run the commands from the repository root in a Python environment with Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
python -m para.make_items --help
python -m para.run_para --help
```

Install the client for each backend you use. See the [evaluation guide](para/README.md) for the input format, model options, and an MMStar example. Use a separate output directory for each benchmark and evaluation configuration to avoid reusing cached responses from a different run.

## Offline tests

```bash
python -m pip install pytest
python -m pytest -q tests/test_para.py
```

The tests use scripted responses and small generated images. They require no GPU, API credentials, or dataset downloads.

## License

[Apache 2.0](LICENSE)
