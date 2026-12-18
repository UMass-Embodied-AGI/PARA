"""Model backends for PARA. Every model (the target and each oracle) is addressed by one spec string:

    openai:<model>[@<base_url>]   any OpenAI-compatible chat endpoint (OpenAI, a `vllm serve` server, ...)
    anthropic:<model>             Anthropic Messages API
    bedrock:<model_id>            AWS Bedrock Converse API (region from AWS_REGION, default us-west-2)
    vllm:<hf_model_path>          local offline vLLM engine (greedy decoding)

e.g. `openai:gpt-5.6-luna`, `anthropic:claude-opus-4-8`, `bedrock:us.anthropic.claude-opus-4-8`,
`openai:Qwen/Qwen3-VL-4B-Instruct@http://localhost:8000/v1`, `vllm:Qwen/Qwen3-VL-4B-Instruct`.

Credentials come from the environment: OPENAI_API_KEY, ANTHROPIC_API_KEY, or the usual AWS credential chain.

To add another provider, subclass `Backend` and implement `_one(images, text, max_tokens)`, or override `batch`.
A request is (images, text): a list of PIL images (possibly empty) followed by the text, in one user turn.
API models run with their default sampling (no temperature is sent); local models decode greedily.
"""
from __future__ import annotations

import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

_MAX_IMAGE_BYTES = 5 * 1024 * 1024    # per-image request limit of the Anthropic and Bedrock APIs


def _encode(img, limit=_MAX_IMAGE_BYTES):
    """PNG bytes, or a progressively downscaled JPEG when the PNG exceeds the per-image limit."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data, fmt = buf.getvalue(), "png"
    if len(data) > limit:
        im, fmt = img.convert("RGB"), "jpeg"
        for scale in (1.0, 0.75, 0.5, 0.4, 0.3, 0.2):
            w, h = im.size
            im2 = im if scale == 1.0 else im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            buf = io.BytesIO()
            im2.save(buf, format="JPEG", quality=90)
            data = buf.getvalue()
            if len(data) <= limit:
                break
    return data, fmt


class Backend:
    def __init__(self, model, concurrency=8, retries=4):
        self.model, self.concurrency, self.retries = model, concurrency, retries

    def _one(self, images, text, max_tokens):
        raise NotImplementedError

    def _call(self, req, max_tokens):
        for attempt in range(self.retries + 1):
            try:
                return self._one(req[0], req[1], max_tokens)
            except Exception as e:  # noqa: BLE001 - network / throttling errors are retried, then recorded
                if attempt == self.retries:
                    print(f"[para] {self.model}: request failed ({str(e)[:160]})", flush=True)
                    return None
                time.sleep(2 ** attempt)

    def batch(self, requests, max_tokens):
        """requests: list of (images, text). Returns a list of strings (None for a failed request)."""
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(lambda r: self._call(r, max_tokens), requests))


class OpenAIBackend(Backend):
    def __init__(self, model, base_url=None, **kw):
        super().__init__(model, **kw)
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))

    def _one(self, images, text, max_tokens):
        content = []
        for im in images:
            data, fmt = _encode(im)
            url = f"data:image/{fmt};base64,{base64.b64encode(data).decode()}"
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": text})
        resp = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": content}], max_completion_tokens=max_tokens)
        return (resp.choices[0].message.content or "").strip()


class AnthropicBackend(Backend):
    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        import anthropic
        self.client = anthropic.Anthropic()

    def _one(self, images, text, max_tokens):
        content = []
        for im in images:
            data, fmt = _encode(im)
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": f"image/{fmt}", "data": base64.b64encode(data).decode()}})
        content.append({"type": "text", "text": text})
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


class BedrockBackend(Backend):
    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-west-2"))

    def _one(self, images, text, max_tokens):
        content = [{"text": text}]          # text first, then the images (as in the reported runs)
        for im in images:
            data, fmt = _encode(im)
            content.append({"image": {"format": fmt, "source": {"bytes": data}}})
        resp = self.client.converse(modelId=self.model, messages=[{"role": "user", "content": content}],
                                    inferenceConfig={"maxTokens": max_tokens})
        for blk in resp["output"]["message"]["content"]:      # skip reasoning blocks, return the text block
            if "text" in blk:
                return blk["text"].strip()
        return ""


class VLLMBackend(Backend):
    """Local offline vLLM engine; the whole batch goes to the engine in one call, greedy decoding."""

    def __init__(self, model, max_model_len=32768, max_pixels=1003520, **kw):
        super().__init__(model, **kw)
        from vllm import LLM
        self.llm = LLM(model=model, max_model_len=max_model_len, limit_mm_per_prompt={"image": 8},
                       mm_processor_kwargs={"max_pixels": max_pixels},
                       gpu_memory_utilization=float(os.environ.get("VLLM_GPU_MEM", "0.85")),
                       enable_prefix_caching=os.environ.get("VLLM_PREFIX_CACHE", "1") == "1")

    def batch(self, requests, max_tokens):
        from vllm import SamplingParams
        convs = []
        for images, text in requests:
            content = [{"type": "image_pil", "image_pil": im} for im in images]
            content.append({"type": "text", "text": text})
            convs.append([{"role": "user", "content": content}])
        outs = self.llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=True)
        return [o.outputs[0].text.strip() for o in outs]


def make_backend(spec, concurrency=8):
    kind, _, rest = spec.partition(":")
    if not rest:
        raise ValueError(f"backend spec must look like <kind>:<model>, got {spec!r}")
    if kind == "openai":
        model, _, base_url = rest.partition("@")
        return OpenAIBackend(model, base_url=base_url or None, concurrency=concurrency)
    if kind == "anthropic":
        return AnthropicBackend(rest, concurrency=concurrency)
    if kind == "bedrock":
        return BedrockBackend(rest, concurrency=concurrency)
    if kind == "vllm":
        return VLLMBackend(rest)
    raise ValueError(f"unknown backend kind {kind!r} (openai | anthropic | bedrock | vllm)")
