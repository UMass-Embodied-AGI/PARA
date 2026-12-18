_CTX = {
    "enabled": False,
    "image_mask_packed": None,
    "resp_mask_packed": None,
    "cu_seqlens": None,
    "captured": None,
}


def set_capture_context(image_mask_packed, resp_mask_packed, cu_seqlens):
    _CTX.update(
        enabled=True,
        image_mask_packed=image_mask_packed,
        resp_mask_packed=resp_mask_packed,
        cu_seqlens=cu_seqlens,
        captured=None,
    )


def get_captured():
    return _CTX["captured"]


def clear_capture_context():
    _CTX.update(enabled=False, image_mask_packed=None, resp_mask_packed=None, cu_seqlens=None, captured=None)


def _project_qk(mod, hs, cos, sin):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

    bsz, q_len, _ = hs.shape
    hd = mod.head_dim
    q = mod.q_norm(mod.q_proj(hs).view(bsz, q_len, -1, hd)).transpose(1, 2)
    k = mod.k_norm(mod.k_proj(hs).view(bsz, q_len, -1, hd)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, repeat_kv(k, mod.num_key_value_groups)


def visual_attention(response_q, visual_k):
    scores = response_q @ visual_k.transpose(-1, -2)
    return (scores.float() / response_q.size(-1) ** 0.5).softmax(-1).mean((0, 1))


def _capture_slice(query, key):
    img_mask, resp_mask, cu = _CTX["image_mask_packed"], _CTX["resp_mask_packed"], _CTX["cu_seqlens"]
    if img_mask is None or resp_mask is None or cu is None:
        return
    q, k = query[0], key[0]
    outs = []
    for s in range(len(cu) - 1):
        lo, hi = int(cu[s]), int(cu[s + 1])
        seq_img, seq_resp = img_mask[lo:hi], resp_mask[lo:hi]
        if not seq_resp.any() or not seq_img.any():
            outs.append(None)
            continue
        q_resp = q[:, lo:hi, :][:, seq_resp, :]
        k_img = k[:, lo:hi, :][:, seq_img, :]
        outs.append(visual_attention(q_resp, k_img))
    _CTX["captured"] = outs


def install(model):
    lm = model.model if hasattr(model, "model") else model
    layers = None
    for attr in ("language_model", "model"):
        sub = getattr(lm, attr, None)
        if sub is not None and hasattr(sub, "layers"):
            layers = sub.layers
            break
    if layers is None and hasattr(lm, "layers"):
        layers = lm.layers
    assert layers is not None, "could not locate the decoder layers"

    def hook(mod, inputs, kwargs, output):
        if not _CTX["enabled"]:
            return
        hs = kwargs.get("hidden_states", inputs[0] if inputs else None)
        pe = kwargs.get("position_embeddings", None)
        if hs is None or pe is None:
            raise RuntimeError("GRAD capture requires hidden_states and position_embeddings")
        cos, sin = pe
        q, k = _project_qk(mod, hs, cos, sin)
        _capture_slice(q, k)

    layers[-1].self_attn.register_forward_hook(hook, with_kwargs=True)
    return len(layers) - 1
