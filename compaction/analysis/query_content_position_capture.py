"""Capture actual normalized Q and actual RoPE phases without intervening in forward.

Only Qwen3, batch size one, unpadded DynamicCache and static RoPE frequencies are
supported by this pilot. Tensor results stay in memory and are never serialized.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from compaction.analysis.query_content_position_control import finite, tensor_hash


@dataclass
class QueryCapture:
    pre_rope: torch.Tensor       # [attention heads, selected tokens, head dim], CPU
    native_post_rope: torch.Tensor
    cos: torch.Tensor           # [selected tokens, head dim], CPU
    sin: torch.Tensor
    position_ids: torch.Tensor
    token_indices: torch.Tensor # indices relative to this forward's input_ids


def capture_queries(model, input_ids, layers, token_indices, *, full_cache=None,
                    chunk_size=1024):
    """Return captures and the newly constructed cache; never mutate full_cache.

    Hooks attach to q_norm's OUTPUT, so they see the tensor actually used by
    attention rather than a second projection. Native post-Q uses the model's
    own rotary function and is retained as a reconstruction reference.
    """
    from transformers.cache_utils import DynamicCache
    from models.cache import clone_dynamic_cache
    from models.generate import chunked_prefill
    from models.qwen3.modeling_qwen3 import Qwen3Attention, apply_rotary_pos_emb

    base = model.model
    if model.training:
        raise ValueError("query capture requires model.eval()")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("query capture requires a nonempty unpadded batch of size one")
    if chunk_size <= 0 or not layers or len(set(layers)) != len(layers):
        raise ValueError("invalid chunk size or layers")
    for layer in layers:
        if not isinstance(base.layers[layer].self_attn, Qwen3Attention):
            raise ValueError("this pilot requires the repository Qwen3 attention")
        if base.layers[layer].self_attn.sliding_window is not None:
            raise ValueError("sliding-window layers are outside this pilot")
    if "dynamic" in str(base.rotary_emb.rope_type):
        raise ValueError("dynamic RoPE frequencies would confound position swapping")
    selected = torch.as_tensor(token_indices, dtype=torch.long, device="cpu")
    if selected.ndim != 1 or not len(selected) or bool((selected[1:] <= selected[:-1]).any()):
        raise ValueError("capture token indices must be nonempty, sorted and unique")
    if int(selected[0]) < 0 or int(selected[-1]) >= input_ids.shape[1]:
        raise ValueError("capture token index outside input")
    if full_cache is not None and not isinstance(full_cache, DynamicCache):
        raise TypeError("capture requires an uncompressed DynamicCache")
    cache = clone_dynamic_cache(full_cache) if full_cache is not None else DynamicCache(config=model.config)
    start_position = cache.get_seq_length()
    rope_hash = tensor_hash(base.rotary_emb.inv_freq)
    captured = {layer: [] for layer in layers}
    current = {}
    hooks = []

    def rotary_hook(module, args, kwargs, output):
        positions = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        if positions is None or positions.shape[0] != 1:
            raise RuntimeError("cannot capture actual RoPE position ids")
        current["positions"] = positions[0]

    def attention_pre(layer):
        def hook(module, args, kwargs):
            phases = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            cache_positions = kwargs.get("cache_position")
            if phases is None or cache_positions is None:
                raise RuntimeError("missing native phases or cache positions")
            local_input_indices = cache_positions.detach().cpu() - start_position
            if not torch.equal(current["positions"].detach().cpu(), cache_positions.detach().cpu()):
                raise RuntimeError("unexpected padding/position offset in DynamicCache forward")
            # selected is small, and each token belongs to exactly one chunk.
            mask = (selected >= int(local_input_indices[0])) & (selected <= int(local_input_indices[-1]))
            token_ids = selected[mask]
            current[layer] = (phases, token_ids - int(local_input_indices[0]), token_ids,
                              current["positions"])
        return hook

    def normalized_query_hook(layer):
        def hook(module, args, output):
            (cos, sin), local, tokens, positions = current[layer]
            if not len(local):
                return
            if output.dtype != torch.bfloat16 or cos.dtype != output.dtype or sin.dtype != output.dtype:
                raise ValueError("formal capture requires BF16 Q and phases")
            q = output.transpose(1, 2)
            # Reference from the same native rotary function used in Qwen3Attention.
            post, _ = apply_rotary_pos_emb(q, q, cos, sin)
            ix = local.to(q.device)
            captured[layer].append(QueryCapture(
                finite(q[0].index_select(1, ix), "native pre-Q").detach().cpu(),
                finite(post[0].index_select(1, ix), "native post-Q").detach().cpu(),
                cos[0].index_select(0, ix).detach().cpu(),
                sin[0].index_select(0, ix).detach().cpu(),
                positions.index_select(0, ix).detach().cpu(), tokens.clone()))
        return hook

    try:
        hooks.append(base.rotary_emb.register_forward_hook(rotary_hook, with_kwargs=True))
        for layer in layers:
            attention = base.layers[layer].self_attn
            hooks.append(attention.register_forward_pre_hook(attention_pre(layer), with_kwargs=True))
            hooks.append(attention.q_norm.register_forward_hook(normalized_query_hook(layer)))
        with torch.inference_mode():
            # Passing an initialized (possibly empty) cache is necessary because the
            # repository chunked_prefill does not replace a None cache between chunks.
            chunked_prefill(base, input_ids, past_key_values=cache, chunk_size=chunk_size)
    finally:
        for hook in hooks:
            hook.remove()
    if tensor_hash(base.rotary_emb.inv_freq) != rope_hash:
        raise RuntimeError("RoPE frequency state changed during capture")
    if cache.get_seq_length() != start_position + input_ids.shape[1]:
        raise RuntimeError("chunked prefill cache length mismatch")
    result = {}
    for layer, chunks in captured.items():
        if not chunks:
            raise RuntimeError(f"no queries captured at layer {layer}")
        result[layer] = QueryCapture(
            torch.cat([c.pre_rope for c in chunks], dim=1),
            torch.cat([c.native_post_rope for c in chunks], dim=1),
            torch.cat([c.cos for c in chunks]), torch.cat([c.sin for c in chunks]),
            torch.cat([c.position_ids for c in chunks]), torch.cat([c.token_indices for c in chunks]))
        if not torch.equal(result[layer].token_indices, selected):
            raise RuntimeError("capture lost, duplicated or reordered selected tokens")
    return result, cache
