"""Phase-resolved attention knockout: the intervention behind every experiment in the paper.

A custom eager attention function ("eager_ko") is registered with the transformers
AttentionInterface and installed on the text decoder only (never on the vision tower). Decoder
self-attention modules then accept per-module state that edits attention for chosen query rows:

    _ko     knockout. Attention logits from query rows [q_start, q_end) (absolute sequence
            positions) to the image-token keys are set to the dtype minimum before the softmax, so
            those rows renormalize over the remaining (text) keys. Generation-blinding sets
            q_start to the first generated position; prompt-blinding sets it to the first text
            token after the image, so the question tokens cannot read the image either.
    _sched  delayed blinding. On decode steps, a keep(step) schedule decides whether the image is
            visible at that step (used to keep image access for the first T steps only).
    _vz     value-zero control. After the softmax the image keys get zero weight WITHOUT
            renormalization: image content is removed but no attention mass moves to the text.
    _mv     mean-value control. The image values are replaced by their mean, attention unchanged:
            patch-specific content is removed, the average contribution is kept.
    _swap   image swap control. The image keys and values seen by the generated tokens are those of
            a different image with the same token layout: on-manifold attention, wrong content.

Modules without any of these attributes behave exactly like the library's eager attention.
KnockoutController finds the decoder, switches it to eager_ko and sets/clears the state.
Works for every decoder family used in the paper (Qwen2.5-VL, InternVL3, Idefics2/Mistral,
LLaVA-OneVision/Qwen2, Gemma3).
"""
import contextlib
import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

KO_IMPL = "eager_ko"


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def eager_ko_attention(module, query, key, value, attention_mask, scaling=None,
                       dropout: float = 0.0, **kwargs):
    n_rep = getattr(module, "num_key_value_groups", 1)
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)

    attn_weights = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        attn_weights = attn_weights * scaling
    if attention_mask is not None:
        am = attention_mask[:, :, :, : key.shape[-2]]
        attn_weights = attn_weights + am

    if attention_mask is None and query.shape[-2] > 1:
        # defensive causal fallback: must never run bidirectional over the prompt
        q_len, kv_len = query.shape[-2], key.shape[-2]
        pos_q = torch.arange(kv_len - q_len, kv_len, device=query.device)
        pos_k = torch.arange(kv_len, device=query.device)
        future = pos_k[None, :] > pos_q[:, None]
        attn_weights = attn_weights.masked_fill(future, torch.finfo(attn_weights.dtype).min)

    # knockout: logits from query rows [q_start, q_end) (absolute positions) to the image keys are set
    # to the dtype minimum, so after the softmax those rows renormalize over the remaining text keys.
    # Each query row is mapped from absolute position to its row in this call: during a decode step
    # there is one query row and `past` cached positions. _ko may also be a list of such dicts.
    ko = getattr(module, "_ko", None)
    if ko is not None:
        q_len, kv_len = query.shape[-2], key.shape[-2]
        past = kv_len - q_len  # queries are the last q_len absolute positions
        for k in (ko if isinstance(ko, (list, tuple)) else [ko]):
            rs = max(k["q_start"] - past, 0)
            re_ = min(max(k["q_end"] - past, 0), q_len)
            if re_ > rs:
                kp = k["key_pos"]
                kp = kp[kp < kv_len]
                if len(kp):
                    attn_weights[:, :, rs:re_, kp] = torch.finfo(attn_weights.dtype).min

    # image swap (path-specific control): query rows at absolute positions >= q_start see the image keys
    # and values of a DIFFERENT image (same token layout, so same positions). Attention statistics stay
    # on-manifold; only the content behind the image keys changes. The substitution happens inside the
    # normal full-shape computation, so swapping in a sample's own image is bit-identical to no swap.
    swap = getattr(module, "_swap", None)
    swap_split = None
    if swap is not None:
        q_len, kv_len = query.shape[-2], key.shape[-2]
        rs = max(swap["q_start"] - (kv_len - q_len), 0)
        if rs < q_len:
            kp = swap["key_pos"]
            key_s, value_s = key.clone(), value.clone()
            key_s[:, :, kp] = _repeat_kv(swap["k"].to(key.dtype), n_rep)
            value_s[:, :, kp] = _repeat_kv(swap["v"].to(value.dtype), n_rep)
            if rs == 0:          # every query row is a generation row (decode steps)
                attn_weights = torch.matmul(query, key_s.transpose(2, 3))
                if scaling is not None:
                    attn_weights = attn_weights * scaling
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask[:, :, :, : key.shape[-2]]
                value = value_s
            else:                # mixed prefill (forced re-encode): only rows >= rs are swapped
                aw_s = torch.matmul(query, key_s.transpose(2, 3))
                if scaling is not None:
                    aw_s = aw_s * scaling
                if attention_mask is not None:
                    aw_s = aw_s + attention_mask[:, :, :, : key.shape[-2]]
                attn_weights = torch.cat([attn_weights[:, :, :rs], aw_s[:, :, rs:]], dim=2)
                swap_split = (rs, value_s)

    # delayed blinding (scheduled knockout): on decode steps (q_len==1) for which keep(step) is False,
    # the image keys are knocked out, so the model reads the image only on the kept steps. Runs inside generate()
    # (positions handled by generate, so this works for M-RoPE models too). module._sched holds
    # {"keep": callable(step)->bool, "counter": [int], "first_layer": bool, "key_pos": tensor}.
    sched = getattr(module, "_sched", None)
    if sched is not None:
        q_len, kv_len = query.shape[-2], key.shape[-2]
        if q_len == 1:
            if sched["first_layer"]:
                sched["counter"][0] += 1
            step = sched["counter"][0]
            keep = sched["keep"](step)
            if sched["first_layer"] and keep:
                sched["attends"][0] += 1
            if not keep:
                kp = sched["key_pos"].to(attn_weights.device)
                kp = kp[kp < kv_len]
                attn_weights[:, :, :, kp] = torch.finfo(attn_weights.dtype).min

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if dropout > 0.0 and module.training:
        attn_weights = F.dropout(attn_weights, p=dropout)

    # value-zero (path-specific control): after the softmax, rows >= q_start give the image keys zero
    # weight WITHOUT renormalizing, so image content is removed but no attention mass moves to text.
    vz = getattr(module, "_vz", None)
    if vz is not None:
        q_len, kv_len = query.shape[-2], key.shape[-2]
        rs = max(vz["q_start"] - (kv_len - q_len), 0)
        if rs < q_len:
            attn_weights = attn_weights.clone()
            attn_weights[:, :, rs:, vz["key_pos"]] = 0

    out = torch.matmul(attn_weights, value)
    if swap_split is not None:
        rs, value_s = swap_split
        out = torch.cat([out[:, :, :rs], torch.matmul(attn_weights, value_s)[:, :, rs:]], dim=2)
    # mean-value (path-specific control): rows >= q_start read the mean image value at every image
    # position, attention unchanged: patch-specific content removed, average contribution kept
    mv = getattr(module, "_mv", None)
    if mv is not None:
        q_len, kv_len = query.shape[-2], key.shape[-2]
        rs = max(mv["q_start"] - (kv_len - q_len), 0)
        if rs < q_len:
            kp = mv["key_pos"]
            value_m = value.clone()
            value_m[:, :, kp] = value[:, :, kp].mean(dim=2, keepdim=True).expand_as(value[:, :, kp])
            out_m = torch.matmul(attn_weights, value_m)
            out = out_m if rs == 0 else torch.cat([out[:, :, :rs], out_m[:, :, rs:]], dim=2)
    out = out.transpose(1, 2).contiguous()
    return out, attn_weights


AttentionInterface.register(KO_IMPL, eager_ko_attention)
# Reuse eager's mask creation so the model materializes the same 4D float causal
# mask it would for eager (a custom impl otherwise gets attention_mask=None).
AttentionMaskInterface.register(KO_IMPL, ALL_MASK_ATTENTION_FUNCTIONS["eager"])


def _find_language_model(model):
    # known nestings first (Idefics2 puts the Mistral decoder at model.model.text_model)
    for path in ("model.language_model", "language_model", "model.text_model", "text_model",
                 "model.model.text_model", "model.model", "model"):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers"):
            return obj
    # generic fallback: walk submodules for a decoder-like .layers stack. MUST skip vision towers
    # (they also expose .layers/self_attn) or we would knock out the wrong attention entirely.
    import torch.nn as _nn
    best = None
    for name, sub in model.named_modules():
        if any(v in name.lower() for v in ("vision", "visual", "image_encoder", "vit", "siglip", "clip")):
            continue
        lyrs = getattr(sub, "layers", None)
        if isinstance(lyrs, _nn.ModuleList) and len(lyrs) > 0 and hasattr(lyrs[0], "self_attn"):
            if best is None or len(lyrs) > len(best.layers):   # the text decoder is the deep stack
                best = sub
    if best is not None:
        return best
    raise AttributeError("could not locate decoder with .layers")


class KnockoutController:
    """Enables eager_ko on the text decoder and manages per-layer knockout state."""

    def __init__(self, model):
        self.lm = _find_language_model(model)
        self.lm.config._attn_implementation = KO_IMPL
        self.attn_modules = [layer.self_attn for layer in self.lm.layers]
        self.n_layers = len(self.attn_modules)

    def set(self, layers, q_start: int, q_end: int, key_pos: torch.Tensor):
        self.clear()
        for li in layers:
            self.attn_modules[li]._ko = {
                "q_start": int(q_start), "q_end": int(q_end), "key_pos": key_pos,
            }

    def clear(self):
        for m in self.attn_modules:
            for attr in ("_ko", "_vz", "_mv", "_swap"):
                if hasattr(m, attr):
                    delattr(m, attr)

    def set_value_zero(self, q_start, key_pos):
        self.clear()
        for m in self.attn_modules:
            m._vz = {"q_start": int(q_start), "key_pos": key_pos}

    def set_mean_value(self, q_start, key_pos):
        self.clear()
        for m in self.attn_modules:
            m._mv = {"q_start": int(q_start), "key_pos": key_pos}

    def set_swap(self, q_start, key_pos, donor_kv):
        """donor_kv[i] = (keys, values) at the image positions for decoder layer i, kv-head layout."""
        self.clear()
        for m, (k, v) in zip(self.attn_modules, donor_kv):
            m._swap = {"q_start": int(q_start), "key_pos": key_pos, "k": k, "v": v}

    @contextlib.contextmanager
    def applied(self, layers, q_start, q_end, key_pos):
        self.set(layers, q_start, q_end, key_pos)
        try:
            yield
        finally:
            self.clear()

    def set_schedule(self, keep_fn, key_pos):
        """Install a per-decode-step keep/skip schedule for sparse visual attention."""
        self.clear_schedule()
        counter = [0]; attends = [0]
        self.sched_counter = counter   # total decode steps
        self.sched_attends = attends   # steps that attended to the image
        for i, m in enumerate(self.attn_modules):
            m._sched = {"keep": keep_fn, "counter": counter, "attends": attends,
                        "first_layer": (i == 0), "key_pos": key_pos}

    def clear_schedule(self):
        for m in self.attn_modules:
            if hasattr(m, "_sched"):
                del m._sched

    @contextlib.contextmanager
    def scheduled(self, keep_fn, key_pos):
        self.set_schedule(keep_fn, key_pos)
        try:
            yield
        finally:
            self.clear_schedule()
