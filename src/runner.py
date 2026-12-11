r"""Model loading, chain-of-thought generation, answer extraction and teacher-forced scoring.

Shared by every experiment. Generation is greedy in every condition, so each run is deterministic
and its comparison to the sighted run is exact. Answers are read from the generated text with one
regular expression (the last "Answer: X"); if the model never states a letter, a short forced
continuation after "\nAnswer:" is decoded and the letter it commits to is used instead.

Environment variables read here:
    MAX_IMAGE_SIDE   longest image side in pixels before preprocessing (default 768; the paper uses
                     384 for LLaVA-OneVision-7B, whose any-resolution tiling otherwise runs out of
                     memory with eager attention)
    QUANT_4BIT=1     load the language model in 4-bit NF4 with bfloat16 compute (vision tower,
                     projector and output head stay in bfloat16). Used for InternVL3-14B and
                     Qwen2.5-VL-32B so that they fit on one 32 GB GPU.
    GPU_MEM_CAP_GB   optional hard cap on this process's GPU memory (useful on shared GPUs)
"""
import re
import numpy as np
import torch

LETTERS = "ABCD"
# match "Answer: X", "Final answer: X", "the answer is X"
ANSWER_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is)?\s*[:\-]?\s*\(?\s*([A-H])\b", re.I)
# anti-degeneration for greedy decoding (kills repetition loops / language-switching)
GEN_KWARGS = {"no_repeat_ngram_size": 3}
FORCE_STR = "\nAnswer:"
TEXT_KEYS = ("input_ids", "attention_mask")
SEQ_ALIGNED = ("token_type_ids", "mm_token_type_ids")


def vision_kwargs(inputs, seq_len=None):
    """Every processor output except the text ids and mask, for passes that rebuild input_ids.
    Families need more than pixel_values: Qwen needs image_grid_thw, LLaVA-OneVision image_sizes,
    Idefics2 pixel_attention_mask (its crops are padded), Gemma3 token_type_ids (which make the
    image block attend bidirectionally). Dropping any of them silently changes the visual features.
    Sequence-aligned entries are zero-padded to seq_len when the caller extends the prompt."""
    kw = {}
    for k, v in inputs.items():
        if k in TEXT_KEYS:
            continue
        if k in SEQ_ALIGNED and seq_len is not None and v.shape[-1] < seq_len:
            v = torch.nn.functional.pad(v, (0, seq_len - v.shape[-1]))
        kw[k] = v
    return kw


@torch.no_grad()
def generate_and_extract(model, processor, inputs, max_new=768, logits_processor=None):
    """Generate CoT (greedy, anti-degeneration), extract the answer letter. If the model
    never states 'Answer: X', force-decode a '\\nAnswer:' continuation and read the letter
    it commits to. Guarantees a parseable letter for essentially every sample (handles
    weak instruction-followers e.g. LLaVA on yes/no, and verbose non-committers).
    Returns full_ids (incl. any forced continuation), ans_pos, letter, text, flags."""
    tok = processor.tokenizer
    extra = {"logits_processor": logits_processor} if logits_processor is not None else {}
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, **GEN_KWARGS, **extra)
    full_ids = out[0]
    prompt_len = inputs["input_ids"].shape[1]
    text = tok.decode(full_ids[prompt_len:], skip_special_tokens=True)
    truncated = int(full_ids.shape[0] - prompt_len) >= max_new
    ans_pos, letter = find_answer_letter_pos(tok, full_ids, prompt_len)
    forced = False
    if letter is None:
        force_ids = tok(FORCE_STR, return_tensors="pt",
                        add_special_tokens=False)["input_ids"].to(full_ids.device)
        cat = torch.cat([full_ids.unsqueeze(0), force_ids], dim=1)
        extra = vision_kwargs(inputs, cat.shape[1])
        out2 = model.generate(input_ids=cat, attention_mask=torch.ones_like(cat),
                              **extra, max_new_tokens=4, do_sample=False, **GEN_KWARGS)
        full_ids = out2[0]
        ans_pos, letter = find_answer_letter_pos(tok, full_ids, prompt_len)
        forced = True
    return {"full_ids": full_ids, "ans_pos": ans_pos, "letter": letter, "text": text,
            "forced": forced, "truncated": truncated, "prompt_len": prompt_len}

COT_INSTRUCTION = (
    "First describe the parts of the image that are relevant to the question, "
    "then reason step by step about each option, and only at the very end state "
    "your final answer in the form 'Answer: X' where X is the option letter."
)


def load_llava(model_id="llava-hf/llava-1.5-7b-hf", device="cuda:0"):
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float16, attn_implementation="eager").to(device).eval()
    image_token_id = model.config.image_token_index
    return model, processor, image_token_id


def _cap_gpu_memory(device):
    """Hard per-process cap (GPU_MEM_CAP_GB) on the caching allocator, set before any weights load:
    an allocation past the cap raises out-of-memory instead of growing into a shared GPU."""
    cap = _os.environ.get("GPU_MEM_CAP_GB")
    if cap and torch.cuda.is_available() and str(device).startswith("cuda"):
        dev = torch.device(device)
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 1024 ** 3 / total), dev)


def load_model(model_id, device="cuda:0"):
    """Family-dispatching loader. Returns (model, processor, image_token_id)."""
    from transformers import AutoProcessor
    _cap_gpu_memory(device)
    lid = model_id.lower()
    if "qwen3-vl" in lid or "qwen2.5-vl" in lid or "qwen2-vl" in lid:
        if "qwen3-vl" in lid:
            from transformers import Qwen3VLForConditionalGeneration as Cls
        elif "qwen2.5-vl" in lid:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        else:
            from transformers import Qwen2VLForConditionalGeneration as Cls
        # cap vision tokens so eager attention stays cheap (28x28 px per patch,
        # 2x2 patch merge => max_pixels 1280*28*28 ~ 320 merged vision tokens)
        processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        if _os.environ.get("QUANT_4BIT"):
            # 4-bit NF4 weights for the language model (bf16 compute), vision tower kept in bf16;
            # needed to fit a 32B checkpoint on one 32 GB GPU with eager attention
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_skip_modules=["visual", "lm_head"])
            model = Cls.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="eager",
                                        quantization_config=q, device_map={"": device}).eval()
            return model, processor, model.config.image_token_id
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_id
    # --- third families: InternVL (InternViT + Qwen2 LM) and Gemma 3 (independent LM) ---
    if "internvl" in lid:
        from transformers import InternVLForConditionalGeneration as Cls
        processor = AutoProcessor.from_pretrained(model_id)
        # bound dynamic tiling (default max_patches=12 -> ~3300 vision tokens) so eager
        # attention stays tractable for the teacher-forced maps
        if hasattr(processor, "image_processor"):
            processor.image_processor.max_patches = 6
        if _os.environ.get("QUANT_4BIT"):
            # same recipe as the Qwen branch: NF4 language model, vision tower/projector/head in bf16
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
            model = Cls.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="eager",
                                        quantization_config=q, device_map={"": device}).eval()
            return model, processor, model.config.image_token_id
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_id
    if "gemma-3" in lid or "gemma3" in lid:
        from transformers import Gemma3ForConditionalGeneration as Cls
        processor = AutoProcessor.from_pretrained(model_id)
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_index

    # --- extra LM-backbone families (break the "is this just a Qwen LM?" objection) ---
    if "phi-3.5-vision" in lid or "phi-3-vision" in lid:      # Phi LM + CLIP
        from transformers import AutoModelForCausalLM
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, num_crops=4)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, trust_remote_code=True,
            _attn_implementation="eager").to(device).eval()
        itk = getattr(model.config, "image_token_index",
                      getattr(model.config, "image_token_id", None))
        return model, processor, itk
    if "pixtral" in lid:                                       # Mistral LM + Pixtral ViT
        from transformers import LlavaForConditionalGeneration as Cls
        processor = AutoProcessor.from_pretrained(model_id)
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_index
    if "idefics2" in lid:                                      # Mistral LM + SigLIP
        from transformers import Idefics2ForConditionalGeneration as Cls
        processor = AutoProcessor.from_pretrained(model_id)
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_id
    if "granite-vision" in lid:                                # IBM Granite LM + SigLIP (LlavaNext-style)
        from transformers import LlavaNextForConditionalGeneration as Cls
        processor = AutoProcessor.from_pretrained(model_id)
        model = Cls.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        return model, processor, model.config.image_token_index
    if "llama-3.2" in lid and "vision" in lid:                 # CROSS-ATTENTION fusion (Mllama)
        from transformers import MllamaForConditionalGeneration as Cls   # NOTE: image enters via
        processor = AutoProcessor.from_pretrained(model_id)              # cross-attn, NOT as image
        model = Cls.from_pretrained(                                     # tokens in self-attn =>
            model_id, dtype=torch.bfloat16,                              # our knockout may not
            attn_implementation="eager").to(device).eval()               # target the right pathway
        return model, processor, model.config.image_token_index

    mdtype = torch.float16
    if "onevision" in lid:
        from transformers import LlavaOnevisionForConditionalGeneration as Cls
        mdtype = torch.bfloat16  # Qwen2 text backbone overflows in fp16
    elif "v1.6" in lid or "next" in lid:
        from transformers import LlavaNextForConditionalGeneration as Cls
    elif "llava" in lid:
        return load_llava(model_id, device)
    else:
        raise ValueError(f"unknown model family: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = Cls.from_pretrained(
        model_id, dtype=mdtype, attn_implementation="eager").to(device).eval()
    return model, processor, model.config.image_token_index


import os as _os
MAX_IMAGE_SIDE = int(_os.environ.get("MAX_IMAGE_SIDE", "768"))  # env-overridable for anyres OOM


def build_inputs(processor, image, question, device, dtype=torch.float16,
                 instruction=COT_INSTRUCTION):
    """`instruction` is appended after the question. Defaults to the multiple-choice CoT
    instruction used by every VQA experiment. Tasks with a different commitment format
    (e.g. captioning) must pass their own; pass None to append nothing."""
    image = image.convert("RGB")
    if max(image.size) > MAX_IMAGE_SIDE:
        s = MAX_IMAGE_SIDE / max(image.size)
        image = image.resize((max(1, int(image.width * s)), max(1, int(image.height * s))))
    text = question if instruction is None else question + "\n" + instruction
    conv = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = inputs.to(device)
    inputs["input_ids"] = inputs["input_ids"].long()
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    return inputs


@torch.no_grad()
def generate_cot(model, inputs, image_token_id, max_new_tokens=320, capture_attn=True,
                 processor=None):
    """Greedy generation with anti-degeneration. Returns dict with full ids (incl. any forced
    '\\nAnswer:' continuation), prompt length, vision key positions, ans_pos, letter, and
    (optionally) per-(layer, step) attention mass on vision."""
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, **GEN_KWARGS,
        output_attentions=capture_attn, return_dict_in_generate=True)
    full_ids = out.sequences[0]
    prompt_len = inputs["input_ids"].shape[1]
    vis_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]

    vis_mass = None
    if capture_attn:
        # out.attentions: tuple over steps; step 0 covers whole prompt (q_len=prompt),
        # later steps have q_len=1. Mass = mean over heads of attention onto vision keys.
        n_layers = len(out.attentions[0])
        steps = len(out.attentions)
        vis_mass = np.zeros((n_layers, steps), dtype=np.float32)
        vp = vis_pos.to(full_ids.device)
        for t, layers_att in enumerate(out.attentions):
            for l, A in enumerate(layers_att):
                row = A[0].mean(0)[-1]  # last query row of this step
                vis_mass[l, t] = row[vp].sum().item()

    text = ans_pos = letter = forced = None
    truncated = int(full_ids.shape[0] - prompt_len) >= max_new_tokens
    if processor is not None:
        tok = processor.tokenizer
        text = tok.decode(full_ids[prompt_len:], skip_special_tokens=True)
        ans_pos, letter = find_answer_letter_pos(tok, full_ids, prompt_len)
        if letter is None:  # force a committed answer letter (same rescue as freerun)
            force_ids = tok(FORCE_STR, return_tensors="pt",
                            add_special_tokens=False)["input_ids"].to(full_ids.device)
            cat = torch.cat([full_ids.unsqueeze(0), force_ids], dim=1)
            extra = vision_kwargs(inputs, cat.shape[1])
            out2 = model.generate(input_ids=cat, attention_mask=torch.ones_like(cat),
                                  **extra, max_new_tokens=4, do_sample=False, **GEN_KWARGS)
            full_ids = out2[0]
            ans_pos, letter = find_answer_letter_pos(tok, full_ids, prompt_len)
            forced = True
    return {
        "full_ids": full_ids,
        "prompt_len": prompt_len,
        "vis_pos": vis_pos,
        "text": text,
        "ans_pos": ans_pos,
        "letter": letter,
        "forced": bool(forced),
        "truncated": truncated,
        "vis_mass": vis_mass,
    }


def find_answer_letter_pos(tokenizer, full_ids, prompt_len):
    """Locate the generated token holding the final-answer letter.
    Returns (abs_pos, letter) or (None, None)."""
    gen_ids = full_ids[prompt_len:].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    matches = list(ANSWER_RE.finditer(text))
    if not matches:
        return None, None
    m = matches[-1]
    letter_char_idx = m.start(1)
    # map char index -> token index via cumulative decode
    cum = ""
    for i in range(len(gen_ids)):
        cum = tokenizer.decode(gen_ids[: i + 1], skip_special_tokens=True)
        if len(cum) > letter_char_idx:
            return prompt_len + i, m.group(1)
    return None, None


def letter_token_ids(tokenizer, reference_token_id, letters=LETTERS):
    """Given the actual letter token used at the answer position, build ids for all
    option letters with the same surface form (e.g. '▁A' -> '▁B'; works for both
    SentencePiece '▁A' and BPE 'ĠA' style tokens)."""
    tok = tokenizer.convert_ids_to_tokens(int(reference_token_id))
    m = re.search(r"[A-H]", tok)
    if m is None:
        return {}
    ref_letter = m.group(0)
    ids = {}
    for L in letters:
        cand = tok.replace(ref_letter, L, 1)
        tid = tokenizer.convert_tokens_to_ids(cand)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
            ids[L] = tid
    return ids


@torch.no_grad()
def score_with_knockout(model, ko, inputs, full_ids, ans_pos, layers, q_start, q_end,
                        vis_pos, letter_ids):
    """One teacher-forced forward with knockout; returns log-probs over the four
    letter tokens at the answer position and the restricted argmax letter."""
    ids = full_ids[:ans_pos].unsqueeze(0)
    attn_mask = torch.ones_like(ids)
    kwargs = dict(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    kwargs.update(vision_kwargs(inputs, ids.shape[1]))
    if layers:  # empty layers = clean baseline forward
        with ko.applied(layers, q_start, q_end, vis_pos):
            logits = model(**kwargs).logits[0, -1]
    else:
        logits = model(**kwargs).logits[0, -1]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    lp = {L: logprobs[tid].item() for L, tid in letter_ids.items()}
    pred = max(lp, key=lp.get)
    return lp, pred
