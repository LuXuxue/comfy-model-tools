"""INT8 + ConvRot quantizer for comfy-kitchen — auto layer detection (no per-model recipe).

Quantizes the per-token block linears (attention + FFN), passes everything else through.
Default: fp32 upcast, block-Hadamard rotation at the best power-of-4 groupsize, per-channel
scale, embedded `<layer>.comfy_quant` config. Packed 3/4/5/6-bit and FP4 variants are
available via --w3a8/--w4a8/--w5a8/--w6a8/--w4a4/--nvfp4.

    python quant_int8_convrot.py SRC [DST.safetensors] [--dry-run] [options]

SRC: .safetensors (lazy) or torch pickle .pth/.pt/.ckpt (safe weights_only load, held in RAM).
DST: defaults to SRC with dtype token replaced by the format tag (or the tag appended).
Auto-detect can't see token count M (small-M/windowed/audio layers get quantized anyway — size
win, maybe not speed) or loader quirks (manual_cast/key-remap -> loads but outputs garbage).
Run --dry-run on an unfamiliar arch and use --min-gemm / --exclude as needed.
"""
# ruff: noqa: T201  (print() is this CLI's output)
import argparse
import dataclasses
import json
import os
import re
import time
import collections
import torch
from safetensors import safe_open
from safetensors.torch import save_file
try:
    from comfy_kitchen.tensor.int8 import _build_hadamard, _rotate_weight
except ImportError:
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

VALID_GS  = (256, 64, 16)                       # convrot Hadamard sizes; power-of-4, prefer largest
CLIP_GRID = torch.linspace(0.55, 1.0, 80)
FP8 = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))

# NVFP4 (OCP FP4-E2M1): 16-column fp8-e4m3 block scale + one fp32 scale per tensor.
NVFP4_BLOCK = 16
NVFP4_F4_MAX = 6.0                              # E2M1 largest magnitude
NVFP4_F8_MAX = 448.0                            # e4m3 largest finite
NVFP4_F8_MAX_CODE = 0x7E                        # 0x7F is NaN
NVFP4_OFFSETS = tuple(range(-2, 8))             # fp8 codes around amax/6 used by --scale-search

def best_gs(k):
    return next((g for g in VALID_GS if k % g == 0), None)

# Token-embedding lookup tables -> per-row int8 (+rotation). Match real token tables
# (embed_tokens / embed_tokens_per_layer / wte / ...), not an `*.embedding_projection`.
EMBED_SEG = re.compile(r"^(embed_tokens(_per_layer)?|token_embedding|word_embeddings|tok_embeddings|wte|shared)$")

def is_token_embedding(key, shape):
    if len(shape) != 2:
        return False
    n, k = shape
    if n < 4096 or n <= k:            # vocab-sized table (rows >> cols)
        return False
    return any(EMBED_SEG.match(s) for s in key.split("."))

# safe_open-compatible reader for torch pickle checkpoints (weights_only=True -> safe load, no code
# execution; whole file into RAM since pickle has no lazy access).
_DTYPE_CODE = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32",
               torch.float64: "F64", torch.int8: "I8", torch.uint8: "U8",
               getattr(torch, "float8_e4m3fn", None): "F8_E4M3",
               getattr(torch, "float8_e5m2", None): "F8_E5M2"}

class _TorchSlice:                                  # mimics safetensors get_slice()
    def __init__(self, t): self._t = t
    def get_shape(self): return list(self._t.shape)
    def get_dtype(self): return _DTYPE_CODE.get(self._t.dtype, str(self._t.dtype))

class _TorchReader:
    def __init__(self, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        sd = self._find_state_dict(obj)
        if sd is None:
            raise ValueError(f"no tensor state-dict found in {path}")
        self._sd = sd
    @staticmethod
    def _find_state_dict(obj):
        if isinstance(obj, dict):
            tensors = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
            if tensors:
                return tensors                       # this level holds the weights
            for key in ("state_dict", "model_state_dict", "model", "module", "net", "ema", "params"):
                if isinstance(obj.get(key), dict):
                    found = _TorchReader._find_state_dict(obj[key])
                    if found:
                        return found
        return None
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def metadata(self): return {}
    def keys(self): return list(self._sd.keys())
    def get_slice(self, k): return _TorchSlice(self._sd[k])
    def get_tensor(self, k): return self._sd[k]

def open_model(path):
    """safe_open for .safetensors; safe (weights_only) torch.load for .pth/.pt/.ckpt/.bin."""
    if path.lower().endswith(".safetensors"):
        return safe_open(path, framework="pt", device="cpu")
    return _TorchReader(path)

# Packed formats store K*bits/8 instead of K, so ComfyUI's shape-based arch detection
# (comfy/model_detection.py) can fail to match before loading. Keep these names on int8:
# context_dim (<block>.attn2.to_k), adm_in_channels (label_emb / class_embedding), and
# input/output channels (embedder, img_in, conv_in, conditioning projections, timestep embed).
DETECT_SENSITIVE = re.compile(
    r"attn2\.to_k$"
    r"|(?:^|[._])label_emb(?:\.|$)"
    r"|class_embedding|add_embedding"
    r"|x_embedder|img_in|input_proj|conv_in|latent_in"
    r"|condition_proj|cond_in|cond_seq_linear"
    r"|to_global_embed|to_timestep_embed|time_embedder"
    r"|input_embedder|vision_in")

# Detection = quantize every eligible 2-D block linear, minus a name denylist (no projection
# allowlist: every arch invents new names). The rule is M: per-token GEMMs average their error
# down; per-sample conditioning vectors (M=1-4) do not, so leave scale_shift, rope/pos_embed,
# input embedders, gate/router logits, timestep MLPs, heads, adaLN modulation (Anima/SDXL),
# text-side adapters (txtfusion/refiner_blocks) and VLM vision towers in bf16. Bare `modulation`
# (SD3/Flux) is deliberately not listed — pass --exclude modulation if wanted. 1-D norms are
# dropped by not-2d already. `embedder` keeps `*_embeddings_connector` in; bare `gate` stays.
EXCLUDE_SEG = re.compile(
    r"scale_shift|rope|rotary|rel_pos|pos_?embed|embedder|"
    r"gate_logits|router|routing|logit|temperature|"
    r"(?:^|_)time|temb|t_emb|guidance|register|refiner_blocks|txtfusion|adapter|"
    r"(?:^|_)(?:final|head|proj_out|out_layer)(?:_|$)|"
    r"(?i:adaln_modulation)|emb_layers|label_emb|mtp|visual")
# Cross-segment companion to EXCLUDE_SEG: the first transformer/language layer takes the raw
# embedding output, before normalization, so its activation statistics are unlike the rest.
EXCLUDE_KEY = re.compile(r"(?:^|\.)layers\.0(?:\.|$)")

def classify(key, shape):
    """Quantize every eligible 2-D block linear except the name denylist. Returns (bool, reason)."""
    if len(shape) != 2:
        return (False, "not-2d")
    n, k = shape
    if n < 8:
        return (False, "small-N")
    gs = best_gs(k)
    if gs is None:
        return (False, "ineligible-K")
    segs = key.split(".")
    # in a block = an integer segment with named structure after it (blocks.5.attn.q). A trailing
    # integer is a Sequential index on a top-level MLP (tmlp.0, img_emb.proj.1) -> not a block.
    if not any(segs[i].isdigit() for i in range(len(segs) - 1)):
        return (False, "not-in-indexed-block")
    if EXCLUDE_KEY.search(key):
        return (False, "denylist(layers.0)")
    if any(EXCLUDE_SEG.search(s) for s in segs):
        return (False, "denylist(scale_shift/embed/gate/time/head/adaln/adapter)")
    return (True, f"gs{gs}")

# ---------------------------------------------------------------------------
# Quantization (fp32 upcast + block-Hadamard rotation + MSE-optimal per-channel clip)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_convrot(w, gs, mseclip=True, device="cuda"):
    wf = w.to(device, torch.float32)
    h  = _build_hadamard(gs, device=wf.device, dtype=torch.float32)
    wr = _rotate_weight(wf, h, gs)
    absmax = wr.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
    if not mseclip:
        scale = (absmax / 127.0).clamp(min=1e-30)
        q = (wr / scale).round().clamp(-127, 127)
        return q.to(torch.int8), scale.to(torch.float32)
    best_mse = torch.full_like(absmax, float("inf"))
    best_scale = absmax / 127.0
    best_q = None
    for a in CLIP_GRID.tolist():
        scale = (absmax * a / 127.0).clamp(min=1e-30)
        q = (wr / scale).round().clamp(-127, 127)
        mse = ((q * scale - wr) ** 2).mean(dim=1, keepdim=True)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_scale = torch.where(better, scale, best_scale)
        best_q = q.clone() if best_q is None else torch.where(better.expand_as(q), q, best_q)
    return best_q.to(torch.int8), best_scale.to(torch.float32)

@torch.no_grad()
def recon_metrics(qd, scale, w_ref, gs, device="cuda"):
    """Reconstruct (dequant + un-rotate) and return (cosine, relative_error_%)."""
    deq = qd.to(device).float() * scale.to(device)
    h = _build_hadamard(gs, device=device, dtype=torch.float32)
    deq = _rotate_weight(deq, h, gs)
    wf = w_ref.to(device).float()
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), wf.flatten(), dim=0).item()
    relerr = ((deq - wf).norm() / wf.norm().clamp(min=1e-30)).item() * 100.0
    return cos, relerr

def cq_tensor(gs):
    cfg = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": gs}
    return torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)

# ---------------------------------------------------------------------------
# W4A8 fp8 group-scale refinement
#
# fp8-e4m3 s_rel has only 3 mantissa bits (~6% scale error). comfy-kitchen already searches the
# neighbouring code by decoded-level fit, but gates it on 6-bit; do the same here for 4-bit
# (~1% lower weight error, no size cost). Mirrors its eager path without private symbols.
# ---------------------------------------------------------------------------
W4A8_E4M3_MAX = 0x7E
W4A8_ROW_ELEMS = 1 << 22                         # cap fp32 working set per chunk

def _w4a8_grid_levels(codebook, s_rel):
    """int8 value each codebook level decodes to, per group."""
    return (codebook.view(1, 1, -1) * s_rel.float().unsqueeze(-1)).round_().clamp_(-127, 127)

def _w4a8_nearest(grouped, levels, target):
    """Index of the nearest decoded level per element; target = grouped / s_channel."""
    n, groups, gsize = grouped.shape
    last = levels.shape[-1] - 1
    lv = levels.reshape(n * groups, last + 1).contiguous()
    tg = target.reshape(n * groups, gsize).contiguous()
    pos = torch.searchsorted(lv, tg)
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    dlo = tg.sub(torch.gather(lv, 1, lo)).abs_()
    dhi = tg.sub(torch.gather(lv, 1, hi)).abs_()
    return torch.where(dhi < dlo, hi, lo).to(torch.int32).reshape(n, groups, gsize)

@torch.no_grad()
def _w4a8_search_scales(grouped, s_rel, s_channel, codebook):
    """Per group, the fp8 neighbour of s_rel whose decoded levels minimize squared error."""
    target = grouped / s_channel.view(-1, 1, 1)
    raw = s_rel.view(torch.uint8)
    cands = [s_rel.float(),
             (raw - 1).clamp_(min=1).view(torch.float8_e4m3fn).float(),
             (raw + 1).clamp_(max=W4A8_E4M3_MAX).view(torch.float8_e4m3fn).float()]
    def score(c):
        levels = _w4a8_grid_levels(codebook, c)
        idx = _w4a8_nearest(grouped, levels, target)
        err = torch.gather(levels, 2, idx.long()).sub_(target).pow_(2).sum(-1)
        return c, err, idx
    best_scale, best_err, best_idx = score(cands[0])
    for c in cands[1:]:
        c, err, idx = score(c)
        better = err < best_err
        torch.where(better, err, best_err, out=best_err)
        torch.where(better, c, best_scale, out=best_scale)
        torch.where(better.unsqueeze(-1), idx, best_idx, out=best_idx)
    return best_scale.to(s_rel.dtype).contiguous(), best_idx

def _w4a8_pack4(codes):
    """int32 codes [N, K] -> int8 storage, two 4-bit codes per byte (even col in low nibble)."""
    return ((codes[:, 0::2] & 0xF) | ((codes[:, 1::2] & 0xF) << 4)).to(torch.int8).contiguous()

@torch.no_grad()
def refine_w4a8_scales(p, wf, group_size, bits, convrot_groupsize=256):
    """Re-pick fp8 group scales of a W4A8 quantization by grid-aware search.
    Returns (packed-weight, new-params) or None if the layout is not searchable (bits != 4).
    Chunked over rows; 6-bit is already searched by comfy-kitchen."""
    if bits != 4 or p.codebook is None or p.correction is not None:
        return None
    n, k = wf.shape
    h = _build_hadamard(convrot_groupsize, device=wf.device, dtype=torch.bfloat16)
    cb = p.codebook.float()
    s_rel, s_channel = p.scale, p.s_channel
    row = max(1, W4A8_ROW_ELEMS // max(k, 1))
    packed, srels = [], []
    for r0 in range(0, n, row):
        # bf16 rotation + .float() matches rotate_int8_convrot_weight -> grouped_weight exactly
        rot = _rotate_weight(wf[r0:r0 + row].contiguous(), h, convrot_groupsize)
        grouped = rot.float().view(rot.shape[0], k // group_size, group_size)
        sr, codes = _w4a8_search_scales(grouped, s_rel[r0:r0 + row], s_channel[r0:r0 + row], cb)
        packed.append(_w4a8_pack4(codes.view(-1, k).to(torch.int32)))
        srels.append(sr)
        del rot, grouped
    return torch.cat(packed), dataclasses.replace(p, scale=torch.cat(srels))

W4A4_GROUP = 64                                 # int4 MMA K-tile; not configurable

@torch.no_grad()
def quantize_w4a4(w, gs=None, device="cuda"):
    """ConvRot W4A4: rotated int4 weight, fp32 scale per output row, int4 activations (EXPERIMENTAL).
    No linear_dtype key in cfg -> ComfyUI takes the fused int4 branch; add linear_dtype:"int8"
    for int8 activations. Keeps gs per layer, so K not divisible by 256 uses gs64 instead of
    falling back to int8. Returns (tensors, cfg, relerr%, cosine)."""
    from comfy_kitchen.tensor.convrot_w4a4 import (
        dequantize_convrot_w4a4_weight, quantize_convrot_w4a4_weight)
    gs = gs or 256
    wf = w.to(device, torch.float32)
    q, scale = quantize_convrot_w4a4_weight(
        wf, convrot_groupsize=gs, quant_group_size=W4A4_GROUP)
    deq = dequantize_convrot_w4a4_weight(
        q, scale, convrot_groupsize=gs, quant_group_size=W4A4_GROUP)
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), wf.flatten(), dim=0).item()
    relerr = ((deq - wf).norm() / wf.norm().clamp(min=1e-30)).item() * 100.0
    tensors = {"weight": q.cpu(), "weight_scale": scale.cpu()}
    cfg = {"format": "convrot_w4a4", "convrot_groupsize": gs}
    return tensors, cfg, relerr, cos

W_FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}
W_WARN = {3: 20.0, 4: 10.0, 5: 6.0, 6: 4.0}     # ~1.4x each width's normal relerr (15 / 7.3 / 4.1 / 2.3 %)

@torch.no_grad()
def quantize_w4a8(w, bits=4, group_size=None, device="cuda", scale_search=True):
    """W3/W4/W5/W6A8: ConvRot-rotated int3/4/5/6 weight with a Lloyd-Max codebook (uniform at
    5/6 bits) + fp8 group scales, int8 activations at runtime. Needs K divisible by 256, N>=64.
    `scale_search` re-picks fp8 scales by decoded-level fit for 4-bit (6-bit is built into
    comfy-kitchen). Returns (tensors, cfg, relerr%, relerr_before_search%)."""
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor
    group_size = group_size or (32 if bits == 6 else 16)
    wf = w.to(device, torch.bfloat16)
    q, p = AsymW4A8Int8Layout.quantize(
        wf, group_size=group_size, convrot_groupsize=256,
        scale_dtype=torch.float8_e4m3fn, codebook=True, stochastic_rounding=0, bits=bits)
    def relerr(qq, pp):
        deq = QuantizedTensor(qq, "AsymW4A8Int8Layout", pp).dequantize().float()
        return ((deq - wf.float()).norm() / wf.float().norm().clamp(min=1e-30)).item() * 100.0
    err_base = relerr(q, p)
    if scale_search:
        # self-validating: keep the searched scales only if they actually dequantize better
        r = refine_w4a8_scales(p, wf, group_size, bits)
        if r is not None:
            q2, p2 = r
            if relerr(q2, p2) < err_base:
                q, p = q2, p2
    deq = QuantizedTensor(q, "AsymW4A8Int8Layout", p).dequantize()
    tensors = {"weight": q.cpu(), "weight_s_rel": p.scale.cpu(), "weight_s_channel": p.s_channel.cpu()}
    if p.codebook is not None:
        tensors["weight_codebook"] = p.codebook.cpu()
    cfg = {"format": W_FORMATS[bits], "group_size": group_size,
           "convrot": True, "convrot_groupsize": 256}
    err = ((deq.float() - wf.float()).norm() / wf.float().norm().clamp(min=1e-30)).item() * 100.0
    return tensors, cfg, err, err_base

@torch.no_grad()
def quantize_embedding(w, gs, device="cuda", chunk=32768):
    """Rotated per-row int8 for token-embedding tables. Rotation Gaussianizes each row, tightening
    its absmax (~half the error for free). The runtime un-rotates after the lookup, since a lookup
    has no GEMM to fold the inverse into. gs=None -> plain absmax per-row int8 (no rotation).
    Chunked over rows so a ~1B-element vocab table never lands fully on the GPU."""
    h = _build_hadamard(gs, device=device, dtype=torch.float32) if gs else None
    qs, ss = [], []
    for i in range(0, w.shape[0], chunk):
        wf = w[i:i + chunk].to(device, torch.float32)
        wr = _rotate_weight(wf, h, gs) if h is not None else wf
        scale = (wr.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
        q = (wr / scale).round().clamp(-127, 127)
        qs.append(q.to(torch.int8).cpu())
        ss.append(scale.to(torch.float32).cpu())
        del wf, wr, q, scale
        torch.cuda.empty_cache()
    return torch.cat(qs), torch.cat(ss)

# ---------------------------------------------------------------------------
# NVFP4 (FP4 E2M1 microscaling) + per-block fp8 scale search
#
# Local port of comfy-kitchen's FP4 encoder (no torch dtype for FP4), so the block scale can be
# searched before packing: --scale-search picks the best of NVFP4_OFFSETS fp8 codes per 16-column
# block (~9.4% -> 8.1% weight error at zero size cost; --no-scale-search is bit-identical to
# comfy-kitchen). No rotation: the runtime has no inverse transform to fold into a GEMM.
# ---------------------------------------------------------------------------
_F32_EBITS, _F32_MBITS, _F32_EXP_BIAS = 8, 23, 127
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_F4_LUT = None

def _e2m1_codes(x):
    """float32 -> uint8 E2M1 code per element, round-to-nearest-even (bit-faithful port)."""
    ebits, mbits = 2, 1
    exp_bias = (1 << (ebits - 1)) - 1
    max_int = (1 << (ebits + mbits)) - 1
    sign_mask = 1 << (ebits + mbits)
    magic_adder = (1 << (_F32_MBITS - mbits - 1)) - 1
    max_normal = 2 ** ((1 << ebits) - 1 - exp_bias) * ((1 << (mbits + 1)) - 1) / (2 ** mbits)
    min_normal = 2 ** (1 - exp_bias)
    denorm_exp = (_F32_EXP_BIAS - exp_bias) + (_F32_MBITS - mbits) + 1
    denorm_mask_int = denorm_exp << _F32_MBITS
    denorm_mask = torch.tensor(denorm_mask_int, dtype=torch.int32).view(
        torch.float32).to(x.device)
    xi = x.view(torch.int32)
    sign = xi & -0x80000000
    ax = xi ^ sign                                  # |x|, as int32
    af = ax.view(torch.float32)
    saturate = af >= max_normal
    denormal = torch.logical_and(torch.logical_not(saturate), af < min_normal)
    normal = torch.logical_not(torch.logical_or(saturate, denormal))
    dcode = ((af + denorm_mask).view(torch.int32) - denorm_mask_int).to(torch.uint8)
    ncode = ax + (((exp_bias - _F32_EXP_BIAS) << _F32_MBITS) + magic_adder)
    ncode = ncode + ((ncode >> (_F32_MBITS - mbits)) & 1)
    ncode = (ncode >> (_F32_MBITS - mbits)).to(torch.uint8)
    out = torch.full_like(ax, max_int, dtype=torch.uint8)
    out = torch.where(denormal, dcode, out)
    out = torch.where(normal, ncode, out)
    sign_code = (sign >> (_F32_MBITS + _F32_EBITS - mbits - ebits)).to(torch.uint8) & sign_mask
    return out | sign_code

def _e2m1_decode(codes):
    """uint8 E2M1 codes -> float32 values (LUT cached per device)."""
    global _F4_LUT
    if _F4_LUT is None or _F4_LUT.device != codes.device:
        _F4_LUT = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=codes.device)
    return _F4_LUT[codes.long()]

def _pack_fp4(codes):
    """Pack uint8 E2M1 codes 2-per-byte, HIGH nibble = even column (comfy-kitchen's order)."""
    f = codes.reshape(-1)
    return ((f[::2] << 4) | f[1::2]).view(*codes.shape[:-1], codes.shape[-1] // 2)

def _to_blocked(sf):
    """[N, K/16] block scale -> cuBLAS d-block layout, padded to 128x4 tiles."""
    rows, cols = sf.shape
    nr, nc = -(-rows // 128), -(-cols // 4)
    pr, pc = nr * 128, nc * 4
    if (rows, cols) != (pr, pc):
        padded = torch.zeros((pr, pc), dtype=sf.dtype, device=sf.device)
        padded[:rows, :cols] = sf
    else:
        padded = sf
    blocks = padded.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(pr, pc).contiguous()

@torch.no_grad()
def quantize_nvfp4(w, scale_search=True, device="cuda"):
    """NVFP4: packed FP4-E2M1 weight + swizzled per-block-16 fp8 scale + per-tensor fp32 scale.
    `scale_search` picks the best fp8 code per block (NVFP4_OFFSETS).
    Returns (tensors, cfg, relerr%, cosine)."""
    wf = w.to(device, torch.float32)
    n, k = wf.shape
    assert k % NVFP4_BLOCK == 0 and n % 16 == 0, f"NVFP4 shape {n}x{k} is not block-aligned"
    nb = k // NVFP4_BLOCK
    per_tensor = wf.abs().amax() / (NVFP4_F8_MAX * NVFP4_F4_MAX)
    pt = per_tensor.clamp(min=2.0 ** -126)          # divisor only; the stored value is unclamped
    blocks = wf.view(n, nb, NVFP4_BLOCK)
    amax = blocks.abs().amax(dim=-1)
    raw = ((amax / NVFP4_F4_MAX) / pt).clamp(max=NVFP4_F8_MAX).to(
        torch.float8_e4m3fn).view(torch.uint8)     # nearest fp8 code of amax/6
    best_mse = best_sf = best_codes = None
    for d in (NVFP4_OFFSETS if scale_search else (0,)):
        sf = (raw.to(torch.int16) + d).clamp(0, NVFP4_F8_MAX_CODE).to(
            torch.uint8).view(torch.float8_e4m3fn).float()
        total = pt * sf
        zero = total == 0
        safe = torch.where(zero, torch.ones_like(total), total)
        q = torch.where(zero.unsqueeze(-1), torch.zeros_like(blocks),
                        blocks / safe.unsqueeze(-1)).clamp(-NVFP4_F4_MAX, NVFP4_F4_MAX)
        codes = _e2m1_codes(q.reshape(n, k).contiguous())
        deq = _e2m1_decode(codes).view(n, nb, NVFP4_BLOCK) * total.unsqueeze(-1)
        mse = (deq - blocks).pow(2).mean(dim=-1)   # per block: picks this block's code only
        if best_codes is None:
            best_mse = mse
            best_sf, best_codes = sf.clone(), codes
            continue
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_sf = torch.where(better, sf, best_sf)
        if better.any():
            best_codes = torch.where(
                better.unsqueeze(-1).expand(n, nb, NVFP4_BLOCK).reshape(n, k), codes, best_codes)
    total = pt * best_sf
    deq = _e2m1_decode(best_codes).view(n, nb, NVFP4_BLOCK) * total.unsqueeze(-1)
    deq = deq.reshape(n, k)
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), wf.flatten(), dim=0).item()
    relerr = ((deq - wf).norm() / wf.norm().clamp(min=1e-30)).item() * 100.0
    tensors = {
        "weight": _pack_fp4(best_codes).cpu(),
        "weight_scale": _to_blocked(best_sf.to(torch.float8_e4m3fn)).cpu(),
        "weight_scale_2": per_tensor.to(torch.float32).cpu(),
    }
    return tensors, {"format": "nvfp4"}, relerr, cos

# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst", nargs="?", help="output .safetensors; if omitted, derived from SRC by "
                     "replacing bf16/fp16/fp32 with the format tag (or appending it)")
    ap.add_argument("--dry-run", action="store_true", help="report the plan, write nothing")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--w4a8", action="store_true",
                     help="quantize eligible block linears as W4A8 (int4 weight + codebook "
                          "+ fp8 scales, int8 activations) instead of int8. Layers with K not divisible by "
                          "256 or N<64 fall back to int8; embeddings stay int8.")
    fmt.add_argument("--w3a8", action="store_true",
                     help="like --w4a8 but 3-bit weights (8-entry codebook): 0.44 bytes/weight at ~2x "
                          "W4A8's weight error, same speed. Needs comfy-kitchen >= 0.2.42")
    fmt.add_argument("--w5a8", action="store_true",
                     help="like --w4a8 but uniform 5-bit weights: ~0.55x W4A8's weight error at 0.69 "
                          "bytes/weight, same speed. Needs comfy-kitchen >= 0.2.42")
    fmt.add_argument("--w6a8", action="store_true",
                     help="like --w4a8 but uniform 6-bit weights: ~3x lower weight error than "
                          "W4A8 at 0.78 vs 0.56 bytes/weight, same speed")
    fmt.add_argument("--w4a4", action="store_true",
                     help="EXPERIMENTAL, output is visibly degraded: rotated int4 weight, one fp32 "
                          "scale per output row, int4 activations, 0.50 bytes/weight. Smaller than "
                          "--w4a8 but much less accurate. Layers whose K is not a multiple of the "
                          "convrot groupsize, or whose name is shape-detection-sensitive, fall back to int8")
    fmt.add_argument("--nvfp4", action="store_true",
                     help="NVFP4 (native Blackwell): FP4-E2M1 weights packed 2-per-byte, one fp8 "
                          "scale per 16 columns + one fp32 scale per tensor, no rotation. ~8.1%% weight "
                          "error, FP4 activations at runtime. Non-block-aligned / shape-detection-sensitive "
                          "layers and embeddings stay int8. --scale-search is ON by default")
    ap.add_argument("--group-size", type=int, default=None,
                     help="columns per fp8 group scale for --w3a8/--w4a8/--w5a8/--w6a8 (default 16, 32 for W6A8)")
    ap.add_argument("--scale-search", action=argparse.BooleanOptionalAction, default=True,
                     help="re-pick fp8 scales by decoded-level fit (ON by default): --w4a8 ~1%% lower "
                          "weight error at no size cost (built into comfy-kitchen only at 6-bit); --nvfp4 "
                          "best of 10 fp8 codes per 16-column block (~9.4%% -> 8.1%%). No effect on "
                          "int8/--w3a8/--w5a8/--w6a8/--w4a4")
    ap.add_argument("--exclude", default=None, help="regex; matching layers are FORCED to passthrough")
    ap.add_argument("--include", default=None, help="regex; matching eligible layers are FORCED to quantize")
    ap.add_argument("--min-gemm", type=int, default=256,
                     help="skip a layer if min(N,K) < this (default 256: a GEMM whose small side is "
                          "under ~256 never beats bf16 at any M, so int8 is pure overhead). --min-gemm 0 disables.")
    ap.add_argument("--quant-embeddings", action=argparse.BooleanOptionalAction, default=True,
                     help="quantize token-embedding tables (embed_tokens, embed_tokens_per_layer, ...) "
                          "per-ROW int8 (+rotation); ON by default (often the biggest size win). "
                          "--no-quant-embeddings keeps them bf16.")
    ap.add_argument("--mseclip", action="store_true", help="MSE-optimal clip instead of absmax for the CONVROT linears only (embeddings always absmax) (~2-3%% lower weight error, but a proxy — validate output before trusting it)")
    ap.add_argument("--downcast-fp32", action="store_true", help="downcast stray fp32 passthrough linears to compute dtype")
    ap.add_argument("--warn-thresh", type=float, default=None,
                     help="warn on any quantized layer whose relerr%% exceeds this (default 2.0 for int8, "
                          "20/10/6/4 for W3A8/W4A8/W5A8/W6A8, 20 for W4A4, 12 for NVFP4)")
    ap.add_argument("--verify-report", default=None, help="write the full per-layer (relerr, cos, gs) table to this path")
    args = ap.parse_args()
    bits = 3 if args.w3a8 else 5 if args.w5a8 else 6 if args.w6a8 else 4
    args.w4a8 = args.w4a8 or args.w3a8 or args.w5a8 or args.w6a8   # one grouped-int path, parametrized by bits
    # Ignore format-specific flags with a note rather than silently applying nothing.
    if args.mseclip and (args.w4a8 or args.w4a4 or args.nvfp4):
        print("note: --mseclip only applies to int8 convrot linears; ignored for this format")
    if not args.scale_search and (bits == 6 or not (args.w4a8 or args.nvfp4)):
        print("note: --no-scale-search only applies to 4-bit --w4a8 and --nvfp4; ignored")
    if args.group_size and not args.w4a8:
        print("note: --group-size only applies to --w3a8/--w4a8/--w5a8/--w6a8; ignored")
    if args.warn_thresh is None:
        args.warn_thresh = (W_WARN[bits] if args.w4a8 else
                            (20.0 if args.w4a4 else (12.0 if args.nvfp4 else 2.0)))
    if not args.dst and not args.dry_run:
        # derive dst from src: swap dtype token for the format tag (else append), always .safetensors
        base = os.path.splitext(os.path.basename(args.src))[0]
        tag = ("w4a4_convrot" if args.w4a4 else
               (f"w{bits}a8_convrot" if args.w4a8 else ("nvfp4" if args.nvfp4 else "int8_convrot")))
        new = re.sub(r"(?i)(bf16|fp16|fp32)", tag, base)
        if new == base:
            new = base + "_" + tag
        args.dst = os.path.join(os.path.dirname(args.src), new + ".safetensors")
        print(f"auto dst -> {args.dst}")
    exc = re.compile(args.exclude) if args.exclude else None
    inc = re.compile(args.include) if args.include else None

    with open_model(args.src) as st:               # .safetensors (lazy) or .pth/.pt/.ckpt (safe load)
        src_meta = st.metadata() or {}
        keys = list(st.keys())
        scaled = {k[:-len(".weight_scale")] for k in keys if k.endswith(".weight_scale")}  # fp8 sources
        # compute/passthrough dtype = dominant non-fp8 float weight dtype
        dtc = collections.Counter(st.get_slice(k).get_dtype() for k in keys if k.endswith(".weight"))
        target = torch.float16 if dtc.get("F16", 0) >= dtc.get("BF16", 0) and dtc.get("F16", 0) else torch.bfloat16

        # ---- plan ----
        plan = []           # (base, shape, gs)  block linears -> int8+convrot
        eplan = []          # (base, shape)      token embeddings -> per-row int8
        skip = collections.Counter()
        for key in keys:
            if not key.endswith(".weight"):
                continue
            base = key[:-len(".weight")]
            shape = tuple(st.get_slice(key).get_shape())
            if is_token_embedding(base, shape):
                if args.quant_embeddings and not (exc and exc.search(base)):
                    eplan.append((base, shape))
                else:
                    skip["embedding(--no-quant-embeddings/excluded)"] += 1
                continue
            q, reason = classify(base, shape)
            if exc and exc.search(base):
                q, reason = False, "excluded(flag)"
            if inc and inc.search(base) and len(shape) == 2 and best_gs(shape[1]) and shape[0] >= 8:
                q, reason = True, f"gs{best_gs(shape[1])}(incl-flag)"
            if q and args.min_gemm and min(shape) < args.min_gemm:
                q, reason = False, f"below-min-gemm({min(shape)})"
            if q:
                plan.append((base, shape, best_gs(shape[1])))
            else:
                skip[reason] += 1

        # ---- report ----
        by_pat = collections.defaultdict(lambda: [0, None, None])
        qparams = 0
        for base, shape, gs in plan:
            pat = re.sub(r"\d+", "N", base)
            by_pat[pat][0] += 1
            by_pat[pat][1] = shape
            by_pat[pat][2] = gs
            qparams += shape[0] * shape[1]
        print(f"SRC {args.src}")
        print(f"compute/passthrough dtype: {target}")
        fmt_label = ("W4A4+convrot, int4 activations; int8 fallback for non-convrot-aligned or "
                     "shape-detect names" if args.w4a4 else
                     (f"W{bits}A8+convrot"
                      + (f", fp8 scale-search {'on' if args.scale_search else 'off'}" if bits == 4 else "")
                      + " (int8 fallback for K%256!=0 or N<64)"
                      if args.w4a8 else
                      (f"NVFP4 fp4-e2m1 + per-block-16 fp8 scale, scale search "
                       f"{'on' if args.scale_search else 'off'} (int8 fallback for N%16/K%16 != 0 "
                       "or a shape-detect name)" if args.nvfp4
                       else f"int8+convrot, {'MSE-clip' if args.mseclip else 'absmax'}")))
        print(f"\nQUANTIZE {len(plan)} layers ({fmt_label}):")
        for pat in sorted(by_pat):
            c, shape, gs = by_pat[pat]
            print(f"  x{c:<4d} gs{gs:<3d} {str(shape):16s} {pat}")
        gsdist = collections.Counter(gs for _, _, gs in plan)
        gs_scale = args.group_size or 16
        bpp = (1.0 if not (args.w4a8 or args.w4a4 or args.nvfp4) else
               0.5 + 1.0 / NVFP4_BLOCK if args.nvfp4 else
               0.5 if args.w4a4 else
               bits / 8.0 + 1.0 / gs_scale)
        print(f"  groupsizes: {dict(gsdist)}   quantized params: {qparams/1e9:.2f}B  "
              f"(~{qparams*bpp/1e9:.1f} GB on disk at {bpp:.3f} B/weight)")
        nvset = set()
        if args.nvfp4:
            nvset = {b for b, s, _ in plan
                     if s[0] % 16 == 0 and s[1] % 16 == 0 and not DETECT_SENSITIVE.search(b)}
            nv_p = sum(s[0] * s[1] for b, s, _ in plan if b in nvset)
            print(f"  NVFP4: {len(nvset)} layers ({nv_p/1e9:.2f}B); int8 fallback: "
                  f"{len(plan) - len(nvset)} layers ({'%.2fB' % ((qparams - nv_p)/1e9)})")
        if eplan:
            ep = sum(s[0] * s[1] for _, s in eplan)
            print(f"\nEMBEDDINGS {len(eplan)} table(s) per-row int8 (+rotation):")
            for b, s in eplan:
                print(f"  {str(s):20s} {b}")
            print(f"  embedding params: {ep/1e9:.2f}B  (~{ep/1e9:.1f} GB int8, saves ~{ep/1e9:.1f} GB vs bf16)")
        print(f"\nLEAVE AS-IS ({sum(skip.values())} weights):")
        for reason, c in skip.most_common():
            print(f"  x{c:<4d} {reason}")
        if args.dry_run:
            print("\n[dry-run] nothing written.")
            return

        # ---- execute ----
        quant_set = {b for b, _, _ in plan}
        embed_set = {b for b, _ in eplan}
        out = {}
        nq = 0
        n_downcast = 0
        t0 = time.time()
        errs = []            # (relerr%, cos, gs, base) per quantized layer
        for key in keys:
            if key.endswith(".weight_scale"):
                continue                                  # fp8 source scale: consumed by dequant
            t = st.get_tensor(key)
            if not key.endswith(".weight"):
                out[key] = t
                continue
            base = key[:-len(".weight")]
            # materialize source weight (dequant fp8 rowwise if needed)
            if t.dtype in FP8 and base in scaled:
                sc = st.get_tensor(base + ".weight_scale").float()
                w = t.float() * sc.view(-1, 1)
            elif t.dtype in FP8:
                w = t.float()
            else:
                w = t
            if base in embed_set:
                egs = best_gs(w.shape[1])                  # rotate if the row dim allows it
                qd, scale = quantize_embedding(w, egs)
                # relerr, chunked with f64 accumulation (a single fp32 .norm() over a ~1B-element
                # vocab table accumulates enough error to misreport by >0.1pp)
                h_e = _build_hadamard(egs, device="cuda", dtype=torch.float32) if egs else None
                se = sw = 0.0
                for i in range(0, w.shape[0], 32768):
                    wf = w[i:i + 32768].to("cuda", torch.float32)
                    dq = qd[i:i + 32768].to("cuda").float() * scale[i:i + 32768].to("cuda")
                    if h_e is not None:
                        dq = _rotate_weight(dq, h_e, egs)   # un-rotate to compare against source
                    se += ((dq - wf) ** 2).sum().double().item()
                    sw += (wf ** 2).sum().double().item()
                    del wf, dq
                torch.cuda.empty_cache()
                relerr = (se / sw) ** 0.5 * 100.0
                rot = f"rotated gs{egs} + " if egs else ""
                print(f"  embedding {base} {tuple(w.shape)} {rot}per-row int8 relerr={relerr:.3f}%", flush=True)
                ecfg = {"format": "int8_tensorwise"}
                if egs is not None:
                    ecfg["convrot"] = True
                    ecfg["convrot_groupsize"] = egs
                out[key] = qd
                out[f"{base}.weight_scale"] = scale
                out[f"{base}.comfy_quant"] = torch.tensor(list(json.dumps(ecfg).encode("utf-8")), dtype=torch.uint8)
                torch.cuda.empty_cache()
                continue
            gs4 = best_gs(w.shape[1]) if len(w.shape) == 2 else None
            if (base in quant_set and args.w4a4 and gs4 is not None
                    and not DETECT_SENSITIVE.search(base)):
                tensors, cfg, relerr, cos = quantize_w4a4(w, gs4)
                assert cos > 0.95, f"BROKEN quant (rotation/format?) {base} cos={cos:.5f} relerr={relerr:.2f}%"
                if relerr > args.warn_thresh:
                    print(f"  WARN high error: {base} W4A4 relerr={relerr:.2f}%", flush=True)
                errs.append((relerr, cos, gs4, base))
                for suf, val in tensors.items():
                    out[f"{base}.{suf}"] = val
                out[f"{base}.comfy_quant"] = torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)
                nq += 1
                if nq % 100 == 0:
                    print(f"  {nq}/{len(plan)} ... {base} W4A4 relerr={relerr:.2f}%", flush=True)
            elif (base in quant_set and args.w4a8 and len(w.shape) == 2
                    and best_gs(w.shape[1]) == 256 and w.shape[0] >= 64
                    and not DETECT_SENSITIVE.search(base)):
                tensors, cfg, relerr, err_base = quantize_w4a8(
                    w, bits, args.group_size, scale_search=args.scale_search)
                gain = f" (fp8 scale search -{err_base - relerr:.3f}pp)" if relerr < err_base else ""
                if relerr > args.warn_thresh:
                    print(f"  WARN high error: {base} W{bits}A8 relerr={relerr:.2f}%{gain}", flush=True)
                errs.append((relerr, 1.0, 256, base))
                for suf, val in tensors.items():
                    out[f"{base}.{suf}"] = val
                out[f"{base}.comfy_quant"] = torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)
                nq += 1
                if nq % 100 == 0:
                    print(f"  {nq}/{len(plan)} ... {base} W{bits}A8 relerr={relerr:.2f}%{gain}", flush=True)
            elif (base in quant_set and args.nvfp4 and len(w.shape) == 2
                    and base in nvset):
                tensors, cfg, relerr, cos = quantize_nvfp4(w, scale_search=args.scale_search)
                assert cos > 0.99, f"BROKEN quant (format?) {base} cos={cos:.5f} relerr={relerr:.2f}%"
                if relerr > args.warn_thresh:
                    print(f"  WARN high error: {base} NVFP4 relerr={relerr:.2f}%", flush=True)
                errs.append((relerr, cos, NVFP4_BLOCK, base))
                for suf, val in tensors.items():
                    out[f"{base}.{suf}"] = val
                out[f"{base}.comfy_quant"] = torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)
                nq += 1
                if nq % 100 == 0:
                    print(f"  {nq}/{len(plan)} ... {base} NVFP4 relerr={relerr:.2f}%", flush=True)
            elif base in quant_set:
                gs = best_gs(w.shape[1])
                qd, scale = quantize_convrot(w, gs, mseclip=args.mseclip)
                cos, relerr = recon_metrics(qd, scale, w, gs)
                assert cos > 0.99, f"BROKEN quant (rotation/format?) {base} cos={cos:.5f} relerr={relerr:.2f}%"
                if relerr > args.warn_thresh:
                    print(f"  WARN high error: {base} gs={gs} relerr={relerr:.2f}% cos={cos:.5f}", flush=True)
                errs.append((relerr, cos, gs, base))
                out[key] = qd.cpu()
                out[f"{base}.weight_scale"] = scale.cpu()
                out[f"{base}.comfy_quant"]  = cq_tensor(gs)
                nq += 1
                if nq % 100 == 0:
                    print(f"  {nq}/{len(plan)} ... {base} gs={gs} relerr={relerr:.2f}% cos={cos:.5f}", flush=True)
            else:
                # passthrough: fp8 must be de-fp8'd; fp32 optionally downcast; else keep source.
                # `.scale` / excluded last segments are norm scales and modulation biases that
                # only exist in fp32 because the checkpoint was — casting buys nothing.
                if t.dtype in FP8:
                    out[key] = w.to(target)
                elif t.dtype == torch.float32 and args.downcast_fp32 \
                        and not (base.endswith(".scale") or EXCLUDE_SEG.search(base.split(".")[-1])):
                    out[key] = w.to(target)
                    n_downcast += 1
                else:
                    out[key] = t
            torch.cuda.empty_cache()
        save_file(out, args.dst, metadata=dict(src_meta))
        print(f"DONE: quantized {nq} layers, {len(out)} tensors, "
              f"{n_downcast} fp32->{str(target).split('.')[-1]} downcast, "
              f"{time.time()-t0:.1f}s -> {args.dst}")

        # ---- per-layer error report ----
        if errs:
            errs.sort(reverse=True)                        # worst relerr first
            rvals = [e[0] for e in errs]
            mean = sum(rvals) / len(rvals)
            over = [e for e in errs if e[0] > args.warn_thresh]
            per_gs = collections.defaultdict(list)
            for r, c, gs, b in errs:
                per_gs[gs].append(r)
            print("\n=== quant error (relerr = ||dequant-source|| / ||source||) ===")
            print(f"  mean {mean:.3f}%   min {min(rvals):.3f}%   max {max(rvals):.3f}%   layers {len(errs)}")
            print("  per groupsize: " + "  ".join(
                f"gs{gs}: mean {sum(v)/len(v):.3f}% max {max(v):.3f}% (x{len(v)})" for gs, v in sorted(per_gs.items())))
            print("  worst 8 layers:")
            for r, c, gs, b in errs[:8]:
                print(f"    {r:6.3f}%  cos {c:.5f}  gs{gs:<3d} {b}")
            if over:
                print(f"  !! {len(over)} layer(s) over --warn-thresh ({args.warn_thresh}%) — review above")
        if args.verify_report and errs:
            with open(args.verify_report, "w") as f:
                f.write("relerr_pct\tcosine\tgroupsize\tlayer\n")
                for r, c, gs, b in errs:
                    f.write(f"{r:.4f}\t{c:.6f}\t{gs}\t{b}\n")
            print(f"  full per-layer table -> {args.verify_report}")

if __name__ == "__main__":
    main()
