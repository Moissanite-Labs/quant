# coding=utf-8
"""PyTorch Nanbeige model."""

import math
import os
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
try:
    from transformers.cache_utils import DynamicLayer
except ImportError:
    DynamicLayer = None
try:
    from torch.nn.attention.bias import causal_lower_right
except ImportError:
    causal_lower_right = None
from transformers.generation import GenerationMixin
try:
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter
except ImportError:
    class AttentionMaskConverter:
        """Minimal compatibility shim for transformers >= 5.0."""

        @staticmethod
        def _ignore_causal_mask_sdpa(
            attention_mask: Optional[torch.Tensor],
            inputs_embeds: torch.Tensor,
            past_key_values_length: int,
            is_training: bool = False,
        ) -> bool:
            if attention_mask is None:
                return past_key_values_length == 0 or inputs_embeds.shape[1] == 1
            if attention_mask.ndim == 2:
                return bool(
                    (past_key_values_length == 0 or inputs_embeds.shape[1] == 1)
                    and torch.all(attention_mask == 1).item()
                )
            return False

        @staticmethod
        def _unmask_unattended(expanded_mask: torch.Tensor, min_dtype: float) -> torch.Tensor:
            if expanded_mask.dtype == torch.bool:
                return expanded_mask
            return expanded_mask.mul(~torch.all(expanded_mask == min_dtype, dim=-1, keepdim=True))
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_flash_attention_utils import _flash_attention_forward as _hf_flash_attention_forward
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from .configuration_nanbeige import NanbeigeConfig


if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa

try:
    from verl.utils.ulysses import (
        gather_heads_scatter_seq,
        gather_seq_scatter_heads,
        get_ulysses_sequence_parallel_group,
        get_ulysses_sequence_parallel_world_size,
    )

    _HAS_VERL_ULYSSES = True
except Exception:
    gather_heads_scatter_seq = None
    gather_seq_scatter_heads = None
    get_ulysses_sequence_parallel_group = None
    get_ulysses_sequence_parallel_world_size = None
    _HAS_VERL_ULYSSES = False


logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "NanbeigeConfig"


def _get_num_loops(config: NanbeigeConfig) -> int:
    loop_weights = getattr(config, "loop_loss_weights", None)
    return len(loop_weights) + 1 if loop_weights else getattr(config, "num_loops", 1)


_NANBEIGE_SGLANG_TP_PLAN = {
    r"layers\.\d+\.self_attn\.q_proj": "colwise",
    r"layers\.\d+\.self_attn\.k_proj": "colwise",
    r"layers\.\d+\.self_attn\.v_proj": "colwise",
    r"layers\.\d+\.self_attn\.o_proj": "rowwise",
    r"layers\.\d+\.mlp\.gate_proj": "colwise",
    r"layers\.\d+\.mlp\.up_proj": "colwise",
    r"layers\.\d+\.mlp\.down_proj": "rowwise",
}


def _get_ulysses_sp_size():
    if not _HAS_VERL_ULYSSES:
        return 1
    try:
        return get_ulysses_sequence_parallel_world_size()
    except Exception:
        return 1


def _packing_debug_context(owner):
    if os.getenv("VERL_FSDP_PACKING_DEBUG", "0") != "1":
        return None
    if getattr(owner, "layer_idx", None) not in (None, 0) and os.getenv("VERL_FSDP_PACKING_DEBUG_ALL_LAYERS",
                                                                        "0") != "1":
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    else:
        rank = 0
    if rank != 0 and os.getenv("VERL_FSDP_PACKING_DEBUG_ALL_RANKS", "0") != "1":
        return None

    call_count = getattr(owner, "_fsdp_fa2_debug_count", 0) + 1
    setattr(owner, "_fsdp_fa2_debug_count", call_count)
    try:
        step_limit = int(os.getenv("VERL_FSDP_PACKING_DEBUG_STEPS", "3"))
    except ValueError:
        step_limit = 3
    if call_count > step_limit and os.getenv("VERL_FSDP_PACKING_DEBUG_EVERY_STEP", "0") != "1":
        return None
    return rank, call_count


def _log_fa2_packing_debug(owner, attention_mask, query_length, position_ids):
    debug_context = _packing_debug_context(owner)
    if debug_context is None:
        return

    rank, call_count = debug_context
    uses_position_varlen = False
    doc_count = 0
    cu_seqlens_head = []
    cu_seqlens_tail = []
    max_doc_len = 0
    if position_ids is not None and query_length != 1:
        uses_position_varlen = bool((torch.diff(position_ids, dim=-1) < 0).any().item())
        debug_position_ids = position_ids
        while debug_position_ids.dim() > 2:
            debug_position_ids = debug_position_ids[0]
        debug_position_ids = debug_position_ids.squeeze(0)
        total_tokens = debug_position_ids.numel()
        doc_starts = torch.nonzero(debug_position_ids == 0, as_tuple=False).flatten().to(torch.int32)
        cu_seqlens = torch.cat(
            (doc_starts, torch.tensor([total_tokens], device=debug_position_ids.device, dtype=torch.int32)))
        packed_lengths = torch.diff(cu_seqlens) if cu_seqlens.numel() > 1 else cu_seqlens
        doc_count = int(doc_starts.numel())
        max_doc_len = int(packed_lengths.max().item()) if packed_lengths.numel() else 0
        cu_seqlens_head = cu_seqlens[:8].detach().cpu().tolist()
        cu_seqlens_tail = cu_seqlens[-8:].detach().cpu().tolist()

    print(
        "[verl][fa2_packing_debug] "
        f"rank={rank} call={call_count} layer_idx={getattr(owner, 'layer_idx', None)} "
        f"attention_mask_is_none={attention_mask is None} query_length={query_length} "
        f"uses_position_varlen={uses_position_varlen} doc_count={doc_count} max_doc_len={max_doc_len} "
        f"cu_seqlens_head={cu_seqlens_head} cu_seqlens_tail={cu_seqlens_tail}"
    )


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


class NanbeigeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        NanbeigeRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


ALL_LAYERNORM_LAYERS.append(NanbeigeRMSNorm)


class NanbeigeRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = self._compute_inv_freq(device=device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = max_position_embeddings

    def _compute_inv_freq(self, device=None, base=None):
        base = self.base if base is None else base
        return 1.0 / (base ** (torch.arange(0, self.dim, 2, dtype=torch.int64, device=device).float() / self.dim))

    def reset_parameters(self):
        device = self.inv_freq.device if hasattr(self, "inv_freq") else None
        if device is not None and device.type == "meta":
            return
        inv_freq = self._compute_inv_freq(device=device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        # x: [bs, num_attention_heads, seq_len, head_size]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 since bfloat16 loses precision on long contexts
        # See https://github.com/huggingface/transformers/pull/29285
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class NanbeigeLinearScalingRotaryEmbedding(NanbeigeRotaryEmbedding):
    """NanbeigeRotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def forward(self, x, position_ids):
        # difference to the original RoPE: a scaling factor is aplied to the position ids
        position_ids = position_ids.float() / self.scaling_factor
        cos, sin = super().forward(x, position_ids)
        return cos, sin


class NanbeigeDynamicNTKScalingRotaryEmbedding(NanbeigeRotaryEmbedding):
    """NanbeigeRotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def forward(self, x, position_ids):
        # difference to the original RoPE: inv_freq is recomputed when the sequence length > original length
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(x.device) / self.dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: this may break with compilation

        cos, sin = super().forward(x, position_ids)
        return cos, sin


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed



try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _sym_int4_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_qwn,
        stride_scn,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        HALF_G: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_b = tl.arange(0, HALF_G)
        num_groups = K // GROUP_SIZE

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_groups):
            sc = tl.load(
                sc_ptr + offs_n * stride_scn + g,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            packed = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_b[None, :]),
                mask=n_mask[:, None],
                other=0,
            )
            w_even = (packed & 0x0F).to(tl.float32) - 8.0
            w_odd = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            x_base = x_ptr + pid_m * stride_xm + g * GROUP_SIZE
            x_even = tl.load(x_base + offs_b * 2).to(tl.float32)
            x_odd = tl.load(x_base + offs_b * 2 + 1).to(tl.float32)

            dot_g = tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
            acc += dot_g * sc

        tl.store(out_ptr + pid_m * stride_om + offs_n, acc, mask=n_mask)


class SymInt4Linear(nn.Module):
    """Packed symmetric group-wise 4-bit linear layer (dualloop-sym-int4-v1).

    Weights are stored as packed uint8 nibbles (`qweight`, shape `[out_features, in_features // 2]`)
    representing signed integers `q in [-7, +7]` via offset-binary encoding `u = q + 8 in [1, 15]`,
    paired with float16 per-group scales (`scales`, shape `[out_features, in_features // group_size]`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
    ):
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError(f"in_features ({in_features}) must be even for 4-bit nibble packing")
        if in_features % group_size != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by group_size ({group_size})")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.num_groups = self.in_features // self.group_size

        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.num_groups), dtype=torch.float16),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_quantized(
        cls,
        q_int: torch.Tensor,
        scales: torch.Tensor,
        group_size: int = 128,
        bias: Optional[torch.Tensor] = None,
    ) -> "SymInt4Linear":
        out_features, in_features = q_int.shape
        layer = cls(in_features=in_features, out_features=out_features, group_size=group_size, bias=bias is not None)
        u = (q_int.to(torch.int16).clamp(-7, 7) + 8).to(torch.uint8).contiguous()
        u_pairs = u.view(out_features, in_features // 2, 2)
        packed = (u_pairs[..., 0] & 0x0F) | ((u_pairs[..., 1] & 0x0F) << 4)
        layer.qweight.copy_(packed)
        layer.scales.copy_(scales.to(torch.float16).contiguous())
        if bias is not None and layer.bias is not None:
            layer.bias.data.copy_(bias.to(layer.bias.dtype))
        return layer

    def _apply(self, fn, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        # Preserve packed uint8 qweight and float16 scales across model.to(dtype=...) calls.
        if self.qweight.is_meta:
            new_q = fn(self.qweight)
            self.qweight = new_q if new_q.dtype == torch.uint8 else torch.empty(
                self.qweight.shape, dtype=torch.uint8, device=new_q.device
            )
        else:
            probe_q = fn(torch.empty(0, dtype=torch.float32, device=self.qweight.device))
            if probe_q.is_meta:
                self.qweight = torch.empty(self.qweight.shape, dtype=torch.uint8, device="meta")
            elif self.qweight.device != probe_q.device:
                self.qweight = self.qweight.to(device=probe_q.device)
        if self.scales.is_meta:
            new_s = fn(self.scales)
            self.scales = new_s if new_s.dtype == torch.float16 else torch.empty(
                self.scales.shape, dtype=torch.float16, device=new_s.device
            )
        else:
            probe_s = fn(torch.empty(0, dtype=torch.float32, device=self.scales.device))
            if probe_s.is_meta:
                self.scales = torch.empty(self.scales.shape, dtype=torch.float16, device="meta")
            elif self.scales.device != probe_s.device or self.scales.dtype != torch.float16:
                self.scales = self.scales.to(device=probe_s.device, dtype=torch.float16)
        if self.bias is not None:
            self.bias = nn.Parameter(fn(self.bias.data), requires_grad=self.bias.requires_grad)
        return self

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        qw = self.qweight
        low = qw & 0x0F
        high = qw >> 4
        q_f32 = (
            torch.stack((low, high), dim=-1)
            .reshape(self.out_features, self.num_groups, self.group_size)
            .to(torch.float32)
        )
        q_f32.sub_(8.0)
        q_f32.mul_(self.scales.to(torch.float32).unsqueeze(-1))
        return q_f32.reshape(self.out_features, self.in_features).to(dtype)

    def _can_use_triton_gemv(self, x_2d: torch.Tensor) -> bool:
        if not _HAS_TRITON or not x_2d.is_cuda or torch.is_grad_enabled():
            return False
        if os.environ.get("NANBEIGE_INT4_DISABLE_TRITON", "0") == "1":
            return False
        m = x_2d.shape[0]
        if m == 0 or m > 4:
            return False
        # Group size must be a power of 2 >= 32 for Triton tile arange
        g = self.group_size
        return g >= 32 and (g & (g - 1)) == 0 and (self.in_features % g == 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if self._can_use_triton_gemv(x_2d):
            x_c = x_2d.contiguous()
            qw_c = self.qweight.contiguous()
            sc_c = self.scales.contiguous()
            m = x_c.shape[0]
            out_f32 = torch.empty((m, self.out_features), device=x_c.device, dtype=torch.float32)
            block_n = 32
            grid = (triton.cdiv(self.out_features, block_n), m)
            _sym_int4_gemv_kernel[grid](
                x_c,
                qw_c,
                sc_c,
                out_f32,
                m,
                self.out_features,
                self.in_features,
                x_c.stride(0),
                qw_c.stride(0),
                sc_c.stride(0),
                out_f32.stride(0),
                GROUP_SIZE=self.group_size,
                HALF_G=self.group_size // 2,
                BLOCK_N=block_n,
                num_warps=4,
            )
            out = out_f32.to(x.dtype)
            if self.bias is not None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape[:-1], self.out_features)

        w = self.dequantize(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits=4, symmetric=True, group_size={self.group_size}, bias={self.bias is not None}"
        )


def _make_nanbeige_linear(
    config: NanbeigeConfig,
    in_features: int,
    out_features: int,
    bias: bool,
    module_name: str,
) -> nn.Module:
    qcfg = getattr(config, "dualloop_int4_config", None)
    if isinstance(qcfg, dict) and qcfg.get("format") == "dualloop-sym-int4-v1":
        qmods = qcfg.get("quantized_modules", None)
        if qmods is None or module_name in qmods:
            return SymInt4Linear(
                in_features=in_features,
                out_features=out_features,
                group_size=int(qcfg.get("group_size", 128)),
                bias=bias,
            )
    return nn.Linear(in_features, out_features, bias=bias)


class REMInputProjector(nn.Module):
    """Optional factorized H-orthogonal REM input projector: x -> x - eps * (x V) V^T.

    Only instantiated when `config.rem_projection_config["mode"] == "factorized_input_v1"`.
    When REM is folded directly into quantized weights, this module is not instantiated
    (zero extra parameters and zero runtime overhead).
    """

    def __init__(self, in_features: int, rank: int, eps: float) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.eps = float(eps)
        self.register_buffer("rem_v", torch.zeros((self.in_features, self.rank), dtype=torch.float16))

    def _apply(self, fn, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        if self.rem_v.is_meta:
            new_v = fn(self.rem_v)
            self.rem_v = new_v if new_v.dtype == torch.float16 else torch.empty(
                self.rem_v.shape, dtype=torch.float16, device=new_v.device
            )
        else:
            probe = fn(torch.empty(0, dtype=torch.float32, device=self.rem_v.device))
            if probe.is_meta:
                self.rem_v = torch.empty(self.rem_v.shape, dtype=torch.float16, device="meta")
            elif self.rem_v.device != probe.device or self.rem_v.dtype != torch.float16:
                self.rem_v = self.rem_v.to(device=probe.device, dtype=torch.float16)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.eps == 0.0:
            return x
        v = self.rem_v
        if v.device != x.device:
            v = v.to(device=x.device)
        x_proj = x.to(dtype=v.dtype)
        coeff = torch.matmul(x_proj, v)
        delta = torch.matmul(coeff, v.t())
        return x - (self.eps * delta).to(dtype=x.dtype)


def _make_rem_projector(config: NanbeigeConfig, in_features: int) -> Optional[REMInputProjector]:
    rcfg = getattr(config, "rem_projection_config", None)
    if isinstance(rcfg, dict) and rcfg.get("mode") == "factorized_input_v1":
        rank = int(rcfg.get("rank", 64))
        eps = float(rcfg.get("eps", 0.30))
        if rank > 0:
            return REMInputProjector(in_features=in_features, rank=rank, eps=eps)
    return None


def run_schmitt_state_machine(
    scores: List[float],
    theta_high: float,
    theta_low: float,
    dwell_min: int = 2,
    init_state: int = 0,
    init_dwell: int = 0,
) -> dict:
    """Exact dual-threshold hysteretic Schmitt trigger (zero-waste below theta_high, dwell-locked)."""
    if not (float(theta_high) > float(theta_low)):
        raise ValueError(f"Schmitt trigger requires theta_high > theta_low, got {theta_high} <= {theta_low}")
    if int(dwell_min) < 1:
        raise ValueError(f"Schmitt trigger requires dwell_min >= 1, got {dwell_min}")
    q = 1 if int(init_state) != 0 else 0
    dwell = max(int(init_dwell), 0)
    states: List[int] = []
    flips = 0
    for s in scores:
        prev = q
        sf = float(s)
        if q == 0:
            if sf >= theta_high:
                q = 1
                dwell = int(dwell_min)
        else:
            if dwell > 1:
                dwell -= 1
                q = 1
            elif sf > theta_low:
                q = 1
            else:
                q = 0
                dwell = 0
        if q != prev:
            flips += 1
        states.append(q)
    return {
        "states": states,
        "latched_any": any(st == 1 for st in states),
        "latched_count": sum(states),
        "final_state": q,
        "final_dwell": dwell,
        "flips": flips,
    }


class SchmittMultiBandLoopGuard(nn.Module):
    """Zero-parameter runtime hysteretic Schmitt Multi-Band Loop Guard for Dual-Loop Transformers.

    Monitors 4 unit-free, one-sided directional Dual-Loop bands per causal block (excluding position 0):
      0. b_amp:          ||h2_pre||_2 / (||h1_pre||_2 + 1e-6)                  (Loop-2 norm amplification)
      1. b_rel_drop:    -||h2_pre - h1_pre||_2 / (||h1_pre||_2 + 1e-6)         (Loop-2 relative update collapse)
      2. b_ang_collapse: -log(max(1 - mean_block(max(cos1, cos2)), 1e-5))      (Period-1/2 angular collapse)
      3. b_hol_drop:    -(1 - cos(h1_norm, h2_norm))                           (Loop-1 -> Loop-2 holonomy collapse)

    In `envelope_exceedance` mode, each band is normalized against its pooled clean calibration
    median and upper half-range so every calibration block satisfies score <= 1.0 and no single
    heavy-tailed band can mask the others.
    When unlatched (q == 0), returns h2_norm untouched (exact zero-waste identity pass).
    When latched (q == 1), applies contractive Loop-2 damping toward Loop-1 pre-norm state
    using functional RMSNorm matching model.norm without firing extra module hooks.
    """

    BAND_NAMES = ("b_amp", "b_rel_drop", "b_ang_collapse", "b_hol_drop")

    def __init__(self, guard_config: dict) -> None:
        super().__init__()
        self.enabled: bool = bool(guard_config.get("enabled", True))
        self.block_size: int = max(int(guard_config.get("block_size", 8)), 2)
        self.theta_high: float = float(guard_config.get("theta_high", 1.20))
        self.theta_low: float = float(guard_config.get("theta_low", 0.78))
        self.dwell_min: int = max(int(guard_config.get("dwell_min", 2)), 1)
        self.gamma: float = float(guard_config.get("gamma", 0.35))
        default_agg = "envelope_exceedance" if ("center" in guard_config) else "linf"
        self.aggregation: str = str(guard_config.get("aggregation", default_agg))
        if self.aggregation not in ("envelope_exceedance", "linf", "rms"):
            raise ValueError(f"Unsupported Schmitt aggregation mode: {self.aggregation}")
        center = guard_config.get("center", guard_config.get("mu", [0.3, -0.95, 2.4, -0.88]))
        scale = guard_config.get("scale", guard_config.get("sd", [0.5, 0.2, 1.5, 0.2]))
        if len(center) != 4 or len(scale) != 4:
            raise ValueError(
                f"SchmittMultiBandLoopGuard expects 4 band center/scale values, got {len(center)}/{len(scale)}"
            )
        if not (self.theta_high > self.theta_low):
            raise ValueError(
                f"SchmittMultiBandLoopGuard requires theta_high > theta_low, got {self.theta_high} <= {self.theta_low}"
            )
        self.center: List[float] = [float(v) for v in center]
        self.scale: List[float] = [max(float(v), 1e-4) for v in scale]
        self.mu: List[float] = self.center
        self.sd: List[float] = self.scale
        self.reset_state()

    def reset_state(self) -> None:
        self._decode_batch_size: int = 0
        self._decode_q: List[int] = []
        self._decode_dwell: List[int] = []
        self._decode_ring: List[List[List[float]]] = []
        self._decode_prev_u1: Optional[torch.Tensor] = None
        self._decode_prev_u2: Optional[torch.Tensor] = None
        self._session_latched_any: bool = False
        self._session_max_score: float = 0.0

    @staticmethod
    def compute_token_bands(
        inputs_embeds: torch.Tensor,
        h1_pre: torch.Tensor,
        h1_norm: torch.Tensor,
        h2_pre: torch.Tensor,
        h2_norm: torch.Tensor,
        prev_u1: Optional[torch.Tensor] = None,
        prev_u2: Optional[torch.Tensor] = None,
        skip_first_token: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute per-token (B, T) directional Dual-Loop features in FP32 (CPU-resident prev_u cache)."""
        del inputs_embeds
        eps = 1e-6
        h1p_f = h1_pre.detach().float()
        h2p_f = h2_pre.detach().float()
        h1n_f = h1_norm.detach().float()
        h2n_f = h2_norm.detach().float()

        n1p = torch.linalg.vector_norm(h1p_f, dim=-1)
        n2p = torch.linalg.vector_norm(h2p_f, dim=-1)
        ndiff = torch.linalg.vector_norm(h2p_f - h1p_f, dim=-1)

        b_amp = n2p / (n1p + eps)
        b_rel_drop = -(ndiff / (n1p + eps))

        u1 = h1n_f / (torch.linalg.vector_norm(h1n_f, dim=-1, keepdim=True) + eps)
        u2 = h2n_f / (torch.linalg.vector_norm(h2n_f, dim=-1, keepdim=True) + eps)
        b_hol_drop = (u1 * u2).sum(dim=-1) - 1.0

        bsz, seq_len, _ = u2.shape
        c_rep = torch.full((bsz, seq_len), float("nan"), dtype=torch.float32, device=u2.device)
        if prev_u1 is None:
            valid_start = 1 if (skip_first_token and seq_len > 1) else 0
            if seq_len - valid_start >= 2:
                cos1 = (u2[:, valid_start + 1 :, :] * u2[:, valid_start : seq_len - 1, :]).sum(dim=-1)
                c_rep[:, valid_start + 1 :] = cos1
            if seq_len - valid_start >= 3:
                cos2 = (u2[:, valid_start + 2 :, :] * u2[:, valid_start : seq_len - 2, :]).sum(dim=-1)
                c_rep[:, valid_start + 2 :] = torch.maximum(c_rep[:, valid_start + 2 :], cos2)
            next_u1 = u2[:, -1, :].detach().cpu() if seq_len > valid_start else None
            next_u2 = u2[:, -2, :].detach().cpu() if (seq_len - 1) > valid_start else None
        else:
            if prev_u1.shape[0] == bsz:
                p1 = prev_u1.to(device=u2.device, dtype=torch.float32)
                cos1 = (u2[:, 0, :] * p1).sum(dim=-1)
                if prev_u2 is not None and prev_u2.shape[0] == bsz:
                    p2 = prev_u2.to(device=u2.device, dtype=torch.float32)
                    cos2 = (u2[:, 0, :] * p2).sum(dim=-1)
                    c_rep[:, 0] = torch.maximum(cos1, cos2)
                else:
                    c_rep[:, 0] = cos1
            next_u2 = prev_u1
            next_u1 = u2[:, -1, :].detach().cpu()

        return b_amp, b_rel_drop, c_rep, b_hol_drop, next_u1, next_u2

    @staticmethod
    def _aggregate_ring_rows(rows: List[List[float]]) -> List[float]:
        n_r = max(len(rows), 1)
        f_amp = sum(r[0] for r in rows) / float(n_r)
        f_rel_drop = sum(r[1] for r in rows) / float(n_r)
        valid_c = [r[2] for r in rows if not math.isnan(r[2])]
        if valid_c:
            mean_c = sum(valid_c) / float(len(valid_c))
            f_ang_collapse = -math.log(max(1.0 - mean_c, 1e-5))
        else:
            f_ang_collapse = float("nan")
        f_hol_drop = sum(r[3] for r in rows) / float(n_r)
        return [f_amp, f_rel_drop, f_ang_collapse, f_hol_drop]

    @staticmethod
    def extract_block_feature_matrix(
        inputs_embeds: torch.Tensor,
        h1_pre: torch.Tensor,
        h1_norm: torch.Tensor,
        h2_pre: torch.Tensor,
        h2_norm: torch.Tensor,
        block_size: int = 8,
        skip_first_token: bool = True,
    ) -> Tuple[List[List[List[float]]], List[Tuple[int, int]]]:
        """Extract causal block 4-band directional feature vectors per batch item for calibration or prefill."""
        b_amp, b_rel_drop, c_rep, b_hol_drop, _, _ = SchmittMultiBandLoopGuard.compute_token_bands(
            inputs_embeds,
            h1_pre,
            h1_norm,
            h2_pre,
            h2_norm,
            prev_u1=None,
            prev_u2=None,
            skip_first_token=skip_first_token,
        )
        bsz, seq_len = b_amp.shape
        valid_start = 1 if (skip_first_token and seq_len > 1) else 0
        if seq_len - valid_start <= 0:
            return ([[] for _ in range(bsz)], [])

        spans: List[Tuple[int, int]] = []
        pos = valid_start
        while pos < seq_len:
            end = min(pos + block_size, seq_len)
            spans.append((pos, end))
            pos = end

        packed_c = torch.stack((b_amp, b_rel_drop, c_rep, b_hol_drop), dim=-1).cpu()

        per_batch: List[List[List[float]]] = [[] for _ in range(bsz)]
        for _s, e in spans:
            w_start = max(valid_start, e - block_size)
            for bi in range(bsz):
                sl = packed_c[bi, w_start:e, :]
                f_amp = float(sl[:, 0].mean().item())
                f_rel_drop = float(sl[:, 1].mean().item())
                c_vals = sl[:, 2]
                fin = torch.isfinite(c_vals)
                if bool(fin.any().item()):
                    mean_c = float(c_vals[fin].mean().item())
                    f_ang_collapse = -math.log(max(1.0 - mean_c, 1e-5))
                else:
                    f_ang_collapse = float("nan")
                f_hol_drop = float(sl[:, 3].mean().item())
                per_batch[bi].append([f_amp, f_rel_drop, f_ang_collapse, f_hol_drop])
        return per_batch, spans

    def score_feature_vector(self, feat: List[float]) -> float:
        if self.aggregation == "envelope_exceedance":
            best = 0.0
            for idx in range(4):
                val = feat[idx]
                if math.isnan(val):
                    continue
                exc = (val - self.center[idx]) / self.scale[idx]
                if exc > best:
                    best = exc
            return best
        if self.aggregation == "rms":
            sq = 0.0
            cnt = 0
            for idx in range(4):
                val = feat[idx]
                if math.isnan(val):
                    continue
                z = (val - self.center[idx]) / self.scale[idx]
                sq += z * z
                cnt += 1
            return math.sqrt(sq / max(cnt, 1))
        best = 0.0
        for idx in range(4):
            val = feat[idx]
            if math.isnan(val):
                continue
            az = abs((val - self.center[idx]) / self.scale[idx])
            if az > best:
                best = az
        return best

    @staticmethod
    def _functional_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + float(eps))
        return weight * xf.to(in_dtype)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        h1_pre: torch.Tensor,
        h1_norm: torch.Tensor,
        h2_pre: torch.Tensor,
        h2_norm: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        past_seen_tokens: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        if not self.enabled:
            return h2_norm, {
                "enabled": False,
                "latched_any": False,
                "latched_blocks": 0,
                "total_blocks": 0,
                "max_score": 0.0,
                "flips": 0,
                "final_state": 0,
                "band_means": None,
            }

        bsz, seq_len, _ = h2_norm.shape
        is_decode_step = (past_seen_tokens > 0 and seq_len == 1 and self._decode_batch_size == bsz)

        if not is_decode_step:
            # Prefill or fresh forward pass
            skip_tok0 = (past_seen_tokens == 0)
            b_amp, b_rel_drop, c_rep, b_hol_drop, next_u1, next_u2 = self.compute_token_bands(
                inputs_embeds,
                h1_pre,
                h1_norm,
                h2_pre,
                h2_norm,
                prev_u1=None,
                prev_u2=None,
                skip_first_token=skip_tok0,
            )
            valid_start = 1 if (skip_tok0 and seq_len > 1) else 0
            per_batch_feats, spans = self.extract_block_feature_matrix(
                inputs_embeds,
                h1_pre,
                h1_norm,
                h2_pre,
                h2_norm,
                block_size=self.block_size,
                skip_first_token=skip_tok0,
            )

            self._decode_batch_size = bsz
            self._decode_prev_u1 = next_u1
            self._decode_prev_u2 = next_u2
            self._decode_q = [0] * bsz
            self._decode_dwell = [0] * bsz
            self._decode_ring = [[] for _ in range(bsz)]
            self._session_latched_any = False
            self._session_max_score = 0.0

            ring_start = max(valid_start, seq_len - self.block_size)
            ring_packed = torch.stack(
                (
                    b_amp[:, ring_start:seq_len],
                    b_rel_drop[:, ring_start:seq_len],
                    c_rep[:, ring_start:seq_len],
                    b_hol_drop[:, ring_start:seq_len],
                ),
                dim=-1,
            ).cpu().tolist()
            for bi in range(bsz):
                for row in ring_packed[bi]:
                    self._decode_ring[bi].append([
                        float(row[0]),
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                    ])

            if not spans:
                return h2_norm, {
                    "enabled": True,
                    "latched_any": False,
                    "session_latched_any": False,
                    "latched_blocks": 0,
                    "total_blocks": 0,
                    "max_score": 0.0,
                    "session_max_score": 0.0,
                    "flips": 0,
                    "final_state": 0,
                    "band_means": None,
                }

            latched_any = False
            latched_blocks = 0
            total_blocks = 0
            max_score = 0.0
            total_flips = 0
            band_acc = [0.0, 0.0, 0.0, 0.0]
            band_cnt = [0, 0, 0, 0]
            latched_mask = None

            for bi in range(bsz):
                scores: List[float] = []
                for feat in per_batch_feats[bi]:
                    for j in range(4):
                        if not math.isnan(feat[j]):
                            band_acc[j] += feat[j]
                            band_cnt[j] += 1
                    sc = self.score_feature_vector(feat)
                    scores.append(sc)
                    if sc > max_score:
                        max_score = sc
                res = run_schmitt_state_machine(
                    scores,
                    theta_high=self.theta_high,
                    theta_low=self.theta_low,
                    dwell_min=self.dwell_min,
                    init_state=0,
                    init_dwell=0,
                )
                self._decode_q[bi] = int(res["final_state"])
                self._decode_dwell[bi] = int(res["final_dwell"])
                total_blocks += len(scores)
                latched_blocks += int(res["latched_count"])
                total_flips += int(res["flips"])
                if res["latched_any"]:
                    latched_any = True
                    if latched_mask is None:
                        latched_mask = torch.zeros((bsz, seq_len, 1), dtype=torch.bool, device=h2_norm.device)
                    for st, (s, e) in zip(res["states"], spans):
                        if st == 1:
                            latched_mask[bi, s:e, 0] = True

            band_means = {
                self.BAND_NAMES[j]: round(band_acc[j] / max(band_cnt[j], 1), 6) for j in range(4)
            }
            self._session_latched_any = bool(latched_any)
            self._session_max_score = float(max_score)
            telemetry = {
                "enabled": True,
                "latched_any": latched_any,
                "session_latched_any": self._session_latched_any,
                "latched_blocks": latched_blocks,
                "total_blocks": total_blocks,
                "max_score": round(max_score, 6),
                "session_max_score": round(self._session_max_score, 6),
                "flips": total_flips,
                "final_state": max(self._decode_q) if self._decode_q else 0,
                "band_means": band_means,
            }
            if not latched_any or latched_mask is None:
                return h2_norm, telemetry

            blended_pre = (1.0 - self.gamma) * h2_pre + self.gamma * h1_pre
            damped_norm = self._functional_rmsnorm(blended_pre, norm_weight, norm_eps)
            return torch.where(latched_mask, damped_norm, h2_norm), telemetry

        # Incremental T == 1 decode step using rolling block_size window
        b_amp, b_rel_drop, c_rep, b_hol_drop, next_u1, next_u2 = self.compute_token_bands(
            inputs_embeds,
            h1_pre,
            h1_norm,
            h2_pre,
            h2_norm,
            prev_u1=self._decode_prev_u1,
            prev_u2=self._decode_prev_u2,
            skip_first_token=False,
        )
        self._decode_prev_u1 = next_u1
        self._decode_prev_u2 = next_u2
        tok_packed = torch.stack(
            (b_amp[:, 0], b_rel_drop[:, 0], c_rep[:, 0], b_hol_drop[:, 0]), dim=-1
        ).cpu().tolist()

        latched_any = False
        latched_blocks = 0
        max_score = 0.0
        total_flips = 0
        latched_mask = None
        band_acc = [0.0, 0.0, 0.0, 0.0]
        band_cnt = [0, 0, 0, 0]

        for bi in range(bsz):
            row = tok_packed[bi]
            tok_feat = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
            ring = self._decode_ring[bi]
            ring.append(tok_feat)
            if len(ring) > self.block_size:
                del ring[0]
            mean_feat = self._aggregate_ring_rows(ring)
            for j in range(4):
                if not math.isnan(mean_feat[j]):
                    band_acc[j] += mean_feat[j]
                    band_cnt[j] += 1
            sc = self.score_feature_vector(mean_feat)
            if sc > max_score:
                max_score = sc
            res = run_schmitt_state_machine(
                [sc],
                theta_high=self.theta_high,
                theta_low=self.theta_low,
                dwell_min=self.dwell_min,
                init_state=self._decode_q[bi],
                init_dwell=self._decode_dwell[bi],
            )
            self._decode_q[bi] = int(res["final_state"])
            self._decode_dwell[bi] = int(res["final_dwell"])
            total_flips += int(res["flips"])
            if res["states"][0] == 1:
                latched_any = True
                latched_blocks += 1
                if latched_mask is None:
                    latched_mask = torch.zeros((bsz, 1, 1), dtype=torch.bool, device=h2_norm.device)
                latched_mask[bi, 0, 0] = True

        self._session_latched_any = bool(self._session_latched_any or latched_any)
        self._session_max_score = max(float(self._session_max_score), float(max_score))
        telemetry = {
            "enabled": True,
            "latched_any": latched_any,
            "session_latched_any": self._session_latched_any,
            "latched_blocks": latched_blocks,
            "total_blocks": bsz,
            "max_score": round(max_score, 6),
            "session_max_score": round(self._session_max_score, 6),
            "flips": total_flips,
            "final_state": max(self._decode_q) if self._decode_q else 0,
            "band_means": {self.BAND_NAMES[j]: round(band_acc[j] / max(band_cnt[j], 1), 6) for j in range(4)},
        }
        if not latched_any or latched_mask is None:
            return h2_norm, telemetry

        blended_pre = (1.0 - self.gamma) * h2_pre + self.gamma * h1_pre
        damped_norm = self._functional_rmsnorm(blended_pre, norm_weight, norm_eps)
        return torch.where(latched_mask, damped_norm, h2_norm), telemetry


class NanbeigeMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.rem_gateup = _make_rem_projector(config, self.hidden_size)
        self.rem_down = _make_rem_projector(config, self.intermediate_size)
        self.gate_proj = _make_nanbeige_linear(config, self.hidden_size, self.intermediate_size, False, "gate_proj")
        self.up_proj = _make_nanbeige_linear(config, self.hidden_size, self.intermediate_size, False, "up_proj")
        self.down_proj = _make_nanbeige_linear(config, self.intermediate_size, self.hidden_size, False, "down_proj")
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.rem_gateup is not None:
            x = self.rem_gateup(x)
        if self.config.pretraining_tp > 1:
            slice = self.intermediate_size // self.config.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1
            )
            up_proj = torch.cat([F.linear(x, up_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.config.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            inter = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
            if self.rem_down is not None:
                inter = self.rem_down(inter)
            down_proj = self.down_proj(inter)

        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class NanbeigeAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: NanbeigeConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        self.rem_qkv = _make_rem_projector(config, self.hidden_size)
        self.rem_o = _make_rem_projector(config, self.num_heads * self.head_dim)
        self.q_proj = _make_nanbeige_linear(config, self.hidden_size, self.num_heads * self.head_dim, config.attention_bias, "q_proj")
        self.k_proj = _make_nanbeige_linear(config, self.hidden_size, self.num_key_value_heads * self.head_dim, config.attention_bias, "k_proj")
        self.v_proj = _make_nanbeige_linear(config, self.hidden_size, self.num_key_value_heads * self.head_dim, config.attention_bias, "v_proj")
        self.o_proj = _make_nanbeige_linear(config, self.num_heads * self.head_dim, self.hidden_size, config.attention_bias, "o_proj")
        self._init_rope()

    def _init_rope(self):
        rope_scaling = self.config.rope_scaling
        scaling_type = (
            rope_scaling.get("type", rope_scaling.get("rope_type", "default"))
            if rope_scaling is not None else "default"
        )
        if scaling_type == "default":
            self.rotary_emb = NanbeigeRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_factor = rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = NanbeigeLinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = NanbeigeDynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            if self.rem_qkv is not None:
                hidden_states = self.rem_qkv(hidden_states)
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        past_key_value = getattr(self, "past_key_value", past_key_value)
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            cache_layer_idx = kwargs.get("cache_layer_idx", self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, cache_layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split((self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split((self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            if self.rem_o is not None:
                attn_output = self.rem_o(attn_output)
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class NanbeigeFlashAttention2(NanbeigeAttention):
    """
    Nanbeige flash attention module. This module inherits from `NanbeigeAttention` as the weights of the module stays
    untouched. The only required change would be on the forward pass where it needs to correctly call the public API of
    flash attention and deal with padding tokens in case the input contains any of them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        if self.rem_qkv is not None:
            hidden_states = self.rem_qkv(hidden_states)
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        past_key_value = getattr(self, "past_key_value", past_key_value)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            cache_layer_idx = kwargs.get("cache_layer_idx", self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, cache_layer_idx, cache_kwargs)

        # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
        # to be able to avoid many of these transpose/reshape/view.
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in the correct dtype just to be sure everything works as expected.
        # This might slowdown training & inference so it is recommended to not cast the LayerNorms
        # in fp32. (NanbeigeRMSNorm handles it correctly)

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            # Handle the case where the model is quantized
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype if hasattr(self.q_proj, "weight") else torch.bfloat16

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        ulysses_sp_size = _get_ulysses_sp_size()
        attention_position_ids = position_ids
        if ulysses_sp_size > 1:
            if attention_mask is not None:
                raise NotImplementedError(
                    "Nanbeige Ulysses attention currently expects the FSDP remove-padding path "
                    "with attention_mask=None."
                )
            if position_ids is None:
                raise NotImplementedError("Nanbeige Ulysses attention requires position_ids.")
            if use_cache or past_key_value is not None:
                raise NotImplementedError("Nanbeige Ulysses attention does not support KV cache.")
            if self.num_heads % ulysses_sp_size != 0:
                raise ValueError(
                    f"num_attention_heads {self.num_heads} must be divisible by "
                    f"ulysses_sequence_parallel_size {ulysses_sp_size}."
                )
            if self.num_key_value_heads % ulysses_sp_size != 0:
                raise ValueError(
                    f"num_key_value_heads {self.num_key_value_heads} must be divisible by "
                    f"ulysses_sequence_parallel_size {ulysses_sp_size} for Nanbeige Ulysses attention."
                )

            query_states = gather_seq_scatter_heads(query_states, seq_dim=1, head_dim=2)
            key_states = gather_seq_scatter_heads(key_states, seq_dim=1, head_dim=2)
            value_states = gather_seq_scatter_heads(value_states, seq_dim=1, head_dim=2)
            attention_query_length = query_states.size(1)

            # HF FA2 uses position_ids to recover varlen boundaries after remove-padding.
            # After Ulysses gathers full sequence tokens for each head shard, position_ids
            # must be gathered to the same full sequence length.
            position_ids_list = [torch.empty_like(position_ids) for _ in range(ulysses_sp_size)]
            torch.distributed.all_gather(
                position_ids_list,
                position_ids,
                group=get_ulysses_sequence_parallel_group(),
            )
            attention_position_ids = torch.cat(position_ids_list, dim=-1)
        else:
            attention_query_length = q_len

        attn_output = self._flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            attention_query_length,
            dropout=dropout_rate,
            position_ids=attention_position_ids,
        )

        if ulysses_sp_size > 1:
            attn_output = gather_heads_scatter_seq(attn_output, seq_dim=1, head_dim=2)

        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim).contiguous()
        if self.rem_o is not None:
            attn_output = self.rem_o(attn_output)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length,
        dropout=0.0,
        softmax_scale=None,
        position_ids=None,
    ):
        """
        Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
        first unpad the input, then computes the attention scores and pad the final attention scores.

        Args:
            query_states (`torch.Tensor`):
                Input query states to be passed to Flash Attention API
            key_states (`torch.Tensor`):
                Input key states to be passed to Flash Attention API
            value_states (`torch.Tensor`):
                Input value states to be passed to Flash Attention API
            attention_mask (`torch.Tensor`):
                The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
                position of padding tokens and 1 for the position of non-padding tokens.
            dropout (`float`):
                Attention dropout
            softmax_scale (`float`, *optional*):
                The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        """
        _log_fa2_packing_debug(self, attention_mask, query_length, position_ids)
        return _hf_flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            query_length,
            is_causal=self.is_causal,
            dropout=dropout,
            position_ids=position_ids,
            softmax_scale=softmax_scale,
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )

    def _upad_input(self, query_layer, key_layer, value_layer, attention_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim), indices_k
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )  # There is a memcpy here, that is very bad.
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            # The -q_len: slice assumes left padding.
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(query_layer, attention_mask)

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


class NanbeigeSdpaAttention(NanbeigeAttention):
    """
    Nanbeige attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `NanbeigeAttention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from NanbeigeAttention.forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
            logger.warning_once(
                "NanbeigeModel is using NanbeigeSdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        bsz, q_len, _ = hidden_states.size()

        if self.rem_qkv is not None:
            hidden_states = self.rem_qkv(hidden_states)
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # In case static cache is used, it is an instance attribute.
        past_key_value = getattr(self, "past_key_value", past_key_value)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            cache_layer_idx = kwargs.get("cache_layer_idx", self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, cache_layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = causal_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and causal_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # PyTorch SDPA `is_causal=True` uses a top-left triangular mask; when q_len > 1 and kv_len > q_len
        # (e.g. chunked prefill or multi-turn continuation without an explicit 4D mask), use lower-right masking.
        kv_len = key_states.shape[-2]
        use_is_causal = causal_mask is None and q_len > 1 and kv_len == q_len
        if causal_mask is None and q_len > 1 and kv_len > q_len:
            if causal_lower_right is not None:
                causal_mask = causal_lower_right(q_len, kv_len)
            else:
                past_mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=query_states.device)
                past_mask[:, kv_len - q_len :] = torch.tril(past_mask[:, kv_len - q_len :])
                causal_mask = past_mask

        # In case we are not compiling, we may set `causal_mask` to None, which is required to dispatch to SDPA's Flash Attention 2 backend, rather
        # relying on the `is_causal` argument.
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=use_is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.num_heads * self.head_dim)

        if self.rem_o is not None:
            attn_output = self.rem_o(attn_output)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


class NanbeigeLoopAttention(nn.Module):
    """Parameter-free dispatch with a distinct KV cache index for each loop."""

    def __init__(self, config: NanbeigeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.scaling = config.head_dim ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = True

    def forward(self, query, key, value, attention_mask=None, **kwargs):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        return attention_interface(
            self, query, key, value, attention_mask, scaling=self.scaling, **kwargs
        )


class NanbeigeVllmAttention(NanbeigeAttention):
    def __init__(self, config: NanbeigeConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.loop_attns = nn.ModuleList(
            [
                NanbeigeLoopAttention(config, loop_idx * config.num_physical_layers + layer_idx)
                for loop_idx in range(_get_num_loops(config))
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        loop_idx: int = 0,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape
        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        attn_output, attn_weights = self.loop_attns[loop_idx](
            query_states, key_states, value_states, attention_mask, **kwargs
        )
        attn_output = self.o_proj(attn_output.reshape(bsz, q_len, -1))
        return attn_output, attn_weights, None


class NanbeigeSGLangAttention(NanbeigeAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        forward_batch = kwargs.get("forward_batch")
        attention_instances = kwargs.get("attention_instances")
        if forward_batch is None or attention_instances is None:
            raise ValueError("Nanbeige SGLang attention requires forward_batch and attention_instances.")
        if use_cache or past_key_value is not None:
            raise ValueError("Nanbeige SGLang attention expects SGLang to manage KV cache externally.")

        bsz, q_len, _ = hidden_states.size()
        if bsz != 1:
            raise ValueError("Nanbeige SGLang attention only supports the single-batch SGLang execution path.")

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        local_num_heads = query_states.shape[-1] // self.head_dim
        local_num_key_value_heads = key_states.shape[-1] // self.head_dim
        if (
            query_states.shape[-1] % self.head_dim != 0
            or key_states.shape[-1] % self.head_dim != 0
            or value_states.shape[-1] % self.head_dim != 0
        ):
            raise ValueError("Nanbeige SGLang attention projection size must be divisible by head_dim.")

        query_states = query_states.view(bsz, q_len, local_num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, local_num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, local_num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        attn_output, attn_weights = ALL_ATTENTION_FUNCTIONS["sglang"](
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            forward_batch=forward_batch,
            attention_instances=attention_instances,
        )
        attn_output = attn_output.reshape(bsz, q_len, local_num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, None


NANBEIGE_ATTENTION_CLASSES = {
    "eager": NanbeigeAttention,
    "flash_attention_2": NanbeigeFlashAttention2,
    "sdpa": NanbeigeSdpaAttention,
    "sglang": NanbeigeSGLangAttention,
    "vllm": NanbeigeVllmAttention,
}


class NanbeigeDecoderLayer(nn.Module):
    def __init__(self, config: NanbeigeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = NANBEIGE_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)

        self.mlp = NanbeigeMLP(config)
        self.input_layernorm = NanbeigeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = NanbeigeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


class NanbeigeLoopDecoderLayer(nn.Module):
    """Expose each loop step to backend hooks without registering shared weights twice."""

    def __init__(self, loop_idx: int):
        super().__init__()
        self.loop_idx = loop_idx

    def forward(self, hidden_states: torch.Tensor, decoder_layer: nn.Module, **kwargs):
        return decoder_layer(hidden_states, loop_idx=self.loop_idx, **kwargs)


NANBEIGE_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`NanbeigeConfig`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Nanbeige Model outputting raw hidden-states without any specific head on top.",
    NANBEIGE_START_DOCSTRING,
)
class NanbeigePreTrainedModel(PreTrainedModel):
    config_class = NanbeigeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["NanbeigeDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_attention_backend = True

    @classmethod
    def is_backend_compatible(cls):
        return True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, NanbeigeRotaryEmbedding):
            module.reset_parameters()

    def _setup_cache(self, cache_cls, max_batch_size, max_cache_len: Optional[int] = None):
        if self.config._attn_implementation == "flash_attention_2" and cache_cls == StaticCache:
            raise ValueError(
                "`static` cache implementation is not compatible with `attn_implementation==flash_attention_2` "
                "make sure to use `sdpa` in the mean time, and open an issue at https://github.com/huggingface/transformers"
            )

        for layer in self.model.layers:
            device = layer.input_layernorm.weight.device
            if hasattr(self.config, "_pre_quantization_dtype"):
                dtype = self.config._pre_quantization_dtype
            else:
                dtype = layer.self_attn.o_proj.weight.dtype if hasattr(layer.self_attn.o_proj, "weight") else layer.input_layernorm.weight.dtype
            layer.self_attn.past_key_value = cache_cls(
                self.config, max_batch_size, max_cache_len, device=device, dtype=dtype
            )

    def _reset_cache(self):
        for layer in self.model.layers:
            layer.self_attn.past_key_value = None


NANBEIGE_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance;
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence. Contrarily to `position_ids`,
            this tensor is not affected by padding. It is used to update the cache in the correct position and to infer
            the complete sequence length.
"""


@add_start_docstrings(
    "The bare Nanbeige Model outputting raw hidden-states without any specific head on top.",
    NANBEIGE_START_DOCSTRING,
)
class NanbeigeModel(NanbeigePreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`NanbeigeDecoderLayer`]

    Args:
        config: NanbeigeConfig
    """

    def __init__(self, config: NanbeigeConfig):
        super().__init__(config)
        if not getattr(config, "base_model_tp_plan", None):
            config.base_model_tp_plan = _NANBEIGE_SGLANG_TP_PLAN
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        num_physical_layers = config.num_hidden_layers
        if config._attn_implementation == "vllm":
            # vLLM may probe and build using the same config; expansion must be idempotent.
            num_physical_layers = getattr(config, "num_physical_layers", config.num_hidden_layers)
            config.num_physical_layers = num_physical_layers
            config.num_hidden_layers = num_physical_layers * _get_num_loops(config)
        self.layers = nn.ModuleList(
            [NanbeigeDecoderLayer(config, layer_idx) for layer_idx in range(num_physical_layers)]
        )
        self.norm = NanbeigeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        scfg = getattr(config, "schmitt_guard_config", None)
        self.schmitt_guard = SchmittMultiBandLoopGuard(scfg) if isinstance(scfg, dict) else None
        self.last_schmitt_telemetry = None
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

        if config._attn_implementation == "vllm":
            self.loop_layers = nn.ModuleList(
                NanbeigeLoopDecoderLayer(loop_idx)
                for loop_idx in range(_get_num_loops(config))
                for _ in range(num_physical_layers)
            )
            # Backends index logical decoder steps; parameters stay in self.layers.
            self._pp_plan = {
                "embed_tokens": (["input_ids"], ["inputs_embeds"]),
                "loop_layers": (["hidden_states"], ["hidden_states"]),
                "norm": (["hidden_states"], ["hidden_states"]),
            }

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(NANBEIGE_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if self.config._attn_implementation in ("vllm", "sglang"):
            # Inference backends manage paged KV cache and token positions externally.
            use_cache = False
            past_key_values = None

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Determine loop configuration
        num_loops = _get_num_loops(self.config)

        past_seen_tokens = 0
        return_legacy_cache = False
        if use_cache:  # kept for BC (cache positions)
            if not isinstance(past_key_values, Cache):
                if past_key_values is not None:
                    return_legacy_cache = True
                    if hasattr(DynamicCache, "from_legacy_cache"):
                        past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                    else:
                        raise ValueError(
                            "Legacy tuple `past_key_values` is not supported in this version of `transformers`; "
                            "pass a `Cache` instance or `None`."
                        )
                else:
                    past_key_values = DynamicCache()
            if (
                isinstance(past_key_values, DynamicCache)
                and hasattr(past_key_values, "layers")
                and getattr(past_key_values, "layer_class_to_replicate", None) is None
                and DynamicLayer is not None
            ):
                total_cache_layers = num_loops * len(self.layers)
                if len(past_key_values.layers) < total_cache_layers:
                    past_key_values.layers.extend(
                        DynamicLayer() for _ in range(total_cache_layers - len(past_key_values.layers))
                    )
            past_seen_tokens = past_key_values.get_seq_length()

        if cache_position is None:
            if isinstance(past_key_values, StaticCache):
                raise ValueError("cache_position is a required argument when using StaticCache.")
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(attention_mask, inputs_embeds, cache_position, past_seen_tokens)

        # embed positions
        hidden_states = inputs_embeds

        all_loop_outputs = []
        all_loop_pre_norm = []
        # Variables to store outputs from the LAST loop for return (to maintain API compatibility)
        last_loop_all_hidden_states = None
        last_loop_all_self_attns = None
        last_loop_next_decoder_cache = None

        for loop_idx in range(num_loops):
            # Reset accumulation variables for this loop
            current_loop_all_hidden_states = () if output_hidden_states else None
            current_loop_all_self_attns = () if output_attentions else None
            current_loop_next_decoder_cache = None

            # Run decoder layers
            for layer_idx, decoder_layer in enumerate(self.layers):
                if output_hidden_states:
                    current_loop_all_hidden_states += (hidden_states,)

                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                        decoder_layer.__call__,
                        hidden_states,
                        causal_mask,
                        position_ids,
                        past_key_values,
                        output_attentions,
                        use_cache,
                        cache_position,
                    )
                else:
                    layer_forward = decoder_layer
                    layer_kwargs = kwargs
                    if self.config._attn_implementation == "vllm":
                        layer_forward = self.loop_layers[loop_idx * len(self.layers) + layer_idx]
                        layer_kwargs = {**kwargs, "decoder_layer": decoder_layer}
                    elif use_cache and self.config._attn_implementation != "sglang":
                        layer_kwargs = {**kwargs, "cache_layer_idx": loop_idx * len(self.layers) + layer_idx}
                    layer_outputs = layer_forward(
                        hidden_states,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        **layer_kwargs,
                    )

                hidden_states = layer_outputs[0]

                if use_cache:
                    current_loop_next_decoder_cache = layer_outputs[2 if output_attentions else 1]

                if output_attentions:
                    current_loop_all_self_attns += (layer_outputs[1],)

            # Capture pre-norm hidden state for Dual-Loop runtime guard
            if self.schmitt_guard is not None:
                all_loop_pre_norm.append(hidden_states)

            # Post-layer normalization
            if not getattr(self.config, "skip_loop_final_norm", False):
                hidden_states = self.norm(hidden_states)
            current_loop_hidden_states = hidden_states

            # Add hidden states from the last decoder layer
            if output_hidden_states:
                current_loop_all_hidden_states += (current_loop_hidden_states,)

            # Collect output for this loop
            all_loop_outputs.append(current_loop_hidden_states)

            # Update last loop info
            last_loop_all_hidden_states = current_loop_all_hidden_states
            last_loop_all_self_attns = current_loop_all_self_attns
            last_loop_next_decoder_cache = current_loop_next_decoder_cache

        if getattr(self.config, "skip_loop_final_norm", False):
            hidden_states = self.norm(hidden_states)
            all_loop_outputs[-1] = hidden_states
            if output_hidden_states and last_loop_all_hidden_states is not None:
                last_loop_all_hidden_states = last_loop_all_hidden_states[:-1] + (hidden_states,)

        # If we have multiple loops, we only want to return the result of the LAST loop.
        # This simplifies the API and ensures compatibility with standard HuggingFace pipelines.

        final_hidden_states = all_loop_outputs[-1]
        if self.schmitt_guard is not None and num_loops >= 2 and len(all_loop_pre_norm) >= 2:
            final_hidden_states, telemetry = self.schmitt_guard(
                inputs_embeds=inputs_embeds,
                h1_pre=all_loop_pre_norm[0],
                h1_norm=all_loop_outputs[0],
                h2_pre=all_loop_pre_norm[-1],
                h2_norm=final_hidden_states,
                norm_weight=self.norm.weight,
                norm_eps=self.norm.variance_epsilon,
                past_seen_tokens=past_seen_tokens,
            )
            self.last_schmitt_telemetry = telemetry

        next_cache = None
        if use_cache:
            next_cache = last_loop_next_decoder_cache
            if return_legacy_cache and isinstance(next_cache, Cache) and hasattr(next_cache, "to_legacy_cache"):
                next_cache = next_cache.to_legacy_cache()

        if not return_dict:
            return tuple(v for v in [final_hidden_states, next_cache, last_loop_all_hidden_states, last_loop_all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=final_hidden_states,
            past_key_values=next_cache,
            hidden_states=last_loop_all_hidden_states,
            attentions=last_loop_all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_seen_tokens: int,
    ):
        if self.config._attn_implementation in ("sglang", "vllm"):
            return None

        # TODO: As of torch==2.2.0, the `attention_mask` passed to the model in `generate` is 2D and of dynamic length even when the static
        # KV cache is used. This is an issue for torch.compile which then recaptures cudagraphs at each decode steps due to the dynamic shapes.
        # (`recording cudagraph tree for symint key 13`, etc.), which is VERY slow. A workaround is `@torch.compiler.disable`, but this prevents using
        # `fullgraph=True`. See more context in https://github.com/huggingface/transformers/pull/29114

        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        if self.config._attn_implementation == "sdpa":
            # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument,
            # in order to dispatch on Flash Attention 2.
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask, inputs_embeds=input_tensor, past_key_values_length=past_seen_tokens
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if hasattr(getattr(self.layers[0], "self_attn", {}), "past_key_value"):  # static cache
            target_length = self.config.max_position_embeddings
        else:  # dynamic cache
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(input_tensor.shape[0], 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            if attention_mask.dim() == 2:
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[..., :mask_length].eq(0.0) * attention_mask[:, None, None, :].eq(0.0)
                causal_mask[..., :mask_length] = causal_mask[..., :mask_length].masked_fill(padding_mask, min_dtype)
            elif attention_mask.dim() == 4:
                # backwards compatibility: we allow passing a 4D attention mask shorter than the input length with
                # cache. In that case, the 4D attention mask attends to the newest tokens only.
                if attention_mask.shape[-2] < cache_position[0] + sequence_length:
                    offset = cache_position[0]
                else:
                    offset = 0
                mask_shape = attention_mask.shape
                mask_slice = (attention_mask.eq(0.0)).to(dtype=dtype) * min_dtype
                causal_mask[
                    : mask_shape[0], : mask_shape[1], offset : mask_shape[2] + offset, : mask_shape[3]
                ] = mask_slice

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type == "cuda"
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask


class NanbeigeForCausalLM(NanbeigePreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = NanbeigeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(NANBEIGE_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        # Only compute necessary logits when generating or evaluating tail tokens (avoids multi-GB logits OOM at 32K-131K).
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]

        # Standard path (used for both loop and non-loop now, as we only return the last state)
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, cache_position=None, **kwargs
    ):
        # With static cache, the `past_key_values` is None
        # TODO joao: standardize interface for the different Cache classes and remove of this if
        has_static_cache = False
        if past_key_values is None:
            past_key_values = getattr(getattr(self.model.layers[0], "self_attn", {}), "past_key_value", None)
            has_static_cache = past_key_values is not None

        past_length = 0
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                past_length = cache_position[0] if cache_position is not None else past_key_values.get_seq_length()
                raw_max_length = past_key_values.get_max_length() if hasattr(past_key_values, "get_max_length") else None
                if raw_max_length is not None and raw_max_length < 0:
                    raw_max_length = None
                max_cache_length = (
                    torch.tensor(raw_max_length, device=input_ids.device) if raw_max_length is not None else None
                )
                cache_length = past_length if max_cache_length is None else torch.min(max_cache_length, past_length)
            # TODO joao: remove this `else` after `generate` prioritizes `Cache` objects
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusively passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
        if position_ids is not None and past_key_values is not None and past_length > 0:
            position_ids = position_ids[..., -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and (past_key_values is None or past_length == 0):
            model_inputs = {"inputs_embeds": inputs_embeds}
            input_length = position_ids.shape[-1] if position_ids is not None else inputs_embeds.shape[1]
        else:
            # The `contiguous()` here is necessary to have a static stride during decoding. torchdynamo otherwise
            # recompiles graphs as the stride of the inputs is a guard. Ref: https://github.com/huggingface/transformers/pull/29114
            # TODO: use `next_tokens` directly instead.
            model_inputs = {"input_ids": input_ids.contiguous()}
            input_length = position_ids.shape[-1] if position_ids is not None else input_ids.shape[-1]

        if cache_position is None:
            device = inputs_embeds.device if "inputs_embeds" in model_inputs else input_ids.device
            cache_position = torch.arange(past_length, past_length + input_length, device=device)
        else:
            cache_position = cache_position[-input_length:]

        if has_static_cache:
            past_key_values = None

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        if "logits_to_keep" in kwargs:
            model_inputs["logits_to_keep"] = kwargs["logits_to_keep"]
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        if isinstance(past_key_values, Cache):
            past_key_values.reorder_cache(beam_idx)
            return past_key_values
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past


@add_start_docstrings(
    """
    The Nanbeige Model transformer with a sequence classification head on top (linear layer).

    [`NanbeigeForSequenceClassification`] uses the last token in order to do the classification, as other causal models
    (e.g. GPT-2) do.

    Since it does classification on the last token, it requires to know the position of the last token. If a
    `pad_token_id` is defined in the configuration, it finds the last token that is not a padding token in each row. If
    no `pad_token_id` is defined, it simply takes the last value in each row of the batch. Since it cannot guess the
    padding tokens when `inputs_embeds` are passed instead of `input_ids`, it does the same (take the last value in
    each row of the batch).
    """,
    NANBEIGE_START_DOCSTRING,
)
class NanbeigeForSequenceClassification(NanbeigePreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = NanbeigeModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(NANBEIGE_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        logits = self.score(hidden_states)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                # if no pad token found, use modulo instead of reverse indexing for ONNX compatibility
                sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
                sequence_lengths = sequence_lengths.to(logits.device)
            else:
                sequence_lengths = -1

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(pooled_logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(pooled_logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(pooled_logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(pooled_logits, labels)
        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


@add_start_docstrings(
    """
    The Nanbeige Model transformer with a span classification head on top for extractive question-answering tasks like
    SQuAD (a linear layer on top of the hidden-states output to compute `span start logits` and `span end logits`).
    """,
    NANBEIGE_START_DOCSTRING,
)
class NanbeigeForQuestionAnswering(NanbeigePreTrainedModel):
    base_model_prefix = "transformer"

    # Copied from transformers.models.bloom.modeling_bloom.BloomForQuestionAnswering.__init__ with Bloom->Nanbeige
    def __init__(self, config):
        super().__init__(config)
        self.transformer = NanbeigeModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.embed_tokens

    def set_input_embeddings(self, value):
        self.transformer.embed_tokens = value

    @add_start_docstrings_to_model_forward(NANBEIGE_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        start_positions: Optional[torch.LongTensor] = None,
        end_positions: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, QuestionAnsweringModelOutput]:
        r"""
        start_positions (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for position (index) of the start of the labelled span for computing the token classification loss.
            Positions are clamped to the length of the sequence (`sequence_length`). Position outside of the sequence
            are not taken into account for computing the loss.
        end_positions (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for position (index) of the end of the labelled span for computing the token classification loss.
            Positions are clamped to the length of the sequence (`sequence_length`). Position outside of the sequence
            are not taken into account for computing the loss.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.transformer(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = outputs[0]

        logits = self.qa_outputs(sequence_output)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1).contiguous()
        end_logits = end_logits.squeeze(-1).contiguous()

        total_loss = None
        if start_positions is not None and end_positions is not None:
            # If we are on multi-GPU, split add a dimension
            if len(start_positions.size()) > 1:
                start_positions = start_positions.squeeze(-1).to(start_logits.device)
            if len(end_positions.size()) > 1:
                end_positions = end_positions.squeeze(-1).to(end_logits.device)
            # sometimes the start/end positions are outside our model inputs, we ignore these terms
            ignored_index = start_logits.size(1)
            start_positions = start_positions.clamp(0, ignored_index)
            end_positions = end_positions.clamp(0, ignored_index)

            loss_fct = CrossEntropyLoss(ignore_index=ignored_index)
            start_loss = loss_fct(start_logits, start_positions)
            end_loss = loss_fct(end_logits, end_positions)
            total_loss = (start_loss + end_loss) / 2

        if not return_dict:
            output = (start_logits, end_logits) + outputs[2:]
            return ((total_loss,) + output) if total_loss is not None else output

        return QuestionAnsweringModelOutput(
            loss=total_loss,
            start_logits=start_logits,
            end_logits=end_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
