# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.platforms import current_platform

from ..configs import ErgoConfig

# Below this many rows GEMM-RS is no faster than `wo` + reduce-scatter.
_GEMM_RS_MIN_ROWS = 768


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
        gemm_rs: bool = False,
    ) -> None:
        """With `gemm_rs`, `wo` runs fused with the sequence-parallel
        reduce-scatter when the GEMM-RS kernel can run it."""
        super().__init__()
        self.head_dim = config.head_dim
        self.sequence_parallel = sequence_parallel
        self.eps = config.rms_norm_eps
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        self.gemm_rs = None
        if gemm_rs:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            kernel = get_gemm_rs_ar()
            if kernel.can_run(self.wo):
                self.gemm_rs = kernel
            else:
                kernel.warn_incompatible_projection()
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                # fp32 cos/sin and rotation, as in the reference implementation.
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )
        # The QK-norm/RoPE kernel can also write K/V to the cache and, for an
        # FP8 KV cache, emit the FP8 query the attention layer would otherwise
        # quantize separately.
        backend = self.attn.attn_backend
        self.fuse_kv_insert = (
            backend.supports_kv_cache_update_bypass
            and not backend.forward_includes_kv_cache_update
            and self.attn.kv_cache_dtype
            in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2")
            and get_current_vllm_config().parallel_config.decode_context_parallel_size
            == 1
        )
        self.attn.kv_cache_update_bypass = self.fuse_kv_insert
        query_quant = self.attn.query_quant
        self.fp8_query = (
            self.fuse_kv_insert
            and query_quant is not None
            and query_quant.group_shape.is_per_tensor()
        )
        # Up to this many rows the tcgen05 kernel runs wqkv and the norm/RoPE/
        # insert in one launch (0: off); the cache layout is checked at the
        # first call with a cache.
        self.tcgen05_rows = 0
        if (
            self.fuse_kv_insert
            and current_platform.is_device_capability_family(100)
            # It writes an E4M3 cache.
            and self.attn.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            and isinstance(self.wqkv.quant_method, UnquantizedLinearMethod)
            and self.wqkv.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from .ops import qkv_tcgen05

            self.tcgen05_rows = qkv_tcgen05.max_rows(
                self.wqkv.num_heads + 2 * self.wqkv.num_kv_heads
            )
        self.tcgen05_inv_scales: list[float] | None = None
        self.tcgen05_layout_checked = False

    def forward(
        self, positions: torch.Tensor, x: torch.Tensor, sequence_parallel: bool
    ) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards."""
        if sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        if self.tcgen05_rows and self.tcgen05_inv_scales is None:
            self._tcgen05_prepare(x.device)
        q = None
        if (
            0 < x.shape[0] <= self.tcgen05_rows
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
        ):
            q = self._tcgen05_qkv(x, positions)
        if q is not None:
            output = self.attn(q, None, None, output_dtype=x.dtype)
        elif self.fuse_kv_insert:
            qkv, _ = self.wqkv(x)
            q = self._qk_norm_rope_kv_insert(qkv, positions)
            output = self.attn(q, None, None, output_dtype=x.dtype)
        else:
            qkv, _ = self.wqkv(x)
            rope = self.rotary_emb
            ops.fused_qk_norm_rope(
                qkv,
                self.wqkv.num_heads,
                self.wqkv.num_kv_heads,
                self.wqkv.num_kv_heads,
                self.head_dim,
                self.eps,
                self.q_norm.weight,
                self.k_norm.weight,
                None if rope is None else rope.cos_sin_cache,
                False,
                None if rope is None else positions,
            )
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            output = self.attn(q, k, v)
        if (
            sequence_parallel
            and self.gemm_rs is not None
            and output.shape[0] >= _GEMM_RS_MIN_ROWS
            and self.gemm_rs.should_run(output)
        ):
            return self.gemm_rs.apply(output, self.wo)
        output, _ = self.wo(output)
        if sequence_parallel:
            return sp_reduce_scatter(output)
        # `wo` leaves the reduction to us when sequence parallelism may run.
        return (
            tensor_model_parallel_all_reduce(output)
            if self.sequence_parallel
            else output
        )

    def _tcgen05_prepare(self, device: torch.device) -> None:
        """At the first forward (eager: the profile run), compile every row
        count's variant, never during graph capture or serving, and take the
        FP32 reciprocals of the fixed scales, as the stock op: (k, v, q)."""
        from .ops import qkv_tcgen05

        attn = self.attn
        n, k = self.wqkv.weight.shape
        qkv_tcgen05.prepare(
            range(1, self.tcgen05_rows + 1),
            n // self.head_dim,
            k,
            device,
            kv_fp8=(attn.kv_cache_dtype.startswith("fp8"),),
            q_fp8=(self.fp8_query,),
        )
        scales = (attn._k_scale_float, attn._v_scale_float, attn._q_scale_float)
        self.tcgen05_inv_scales = (
            1 / torch.tensor(scales, dtype=torch.float32)
        ).tolist()

    def _tcgen05_qkv(
        self, x: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | None:
        """Wqkv + `_qk_norm_rope_kv_insert` in one tcgen05 kernel (bitwise the
        GEMM + fused_qk_norm_rope + cache insert), or None when it cannot run
        this call: no slots (profiling) or an unsupported layer."""
        from .ops import qkv_tcgen05

        attn, rope = self.attn, self.rotary_emb
        kv_fp8 = attn.kv_cache_dtype.startswith("fp8")
        _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        if slot_mapping is None or kv_cache.numel() == 0:
            return None
        cos_sin = None if rope is None else rope.cos_sin_cache
        if not self.tcgen05_layout_checked:
            self.tcgen05_layout_checked = True
            if qkv_tcgen05.unsupported(self.wqkv.weight, kv_cache, cos_sin):
                self.tcgen05_rows = 0
                return None
        inv_k, inv_v, inv_q = self.tcgen05_inv_scales
        q = x.new_empty(
            (x.shape[0], self.q_size),
            dtype=torch.float8_e4m3fn if self.fp8_query else x.dtype,
        )
        return qkv_tcgen05.fused_ergo_qkv_tiled(
            x,
            self.wqkv.weight,
            self.q_norm.weight,
            self.k_norm.weight,
            positions,
            cos_sin,
            slot_mapping,
            kv_cache,
            q,
            self.eps,
            (inv_k, inv_v) if kv_fp8 else (1.0, 1.0),
            inv_q_scale=inv_q if self.fp8_query else None,
        )

    def _qk_norm_rope_kv_insert(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Norm and rotate q/k in place, write k/v to the cache, and return the
        query: FP8 when the attention backend takes one."""
        attn, rope = self.attn, self.rotary_emb
        _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        # No slots during profiling: norm and rotate only.
        insert = slot_mapping is not None and kv_cache.numel() > 0
        q_fp8 = (
            qkv.new_empty((qkv.shape[0], self.q_size), dtype=torch.float8_e4m3fn)
            if self.fp8_query
            else None
        )
        ops.fused_muse_spark_qknorm_rope_kv_insert(
            qkv,
            positions,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.eps,
            cos_sin_cache=None if rope is None else rope.cos_sin_cache,
            rotary_dim=0 if rope is None else self.head_dim,
            slot_mapping=slot_mapping if insert else None,
            kv_cache=kv_cache if insert else None,
            block_size=kv_cache.shape[2] if insert else 0,
            kv_cache_dtype=attn.kv_cache_dtype,
            k_scale=attn._k_scale,
            v_scale=attn._v_scale,
            q_fp8_out=q_fp8,
            q_scale=None if q_fp8 is None else attn._q_scale,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
        )
        return qkv[:, : self.q_size] if q_fp8 is None else q_fp8
