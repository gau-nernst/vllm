# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M BF16 GEMM y[m, n] = x[m, k] @ W[n, k]^T on the swapped-orientation tcgen05 core
(`SwapAbGemm`: A = 128 W rows, B = mma_n tokens, cluster split-K through DSMEM). A replacement
for the specialized-decode Unpooler, with its optional zero-copy Lamport publish: the owner CTAs
multicast y (-0.0 stored as +0.0) into this rank's slot of the next boundary's LamportMailbox at
stage NEXT_STAGE, and CTA 0 sets ACTIVE_STAGE: the same bytes and stage word as the Unpooler's
(and the mailbox's own publisher's) for the same y.

Numerics: FP32 accumulate in TMEM, split-K partials summed in fixed rank order, BF16 RN out.
Bitwise reproducible for a fixed config; not bitwise the Unpooler (different summation order).

Epilogue: half a warp per owned token, lane holds 8 consecutive features (one 16-byte store).

In the TP8 Ergo decode chain it beats the Unpooler from 9 rows and cuBLAS + a separate publish
above the Unpooler's 16; it loses to the Unpooler below 9 rows.
"""

from functools import cache

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, dsl_user_op
from cutlass._mlir.dialects import nvvm
from cutlass._mlir.extras import types as _T
from cutlass.cute.runtime import make_fake_stream
from cutlass.experimental.cuda import TensorMap

from vllm.cute_utils import _tcgen05
from vllm.models.ergo.nvidia.ops.qkv_tcgen05 import (
    BAR_RECV,
    BAR_TMEM_ALLOC,
    BK,
    HEAD_DIM,
    W_STAGE,
    SwapAbGemm,
    _asm,
    _ld_shared_s64,
    _ld_shared_v4_f32,
    _st_shared_s64,
    _tc_alloc,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    fence_mbarrier_init_cluster,
    pack_bf16x2_rn,
    mbarrier_arrive_expect_tx_address,
    mbarrier_init_address,
    mbarrier_wait_address,
    mbarrier_wait_cluster_address,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32_address,
)

# Fewest K tiles (of BK) per CTA before splitting K further. In the decode chain o_proj
# (K=1024) ran faster at split_k=2 (8 K tiles, 128 CTAs, the whole slice in the ring before
# the PDL wait) than at 1 up to 16 tokens per tile, though split_k=1 won the back-to-back
# standalone loop. With more tokens the exchange grows: split_k=1 won from 24 (M=18..33),
# so wider tiles need twice the K tiles per split.
MIN_KTILES_PER_SPLIT = 8
# 227 KB per block, less the ring's 1024-byte alignment pad and the barriers.
SMEM_LIMIT = 227 * 1024 - 1536
# Deeper rings did not help: 13 stages at mma_n=8 ran o_proj (16 K tiles) 0.2 us slower than 12.
MAX_STAGES = 12


@dsl_user_op
def _ld_volatile_u32(addr, *, loc=None, ip=None):
    return Uint32(
        _asm(
            _T.i32(),
            [Int64(addr)],
            "ld.volatile.global.u32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_v4_u32_na(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(v0), Uint32(v1), Uint32(v2), Uint32(v3)],
        "st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


def pick_cfg(m: int, n: int, k: int, sm_count: int = 148) -> tuple[int, int, int]:
    """(mma_n, split_k, num_stages): the largest split_k that keeps one wave and at least
    MIN_KTILES_PER_SPLIT (x2 above 16 tokens per tile) K tiles per CTA; the stage ring as deep as smem allows beside the
    split-K receive buffer."""
    mma_n = min(128, max(8, (m + 7) // 8 * 8))
    tiles = (m + mma_n - 1) // mma_n * (n // HEAD_DIM)
    ktiles = k // BK
    min_ktiles = MIN_KTILES_PER_SPLIT * (1 if mma_n <= 16 else 2)
    split_k = 1
    for sk in (8, 4, 2):
        if tiles * sk <= sm_count and ktiles // sk >= min_ktiles:
            split_k = sk
            break
    recv = (
        split_k * ((mma_n + split_k - 1) // split_k) * HEAD_DIM * 4
        if split_k > 1
        else 0
    )
    stages = min(
        MAX_STAGES,
        (SMEM_LIMIT - recv) // ((HEAD_DIM + mma_n) * BK * 2),
        max(2, (ktiles + split_k - 1) // split_k),
    )
    return mma_n, split_k, stages


class SmallMGemm(SwapAbGemm):
    def __init__(
        self,
        mma_n: int,
        split_k: int,
        num_stages: int,
        use_pdl: bool = True,
        *,
        publish: bool = False,
        store_y: bool = True,
        tp: int = 1,
        rank: int = 0,
        capacity: int = 1,
    ) -> None:
        super().__init__(mma_n, split_k, num_stages, use_pdl)
        assert store_y or publish
        # Split-K partials in their own buffer when it fits beside the ring: the cluster barrier
        # that orders the peers' st.async after this CTA's mbarrier init then completes long
        # before the drain, instead of waiting for every peer's last MMA (W ring free).
        self.recv_bytes = split_k * self.max_owned * HEAD_DIM * 4
        ring = num_stages * (W_STAGE + self.x_stage)
        self.sep_recv = split_k > 1 and ring + self.recv_bytes <= SMEM_LIMIT
        assert ring <= SMEM_LIMIT
        self.publish, self.store_y = publish, store_y
        self.tp, self.trank, self.capacity = tp, rank, capacity

    @cute.jit
    def __call__(
        self,
        w: Int64,
        x: Int64,
        y: Int64,
        n: Int32,
        k: Int32,
        m: Int32,
        stage_state: Int64,
        mailbox: Int64,
        stream: cuda_driver.CUstream,
    ):
        tm_w, tm_x, x_box = self.host_maps(w, x, k, n, m)
        self.kernel(tm_w, tm_x, x_box, y, n, k, m, stage_state, mailbox).launch(
            grid=(cute.ceil_div(m, self.mma_n) * (n // HEAD_DIM) * self.split_k, 1, 1),
            block=(256, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            preferred_smem_carveout=-1,
        )

    @cute.kernel
    def kernel(
        self,
        tm_w: cutlass.GridConstant[TensorMap],
        tm_x: cutlass.GridConstant[TensorMap],
        x_box: Int32,
        y: Int64,
        n: Int32,
        k: Int32,
        m: Int32,
        stage_state: Int64,
        mailbox: Int64,
    ):
        stages, split_k, mma_n, max_owned = (
            self.stages,
            self.split_k,
            self.mma_n,
            self.max_owned,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = cute.arch.lane_idx()
        rank = (
            cute.arch.block_idx_in_cluster()
            if cutlass.const_expr(split_k > 1)
            else Int32(0)
        )
        m_tiles = (m + mma_n - 1) // mma_n
        tile = bidx // split_k
        m0 = (tile % m_tiles) * mma_n
        n_tile = tile // m_tiles
        rows = cutlass.min(m - m0, Int32(mma_n))
        ktiles = k // BK
        base_k = ktiles // split_k
        rem_k = ktiles % split_k
        k0 = rank * base_k + cutlass.min(rank, rem_k)
        nk = base_k + cutlass.select_(rank < rem_k, Int32(1), Int32(0))
        # This CTA finishes tokens m0 + rank + u * split_k, u < ntok.
        ntok = (rows - rank + split_k - 1) // split_k

        smem = cutlass.memory.SmemAllocator()
        ring = smem.allocate(
            stages * (W_STAGE + self.x_stage) + 1024, byte_alignment=16
        )
        if cutlass.const_expr(self.sep_recv):
            recv_buf = smem.allocate(self.recv_bytes, byte_alignment=16)
        bars = smem.allocate_array(Int64, 3 * stages + 2, byte_alignment=8)
        meta = smem.allocate_array(Int64, 1, byte_alignment=8)
        taddr = smem.allocate_array(Int32, 1, byte_alignment=4)
        w_ring = (Int32(ring.toint()) + 1023) & Int32(-1024)
        x_ring = w_ring + stages * W_STAGE
        recv = w_ring
        if cutlass.const_expr(self.sep_recv):
            recv = Int32(recv_buf.toint())
        wfull = Int32(bars.toint())
        xfull = wfull + 8 * stages
        empty = xfull + 8 * stages
        tmem_full = empty + 8 * stages
        recv_bar = tmem_full + 8
        s_stage = Int32(meta.toint())

        if warp == 0:
            # wfull, xfull, empty [stages], tmem_full, recv_bar are contiguous, all of count 1:
            # spread over the lanes (one thread initializing ~40 took ~0.3 us before the first TMA).
            for i in cutlass.range(lane, 3 * stages + 2, 32, unroll=1):
                mbarrier_init_address(wfull + 8 * i, Int32(1))
            fence_mbarrier_init_cluster()
            cute.arch.sync_warp()
            if cutlass.const_expr(split_k > 1):
                if lane == 0 and ntok > 0:
                    mbarrier_arrive_expect_tx_address(
                        recv_bar, split_k * ntok * (HEAD_DIM * 4)
                    )
        elif warp == 1:
            nvvm.prefetch(tm_w.get_ptr().ir_value(), tensormap=True)
            nvvm.prefetch(tm_x.get_ptr().ir_value(), tensormap=True)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.sep_recv):
            # Matched by the wait before the drain: peers' recv barriers are initialized and armed.
            cute.arch.cluster_arrive_relaxed()

        if warp == 4:
            self.produce_w(
                tm_w.get_ptr().toint(), w_ring, wfull, empty, n_tile, k0, nk, m
            )
        elif warp == 5:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            self.produce_x(
                tm_x.get_ptr().toint(), x_box, x_ring, xfull, empty, m0, k0, nk
            )
        elif warp == 6:
            self.mma(w_ring, x_ring, wfull, xfull, empty, tmem_full, nk)
        elif warp == 7:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.publish):
                # The consumer advanced NEXT_STAGE before this grid's wait returned.
                if lane == 0:
                    stage = _ld_volatile_u32(stage_state + NEXT_STAGE * 4)
                    _st_shared_s64(s_stage, Int64(stage))
                    if bidx == 0:
                        store_global_u32_address(stage_state + ACTIVE_STAGE * 4, stage)
        else:
            # TMEM is allocated after the wait: a prelaunched CTA must not hold it while the
            # predecessor still runs.
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if warp == 0:
                _tc_alloc(Int32(taddr.toint()), self.tmem_cols)
                cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            mbarrier_wait_address(tmem_full, Int32(0))
            _tcgen05.fence_after_thread_sync()

        cute.arch.sync_threads()
        if cutlass.const_expr(self.sep_recv):
            cute.arch.cluster_wait()
        elif cutlass.const_expr(split_k > 1):
            # Every CTA's MMAs are done (its W ring is free for partials) and its recv barrier is armed.
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        if warp < 4:
            self.drain(recv, recv_bar, tidx, warp, rank, rows)
        if cutlass.const_expr(split_k > 1):
            if ntok > 0:
                mbarrier_wait_cluster_address(recv_bar, Int32(0))
        else:
            cute.arch.barrier(barrier_id=BAR_RECV, number_of_threads=256)

        stage = Int64(0)
        if cutlass.const_expr(self.publish):
            stage = _ld_shared_s64(s_stage)
        hl = lane % 16
        col = Int64(n_tile * HEAD_DIM + 8 * hl)
        for u0 in cutlass.range(2 * warp, ntok, 16, unroll=1):
            u = u0 + lane // 16
            if u < ntok:
                tok = Int64(m0 + rank + u * split_k)
                v = cute.make_rmem_tensor(8, Float32)
                for i in cutlass.range_constexpr(8):
                    v[i] = Float32(0.0)
                for s in cutlass.range_constexpr(split_k):
                    base = recv + ((s * max_owned + u) * HEAD_DIM + 8 * hl) * 4
                    for h in cutlass.range_constexpr(2):
                        p = _ld_shared_v4_f32(base + 16 * h)
                        for i in cutlass.range_constexpr(4):
                            v[4 * h + i] = v[4 * h + i] + p[i]
                words = []
                for i in cutlass.range_constexpr(4):
                    words.append(pack_bf16x2_rn(v[2 * i], v[2 * i + 1]))
                if cutlass.const_expr(self.store_y):
                    _st_global_v4_u32_na(y + (tok * Int64(n) + col) * 2, *words)
                if cutlass.const_expr(self.publish):
                    element = (
                        (stage * self.tp + self.trank) * self.capacity + tok
                    ) * Int64(n) + col
                    stmc_bf16x8(
                        mailbox + element * 2, sanitize_negative_zero_u32x4(words)
                    )

        if cutlass.const_expr(split_k > 1):
            # No CTA exits while its st.async stores into a peer may be in flight.
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


@cache
def compile_gemm(
    mma_n: int,
    split_k: int,
    num_stages: int,
    use_pdl: bool = True,
    publish: bool = False,
    store_y: bool = True,
    tp: int = 1,
    rank: int = 0,
    capacity: int = 1,
):
    return cute.compile(
        SmallMGemm(
            mma_n,
            split_k,
            num_stages,
            use_pdl,
            publish=publish,
            store_y=store_y,
            tp=tp,
            rank=rank,
            capacity=capacity,
        ),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1024),
        Int32(8192),
        Int32(1),
        Int64(0),
        Int64(0),
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def small_m_gemm(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, cfg=None, use_pdl: bool = True
) -> torch.Tensor:
    """Y = x @ w^T, plain store (no mailbox)."""
    m, k = x.shape
    n = w.shape[0]
    _check(x, w, y)
    cfg = cfg or pick_cfg(
        m, n, k, torch.cuda.get_device_properties(x.device).multi_processor_count
    )
    compile_gemm(*cfg, use_pdl=use_pdl)(
        w.data_ptr(),
        x.data_ptr(),
        y.data_ptr(),
        n,
        k,
        m,
        0,
        0,
        torch.cuda.current_stream().cuda_stream,
    )
    return y


def _check(x, w, y):
    m, k = x.shape
    n = w.shape[0]
    for t in (x, w, y):
        # The tensor maps and 16-byte stores assume dense rows and 16-byte aligned bases.
        assert (
            t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
        )
    assert (
        w.shape[1] == k
        and tuple(y.shape) == (m, n)
        and n % HEAD_DIM == 0
        and k % BK == 0
    )


class SmallMLinear:
    """Drop-in for the specialized-decode `Unpooler` (same `run(x, out)`): one [N, K] weight,
    optionally publishing into `mailbox` (a LamportMailbox of width N). Compiles the configs
    for `rows` at build; `run` is graph-capturable."""

    def __init__(
        self,
        weight: torch.Tensor,
        mailbox=None,
        *,
        rows=(1,),
        use_pdl: bool = True,
        store_y: bool = True,
        cfg: tuple[int, int, int] | None = None,
    ) -> None:
        self.n, self.k = map(int, weight.shape)
        self.weight = weight
        self.sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
        self.fixed_cfg = cfg
        self.options = dict(use_pdl=use_pdl, store_y=store_y or mailbox is None)
        self.stage_addr = self.mc_addr = 0
        if mailbox is not None:
            assert mailbox.width == self.n
            self.options.update(
                publish=True,
                tp=mailbox.tp,
                rank=mailbox.rank,
                capacity=mailbox.capacity,
            )
            self.stage_addr = mailbox.stage_state.data_ptr()
            self.mc_addr = int(mailbox.multicast)
            self.max_m = mailbox.capacity
        else:
            self.max_m = 128
        for m in rows:
            self._kernel(m)

    def _kernel(self, m: int):
        cfg = self.fixed_cfg or pick_cfg(m, self.n, self.k, self.sms)
        return compile_gemm(*cfg, **self.options)

    def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        m = int(x.shape[0])
        assert 1 <= m <= self.max_m
        _check(x, self.weight, out)
        self._kernel(m)(
            self.weight.data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            self.n,
            self.k,
            m,
            self.stage_addr,
            self.mc_addr,
            torch.cuda.current_stream().cuda_stream,
        )
        return out

