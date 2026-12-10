# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100/SM103 tcgen05 fused QKV projection + QK RMSNorm + interleaved RoPE + paged KV insert for Ergo.

TiledQkvTcgen05 (small M): swapped orientation, A = one head's 128 W rows, B = mma_n tokens, so
the MMA's N is the token count. A cluster of split_k CTAs splits K; each CTA sends its FP32 partial
of token t to the owner CTA (rank t % split_k) with st.async and the owner sums the split_k
partials in fixed order, then runs the token epilogue.

TiledQkvTcgen05 is written against raw addresses: the host builds both TMA tensor maps from
pointers (the X box is min(m, mma_n) rows, so no rows are zero-filled), shared memory is one
1024-aligned ring addressed by Int32 offsets, and every async / barrier / tcgen05 op is a PTX
helper on those addresses.

Shared memory (bytes from a 1024-aligned base):
    W ring  [stages][128 rows][128 B]     128B-swizzled TMA boxes of [64 K x 128 rows]
    X ring  [stages][mma_n rows][128 B]   [64 K x min(m, mma_n) rows]; rows past m are stale and
                                          only feed accumulator columns that are never read
    recv    [split_k][max_owned][128] f32 split-K partials, over the W ring once the MMAs are done
plus the mbarriers (W full, X full, stage empty per stage; TMEM full; recv), the owned tokens'
slots and positions, and the TMEM address word.

Warps: 4 W TMA (never waits on PDL: weights are static), 5 X TMA (after griddepcontrol.wait),
6 MMA, 7 slot/position gather (waits, then triggers dependents), 0-3 TMEM drain. All 8 run the
token epilogue.
"""

from functools import cache

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, dsl_user_op
from cutlass._mlir.dialects import llvm, nvvm
from cutlass._mlir.extras import types as _T
from cutlass.cute.runtime import make_fake_stream
from cutlass.experimental.cuda import TensorMap, TensorMapFloatOOBFill, TensorMapSwizzle, create_tensor_map_tiled

from vllm.cute_utils import EVICT_FIRST, EVICT_LAST, EVICT_NORMAL, _tcgen05
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    fence_mbarrier_init_cluster,
    load_global_s64_address,
    map_shared_address_to_peer,
    mbarrier_arrive_expect_tx_address,
    mbarrier_init_address,
    mbarrier_wait_address,
    mbarrier_wait_cluster_address,
)

HEAD_DIM = 128
BK = 64
W_STAGE = HEAD_DIM * BK * 2
# Token epilogue: 8 lanes per token when the CTA owns many tokens, else a warp per token.
WIDE_EPI_MIN_N = 64
BAR_TMEM_ALLOC = 2  # named barrier: warp 0 allocated TMEM -> MMA warp
BAR_DRAIN = 1  # named barrier: drain warps 0-3 done with TMEM
BAR_RECV = 3  # named barrier: split_k == 1 partials in shared memory


# ---- PTX helpers (addresses: shared Int32, global Int64) ----

def _asm(result, operands, text, constraints, side_effects, loc, ip):
    return llvm.inline_asm(
        result,
        [v.ir_value(loc=loc, ip=ip) for v in operands],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _f32s(out, n, loc, ip):
    return [Float32(llvm.extractvalue(_T.f32(), out, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def _tma_load_2d(dst, tmap, c0, c1, bar, policy, *, loc=None, ip=None):
    """The box of `tmap` at (c0, c1) (inner first) into shared `dst`, completing on `bar`."""
    _asm(None, [Int32(dst), Int64(tmap), Int32(c0), Int32(c1), Int32(bar), Int64(policy)],
         "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
         " [$0], [$1, {$2, $3}], [$4], $5;", "r,l,r,r,r,l,~{memory}", True, loc, ip)


@dsl_user_op
def _tc_alloc(dst, *, loc=None, ip=None):
    """Allocate all 512 TMEM columns (warp-wide); the address goes to shared `dst`."""
    _asm(None, [Int32(dst)], "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 512;",
         "r,~{memory}", True, loc, ip)


@dsl_user_op
def _tc_dealloc(*, loc=None, ip=None):
    _asm(None, [Int32(0)], "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 512;", "r,~{memory}", True, loc, ip)


@dsl_user_op
def _tc_commit(bar, *, loc=None, ip=None):
    """Arrive on `bar` once every prior tcgen05.mma of this thread completes (call from one thread)."""
    _asm(None, [Int32(bar)], "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
         "r,~{memory}", True, loc, ip)


@dsl_user_op
def _st_async_b32(dst, val, bar, *, loc=None, ip=None):
    _asm(None, [Int32(dst), Float32(val), Int32(bar)],
         "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];", "r,f,r", True, loc, ip)


@dsl_user_op
def _st_shared_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Float32(val)], "st.shared.f32 [$0], $1;", "r,f,~{memory}", True, loc, ip)


@dsl_user_op
def _st_shared_s64(addr, val, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Int64(val)], "st.shared.s64 [$0], $1;", "r,l,~{memory}", True, loc, ip)


@dsl_user_op
def _ld_shared_s64(addr, *, loc=None, ip=None):
    return Int64(_asm(_T.i64(), [Int32(addr)], "ld.shared.s64 $0, [$1];", "=l,r,~{memory}", True, loc, ip))


@dsl_user_op
def _ld_shared_v4_f32(addr, *, loc=None, ip=None):
    out = _asm(llvm.StructType.get_literal([_T.f32()] * 4), [Int32(addr)],
               "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", True, loc, ip)
    return _f32s(out, 4, loc, ip)


@dsl_user_op
def _ld_global_nc_f32(addr, *, loc=None, ip=None):
    return Float32(_asm(_T.f32(), [Int64(addr)], "ld.global.nc.f32 $0, [$1];", "=f,l", False, loc, ip))


@dsl_user_op
def _ld_global_nc_v2_f32(addr, *, loc=None, ip=None):
    out = _asm(llvm.StructType.get_literal([_T.f32()] * 2), [Int64(addr)],
               "ld.global.nc.v2.f32 {$0, $1}, [$2];", "=f,=f,l", False, loc, ip)
    return _f32s(out, 2, loc, ip)


@dsl_user_op
def _ld_global_nc_v4_f32(addr, *, loc=None, ip=None):
    out = _asm(llvm.StructType.get_literal([_T.f32()] * 4), [Int64(addr)],
               "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", False, loc, ip)
    return _f32s(out, 4, loc, ip)


@dsl_user_op
def _st_global_v2_u32_na(addr, v0, v1, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Uint32(v0), Uint32(v1)], "st.global.L1::no_allocate.v2.u32 [$0], {$1, $2};",
         "l,r,r", True, loc, ip)


@dsl_user_op
def _st_global_u32_na(addr, v0, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Uint32(v0)], "st.global.L1::no_allocate.u32 [$0], $1;", "l,r", True, loc, ip)


@dsl_user_op
def _pack_bf16x2(a, b, *, loc=None, ip=None):
    return Uint32(_asm(_T.i32(), [Float32(a), Float32(b)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", False, loc, ip))


@dsl_user_op
def _quant_e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None):
    return Uint32(_asm(
        _T.i32(), [Float32(v) for v in (v0, v1, v2, v3)],
        "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}",
        "=r,f,f,f,f", False, loc, ip))


# ---- Swapped-orientation small-M GEMM core ----

class SwapAbGemm:
    """y[m, 128 tile] = x[m, K] @ W[128 tile, K]^T on tcgen05 with A = W, B = x: one CTA per
    (128-row W tile, mma_n-token tile, K split), the K splits of a tile forming a cluster. The
    pipeline methods take shared addresses from `layout`; subclasses add the epilogue."""

    def __init__(self, mma_n: int, split_k: int, num_stages: int, use_pdl: bool) -> None:
        assert mma_n % 8 == 0 and 8 <= mma_n <= 128
        assert split_k in (1, 2, 3, 4, 6, 8)
        self.mma_n, self.split_k, self.stages, self.use_pdl = mma_n, split_k, num_stages, use_pdl
        self.x_stage = mma_n * BK * 2
        self.max_owned = (mma_n + split_k - 1) // split_k
        # The split-K partials live over the W ring.
        assert split_k * self.max_owned * HEAD_DIM * 4 <= num_stages * W_STAGE

    def host_maps(self, w: Int64, x: Int64, k: Int32, n: Int32, m: Int32):
        row_units = k * 2 // 16
        tm_w = create_tensor_map_tiled(
            w, BFloat16, [k, n], [row_units], [BK, HEAD_DIM],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        x_box = cutlass.min(m, Int32(self.mma_n))
        tm_x = create_tensor_map_tiled(
            x, BFloat16, [k, m], [row_units], [BK, x_box],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        return tm_w, tm_x, x_box

    @cute.jit
    def produce_w(self, w_map: Int64, w_ring: Int32, wfull: Int32, empty: Int32, tile: Int32, k0: Int32, nk: Int32,
                  m: Int32):
        # Static weights: no PDL wait, so the stream overlaps the predecessor's tail. Evict-first
        # when every token fits one tile (use-once); keep in L2 for the other token tiles otherwise.
        policy = cutlass.select_(m > self.mma_n, Int64(EVICT_LAST), Int64(EVICT_FIRST))
        stage = Int32(0)
        parity = Int32(1)
        for i in cutlass.range(nk, unroll=1):
            mbarrier_wait_address(empty + 8 * stage, parity)
            with cute.arch.elect_one():
                mbarrier_arrive_expect_tx_address(wfull + 8 * stage, Int32(W_STAGE))
                _tma_load_2d(w_ring + stage * W_STAGE, w_map, (k0 + i) * BK, tile * HEAD_DIM, wfull + 8 * stage, policy)
            stage = (stage + 1) % self.stages
            if stage == 0:
                parity ^= 1

    @cute.jit
    def produce_x(self, x_map: Int64, x_box: Int32, x_ring: Int32, xfull: Int32, empty: Int32, m0: Int32, k0: Int32,
                  nk: Int32):
        stage = Int32(0)
        parity = Int32(1)
        for i in cutlass.range(nk, unroll=1):
            mbarrier_wait_address(empty + 8 * stage, parity)
            with cute.arch.elect_one():
                mbarrier_arrive_expect_tx_address(xfull + 8 * stage, x_box * (BK * 2))
                _tma_load_2d(x_ring + stage * self.x_stage, x_map, (k0 + i) * BK, m0, xfull + 8 * stage,
                             Int64(EVICT_NORMAL))
            stage = (stage + 1) % self.stages
            if stage == 0:
                parity ^= 1

    @cute.jit
    def mma(self, w_ring: Int32, x_ring: Int32, wfull: Int32, xfull: Int32, empty: Int32, tmem_full: Int32, nk: Int32):
        cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
        sdesc = _tcgen05.make_sdesc_128B_swizzle(0)
        idesc = _tcgen05.make_bf16_idesc(HEAD_DIM, self.mma_n)
        stage = Int32(0)
        parity = Int32(0)
        for i in cutlass.range(nk, unroll=1):
            mbarrier_wait_address(wfull + 8 * stage, parity)
            mbarrier_wait_address(xfull + 8 * stage, parity)
            _tcgen05.fence_after_thread_sync()
            a_desc = sdesc | ((w_ring + stage * W_STAGE) >> 4)
            b_desc = sdesc | ((x_ring + stage * self.x_stage) >> 4)
            for kk in cutlass.range_constexpr(BK // 16):
                _tcgen05.mma_f16(0, a_desc, b_desc, idesc, i > 0 or kk > 0, 1)
                a_desc += (16 * 2) >> 4
                b_desc += (16 * 2) >> 4
            with cute.arch.elect_one():
                _tc_commit(empty + 8 * stage)
            stage = (stage + 1) % self.stages
            if stage == 0:
                parity ^= 1
        with cute.arch.elect_one():
            _tc_commit(tmem_full)

    @cute.jit
    def drain(self, recv: Int32, recv_bar: Int32, tidx: Int32, warp: Int32, rank: Int32, rows: Int32):
        """Warps 0-3: TMEM lane = W row `tidx`, column = token. Token t's FP32 column goes to slot
        [rank][t // split_k][tidx] of its owner CTA (rank t % split_k)."""
        col = 0
        rem = self.mma_n
        for chunk in (32, 16, 8):
            while rem >= chunk:
                vals = cute.make_rmem_tensor(chunk, Float32)
                vals.store(_tcgen05.ld(warp * 32, col, "32x32b", chunk))
                _tcgen05.wait_ld()
                for dt in cutlass.range_constexpr(chunk):
                    t = col + dt
                    if t < rows:
                        off = ((rank * self.max_owned + t // self.split_k) * HEAD_DIM + tidx) * 4
                        if cutlass.const_expr(self.split_k > 1):
                            owner = Int32(t % self.split_k)
                            _st_async_b32(map_shared_address_to_peer(recv + off, owner), vals[dt],
                                          map_shared_address_to_peer(recv_bar, owner))
                        else:
                            _st_shared_f32(recv + off, vals[dt])
                col += chunk
                rem -= chunk
        _tcgen05.fence_before_thread_sync()
        cute.arch.barrier(barrier_id=BAR_DRAIN, number_of_threads=128)
        if warp == 0:
            _tc_dealloc()


# ---- Kernel 1: fused QKV epilogue on the core ----

class TiledQkvTcgen05(SwapAbGemm):
    def __init__(self, mma_n: int, split_k: int = 8, num_stages: int = 10, kv_fp8: bool = False,
                 use_pdl: bool = True) -> None:
        super().__init__(mma_n, split_k, num_stages, use_pdl)
        self.kv_fp8 = kv_fp8
        self.elem_bytes = 1 if kv_fp8 else 2

    @cute.jit
    def __call__(
        self,
        w: Int64, x: Int64, k: Int32,
        q_out: Int64, kv_cache: Int64, kv_page_stride: Int64,
        positions: Int64, cos_sin: Int64, slots: Int64,
        q_weight: Int64, k_weight: Int64,
        m: Int32, hq: Int32, hkv: Int32, rope: Int32, page_shift: Int32,
        eps: Float32, inv_k_scale: Float32, inv_v_scale: Float32,
        stream: cuda_driver.CUstream,
    ) -> None:
        num_heads = hq + 2 * hkv
        tm_w, tm_x, x_box = self.host_maps(w, x, k, num_heads * HEAD_DIM, m)
        self.kernel(
            tm_w, tm_x, x_box, k, q_out, kv_cache, kv_page_stride, positions, cos_sin, slots,
            q_weight, k_weight, m, hq, hkv, rope, page_shift, eps, inv_k_scale, inv_v_scale,
        ).launch(
            grid=(cute.ceil_div(m, self.mma_n) * num_heads * self.split_k, 1, 1),
            block=(256, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            preferred_smem_carveout=-1,
        )

    @cute.kernel
    def kernel(
        self,
        tm_w: cutlass.GridConstant[TensorMap], tm_x: cutlass.GridConstant[TensorMap], x_box: Int32, k: Int32,
        q_out: Int64, kv_cache: Int64, kv_page_stride: Int64,
        positions: Int64, cos_sin: Int64, slots: Int64,
        q_weight: Int64, k_weight: Int64,
        m: Int32, hq: Int32, hkv: Int32, rope: Int32, page_shift: Int32,
        eps: Float32, inv_k_scale: Float32, inv_v_scale: Float32,
    ) -> None:
        stages, split_k, mma_n, max_owned = self.stages, self.split_k, self.mma_n, self.max_owned
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster() if cutlass.const_expr(split_k > 1) else Int32(0)
        m_tiles = (m + mma_n - 1) // mma_n
        tile = bidx // split_k
        m0 = (tile % m_tiles) * mma_n
        head = tile // m_tiles
        rows = cutlass.min(m - m0, Int32(mma_n))
        ktiles = k // BK
        base_k = ktiles // split_k
        rem_k = ktiles % split_k
        k0 = rank * base_k + cutlass.min(rank, rem_k)
        nk = base_k + cutlass.select_(rank < rem_k, Int32(1), Int32(0))
        # This CTA finishes tokens m0 + rank + u * split_k, u < ntok.
        ntok = (rows - rank + split_k - 1) // split_k

        smem = cutlass.memory.SmemAllocator()
        ring = smem.allocate(stages * (W_STAGE + self.x_stage) + 1024, byte_alignment=16)
        bars = smem.allocate_array(Int64, 3 * stages + 2, byte_alignment=8)
        meta = smem.allocate_array(Int64, 2 * max_owned, byte_alignment=8)
        taddr = smem.allocate_array(Int32, 1, byte_alignment=4)
        w_ring = (Int32(ring.toint()) + 1023) & Int32(-1024)
        x_ring = w_ring + stages * W_STAGE
        recv = w_ring
        wfull = Int32(bars.toint())
        xfull = wfull + 8 * stages
        empty = xfull + 8 * stages
        tmem_full = empty + 8 * stages
        recv_bar = tmem_full + 8
        s_slot = Int32(meta.toint())
        s_pos = s_slot + 8 * max_owned

        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(stages):
                    mbarrier_init_address(wfull + 8 * s, Int32(1))
                    mbarrier_init_address(xfull + 8 * s, Int32(1))
                    mbarrier_init_address(empty + 8 * s, Int32(1))
                mbarrier_init_address(tmem_full, Int32(1))
                mbarrier_init_address(recv_bar, Int32(1))
                fence_mbarrier_init_cluster()
                if cutlass.const_expr(split_k > 1):
                    if ntok > 0:
                        mbarrier_arrive_expect_tx_address(recv_bar, split_k * ntok * (HEAD_DIM * 4))
        elif warp == 1:
            nvvm.prefetch(tm_w.get_ptr().ir_value(), tensormap=True)
            nvvm.prefetch(tm_x.get_ptr().ir_value(), tensormap=True)
        cute.arch.sync_threads()

        if warp == 4:
            self.produce_w(tm_w.get_ptr().toint(), w_ring, wfull, empty, head, k0, nk, m)
        elif warp == 5:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            self.produce_x(tm_x.get_ptr().toint(), x_box, x_ring, xfull, empty, m0, k0, nk)
        elif warp == 6:
            self.mma(w_ring, x_ring, wfull, xfull, empty, tmem_full, nk)
        elif warp == 7:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            for u in cutlass.range(lane, ntok, 32, unroll=1):
                tok = Int64(m0 + rank + u * split_k)
                _st_shared_s64(s_slot + 8 * u, load_global_s64_address(slots + tok * 8, ordered=True))
                _st_shared_s64(s_pos + 8 * u, load_global_s64_address(positions + tok * 8, ordered=True))
        else:
            # TMEM is allocated after the wait: a prelaunched CTA must not hold it while the
            # predecessor still runs.
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if warp == 0:
                _tc_alloc(Int32(taddr.toint()))
                cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            mbarrier_wait_address(tmem_full, Int32(0))
            _tcgen05.fence_after_thread_sync()

        cute.arch.sync_threads()
        if cutlass.const_expr(split_k > 1):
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

        w_norm = q_weight
        if head >= hq:
            w_norm = k_weight
        if cutlass.const_expr(mma_n >= WIDE_EPI_MIN_N):
            self.finish_wide(recv, s_slot, s_pos, warp, lane, head, m0, rank, ntok, w_norm, q_out, kv_cache,
                             kv_page_stride, cos_sin, q_weight, hq, hkv, rope, page_shift, eps, inv_k_scale, inv_v_scale)
        else:
            self.finish_narrow(recv, s_slot, s_pos, warp, lane, head, m0, rank, ntok, w_norm, q_out, kv_cache,
                               kv_page_stride, cos_sin, hq, hkv, rope, page_shift, eps, inv_k_scale, inv_v_scale)

        if cutlass.const_expr(split_k > 1):
            # No CTA exits while its st.async stores into a peer may be in flight.
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.jit
    def finish_wide(self, recv, s_slot, s_pos, warp, lane, head, m0, rank, ntok, w_norm, q_out, kv_cache,
                    kv_page_stride, cos_sin, q_weight, hq, hkv, rope, page_shift, eps, inv_k_scale, inv_v_scale):
        """8 lanes per token (4 tokens per warp iteration): lane `sl` holds d = 32 j + 4 sl + i
        (j, i < 4), so recv reads are conflict-free and RoPE pairs stay in-lane."""
        split_k, max_owned = self.split_k, self.max_owned
        group_k = hq
        group_v = hq + hkv
        sub = lane // 8
        sl = lane % 8
        nw = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(4):
            wv = _ld_global_nc_v4_f32(w_norm + Int64(32 * j + 4 * sl) * 4)
            for i in cutlass.range_constexpr(4):
                nw[4 * j + i] = wv[i]
        page_slots = Int64(1) << Int64(page_shift)
        v = cute.make_rmem_tensor(16, Float32)

        for u0 in cutlass.range(warp * 4, ntok, 32, unroll=1):
            u = u0 + sub
            uc = cutlass.min(u, ntok - 1)
            tok = m0 + rank + uc * split_k
            # Issue the cos/sin gathers first (always-valid address) so they overlap the reduction.
            pos = _ld_shared_s64(s_pos + 8 * uc)
            row_cs = cos_sin + pos * (HEAD_DIM * 4)
            if rope == 0:
                row_cs = q_weight
            csv = []
            snv = []
            for j in cutlass.range_constexpr(4):
                csv.append(_ld_global_nc_v2_f32(row_cs + Int64(16 * j + 2 * sl) * 4))
                snv.append(_ld_global_nc_v2_f32(row_cs + Int64(HEAD_DIM // 2 + 16 * j + 2 * sl) * 4))
            for i in cutlass.range_constexpr(16):
                v[i] = Float32(0.0)
            for s in cutlass.range_constexpr(split_k):
                for j in cutlass.range_constexpr(4):
                    pv = _ld_shared_v4_f32(recv + ((s * max_owned + uc) * HEAD_DIM + 32 * j + 4 * sl) * 4)
                    for i in cutlass.range_constexpr(4):
                        v[4 * j + i] = v[4 * j + i] + pv[i]
            slot = _ld_shared_s64(s_slot + 8 * uc)
            if u >= ntok:
                slot = Int64(-1)
            if head < group_v:
                ss = Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    ss = ss + v[i] * v[i]
                ss = ss + cute.arch.shuffle_sync_bfly(ss, 4)
                ss = ss + cute.arch.shuffle_sync_bfly(ss, 2)
                ss = ss + cute.arch.shuffle_sync_bfly(ss, 1)
                rn = cute.math.rsqrt(ss * Float32(1.0 / HEAD_DIM) + eps, approx=True)
                for i in cutlass.range_constexpr(16):
                    v[i] = v[i] * rn * nw[i]
                if rope != 0:
                    for j in cutlass.range_constexpr(4):
                        cs = csv[j]
                        sn = snv[j]
                        for h in cutlass.range_constexpr(2):
                            a = v[4 * j + 2 * h]
                            b = v[4 * j + 2 * h + 1]
                            v[4 * j + 2 * h] = a * cs[h] - b * sn[h]
                            v[4 * j + 2 * h + 1] = b * cs[h] + a * sn[h]
                if head < group_k:
                    if u < ntok:
                        q_row = q_out + (Int64(tok) * Int64(hq * HEAD_DIM) + Int64(head * HEAD_DIM)) * 2
                        for j in cutlass.range_constexpr(4):
                            _st_global_v2_u32_na(q_row + Int64(32 * j + 4 * sl) * 2,
                                                 _pack_bf16x2(v[4 * j], v[4 * j + 1]),
                                                 _pack_bf16x2(v[4 * j + 2], v[4 * j + 3]))
                elif slot >= 0:
                    entry = Int64(head - group_k) * page_slots + (slot & (page_slots - 1))
                    k_row = kv_cache + (slot >> Int64(page_shift)) * kv_page_stride + entry * (2 * HEAD_DIM) * self.elem_bytes
                    for j in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.kv_fp8):
                            _st_global_u32_na(k_row + Int64(32 * j + 4 * sl), _quant_e4m3x4(
                                v[4 * j] * inv_k_scale, v[4 * j + 1] * inv_k_scale,
                                v[4 * j + 2] * inv_k_scale, v[4 * j + 3] * inv_k_scale))
                        else:
                            _st_global_v2_u32_na(k_row + Int64(32 * j + 4 * sl) * 2,
                                                 _pack_bf16x2(v[4 * j], v[4 * j + 1]),
                                                 _pack_bf16x2(v[4 * j + 2], v[4 * j + 3]))
            elif slot >= 0:
                entry = Int64(head - group_v) * page_slots + (slot & (page_slots - 1))
                v_row = kv_cache + (slot >> Int64(page_shift)) * kv_page_stride + (entry * (2 * HEAD_DIM) + Int64(HEAD_DIM)) * self.elem_bytes
                for j in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.kv_fp8):
                        _st_global_u32_na(v_row + Int64(32 * j + 4 * sl), _quant_e4m3x4(
                            v[4 * j] * inv_v_scale, v[4 * j + 1] * inv_v_scale,
                            v[4 * j + 2] * inv_v_scale, v[4 * j + 3] * inv_v_scale))
                    else:
                        _st_global_v2_u32_na(v_row + Int64(32 * j + 4 * sl) * 2,
                                             _pack_bf16x2(v[4 * j], v[4 * j + 1]),
                                             _pack_bf16x2(v[4 * j + 2], v[4 * j + 3]))

    @cute.jit
    def finish_narrow(self, recv, s_slot, s_pos, warp, lane, head, m0, rank, ntok, w_norm, q_out, kv_cache,
                      kv_page_stride, cos_sin, hq, hkv, rope, page_shift, eps, inv_k_scale, inv_v_scale):
        """Few tokens per CTA: one warp per (token, head), 4 contiguous d per lane."""
        split_k, max_owned = self.split_k, self.max_owned
        group_k = hq
        group_v = hq + hkv
        nw0 = _ld_global_nc_f32(w_norm + Int64(4 * lane + 0) * 4)
        nw1 = _ld_global_nc_f32(w_norm + Int64(4 * lane + 1) * 4)
        nw2 = _ld_global_nc_f32(w_norm + Int64(4 * lane + 2) * 4)
        nw3 = _ld_global_nc_f32(w_norm + Int64(4 * lane + 3) * 4)

        for u in cutlass.range(warp, ntok, 8):
            tok = m0 + rank + u * split_k
            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)
            for s in cutlass.range_constexpr(split_k):
                p = _ld_shared_v4_f32(recv + ((s * max_owned + u) * HEAD_DIM + 4 * lane) * 4)
                v0 = v0 + p[0]
                v1 = v1 + p[1]
                v2 = v2 + p[2]
                v3 = v3 + p[3]
            out0 = _pack_bf16x2(v0, v1)
            out1 = _pack_bf16x2(v2, v3)
            slot = _ld_shared_s64(s_slot + 8 * u)
            if head < group_v:
                ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                for o in cutlass.range_constexpr(5):
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, 16 >> o)
                rn = cute.math.rsqrt(ss * Float32(1.0 / HEAD_DIM) + eps, approx=True)
                o0 = v0 * rn * nw0
                o1 = v1 * rn * nw1
                o2 = v2 * rn * nw2
                o3 = v3 * rn * nw3
                if rope != 0:
                    pos = _ld_shared_s64(s_pos + 8 * u)
                    row_cs = cos_sin + pos * (HEAD_DIM * 4)
                    c0 = _ld_global_nc_f32(row_cs + Int64(2 * lane) * 4)
                    c1 = _ld_global_nc_f32(row_cs + Int64(2 * lane + 1) * 4)
                    sin_row = row_cs + Int64(HEAD_DIM // 2) * 4
                    s0 = _ld_global_nc_f32(sin_row + Int64(2 * lane) * 4)
                    s1 = _ld_global_nc_f32(sin_row + Int64(2 * lane + 1) * 4)
                    r0 = o0 * c0 - o1 * s0
                    r1 = o1 * c0 + o0 * s0
                    r2 = o2 * c1 - o3 * s1
                    r3 = o3 * c1 + o2 * s1
                    o0 = r0
                    o1 = r1
                    o2 = r2
                    o3 = r3
                out0 = _pack_bf16x2(o0, o1)
                out1 = _pack_bf16x2(o2, o3)
                if head < group_k:
                    q_addr = q_out + (Int64(tok) * Int64(hq * HEAD_DIM) + Int64(head * HEAD_DIM)) * 2 + Int64(lane) * 8
                    _st_global_v2_u32_na(q_addr, out0, out1)
                elif slot >= 0:
                    page_slots = Int64(1) << Int64(page_shift)
                    entry = Int64(head - group_k) * page_slots + (slot & (page_slots - 1))
                    k_addr = kv_cache + (slot >> Int64(page_shift)) * kv_page_stride + (entry * (2 * HEAD_DIM) + Int64(4 * lane)) * self.elem_bytes
                    if cutlass.const_expr(self.kv_fp8):
                        _st_global_u32_na(k_addr, _quant_e4m3x4(o0 * inv_k_scale, o1 * inv_k_scale, o2 * inv_k_scale, o3 * inv_k_scale))
                    else:
                        _st_global_v2_u32_na(k_addr, out0, out1)
            elif slot >= 0:
                page_slots = Int64(1) << Int64(page_shift)
                entry = Int64(head - group_v) * page_slots + (slot & (page_slots - 1))
                v_addr = kv_cache + (slot >> Int64(page_shift)) * kv_page_stride + (entry * (2 * HEAD_DIM) + Int64(HEAD_DIM) + Int64(4 * lane)) * self.elem_bytes
                if cutlass.const_expr(self.kv_fp8):
                    _st_global_u32_na(v_addr, _quant_e4m3x4(v0 * inv_v_scale, v1 * inv_v_scale, v2 * inv_v_scale, v3 * inv_v_scale))
                else:
                    _st_global_v2_u32_na(v_addr, out0, out1)


def pick_tiled_cfg(m: int, num_heads: int = 10, k: int = 8192, sm_count: int = 148) -> tuple[int, int, int]:
    """Pick (mma_n, split_k, num_stages) for any TP shape (TP1/TP2/TP4/TP8/TP16)."""
    if m <= 64:
        mma_n = max(8, ((m + 7) // 8) * 8)
    elif m <= 96 and num_heads * 8 <= sm_count:
        mma_n = 128
    elif m <= 192 and ((m + 63) // 64) * num_heads * 4 <= sm_count:
        mma_n = 64
    else:
        mma_n = 128
    grid_m = (m + mma_n - 1) // mma_n
    tiles = grid_m * num_heads
    # Pick largest split_k in (8, 6, 4, 3, 2, 1) that fits in 1 wave on sm_count (with GPC headroom for sk >= 6)
    split_k = 1
    for sk in (8, 6, 4, 3, 2, 1):
        budget = (sm_count * 85 // 100) if sk >= 6 else sm_count
        if tiles * sk <= budget:
            split_k = sk
            break
    stage_bytes = (HEAD_DIM + mma_n) * BK * 2
    max_stages = (224 * 1024 - 2048) // stage_bytes
    num_stages = min(max_stages, max(2, (k // BK) // split_k))
    return mma_n, split_k, num_stages


@cache
def compile_tiled(mma_n: int, split_k: int, num_stages: int, kv_fp8: bool = False, use_pdl: bool = True):
    return cute.compile(
        TiledQkvTcgen05(mma_n, split_k, num_stages, kv_fp8, use_pdl),
        Int64(0), Int64(0), Int32(8192),
        Int64(0), Int64(0), Int64(16), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(1), Int32(8), Int32(1), Int32(1), Int32(4),
        Float32(1e-5), Float32(1.0), Float32(1.0),
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def fused_ergo_qkv_tiled(
    x: torch.Tensor,
    w: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    q_out: torch.Tensor,
    eps: float,
    inv_scales: tuple[float, float] = (1.0, 1.0),
    use_pdl: bool = True,
) -> torch.Tensor:
    m, k = x.shape
    # The tensor maps assume dense rows and 16-byte aligned bases.
    assert x.is_contiguous() and w.is_contiguous() and w.shape[1] == k and k % BK == 0
    assert x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
    hkv = kv_cache.shape[1]
    hq = w.shape[0] // HEAD_DIM - 2 * hkv
    kv_fp8 = kv_cache.dtype != torch.bfloat16
    num_heads = hq + 2 * hkv
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    mma_n, split_k, num_stages = pick_tiled_cfg(m, num_heads, k, sm_count)
    fn = compile_tiled(mma_n, split_k, num_stages, kv_fp8, use_pdl)
    fn(
        w.data_ptr(), x.data_ptr(), k,
        q_out.data_ptr(),
        kv_cache.data_ptr(),
        kv_cache.stride(0) * kv_cache.element_size(),
        positions.data_ptr(),
        0 if cos_sin_cache is None else cos_sin_cache.data_ptr(),
        slot_mapping.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        m, hq, hkv,
        int(cos_sin_cache is not None),
        kv_cache.shape[2].bit_length() - 1,
        float(eps),
        float(inv_scales[0]),
        float(inv_scales[1]),
        torch.cuda.current_stream().cuda_stream,
    )
    return q_out
