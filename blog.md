# Fusing RMSNorm into a GEMM Epilogue at head_dim=256

## Epilogue fusion, briefly

A GEMM produces `A @ B` in tiles. Inside each tile, Tensor Cores stream multiply-adds into an **accumulator** that lives in the SM's own storage — registers on Hopper, TMEM on Blackwell. While that mainloop runs, nothing has touched HBM for the output yet; the answer is being accumulated on-chip.

But `A @ B` is almost never the end of the layer. In a diffusion transformer the FFN is typically a GEMM followed by a gated-SiLU (SwiGLU), and the attention path by a GEMM followed by RMSNorm. The pattern repeats across LLMs and DiTs: a big GEMM, then a small post-op. The op itself is cheap; the problem is that unfused, the GEMM writes the whole tile to HBM, a second kernel loads it back, applies the op, and writes again. A few FLOPs become a full memory round-trip plus a second kernel launch.

**Epilogue fusion** is applying operations after the GEMM just before the result is saved to HBM. The output goes to global memory once, already transformed no second kernel, no round-trip. On Hopper and Blackwell the epilogue can overlap with the next tile's mainloop, so for small ops the extra compute is often nearly hidden.

![Unfused GEMM→GMEM→op vs fused GEMM+op→GMEM](blog_fusion.svg)

CUTLASS exposes this through Epilogue Visitor Trees (EVT) — you write a `visit()` that runs on each accumulator fragment, and the collective epilogue handles the loads and stores. The mechanics are explained well in the [Colfax EVT writeup](https://research.colfax-intl.com/epilogue_visitor_tree/). The short version: pointwise fusions (bias, ReLU, cast) fall out cleanly — every output element is independent, there's nothing to reduce across, and CUTLASS ships prebuilt visitors for them.

In this post we focus on fusing **RMSNorm**. It normalizes a vector by its own RMS: `y = x · rsqrt(mean(x²) + eps) · weight`. Unlike a pointwise op, it needs `rstd` over the **whole head** — a reduction. That reduction is what makes fusion hard, and to see why we need to look at how the epilogue actually sees its data.

## Tiles and fragments on B200

The GEMM works in **CTA tiles**: on Blackwell (SM100), our NVFP4 GEMM uses a **256×256** CTA tile. The epilogue doesn't process that whole tile at once — it walks it in smaller **epilogue tiles of 128×128**, giving **4 epilogue subtiles** per CTA:

![CTA tile split into 4 epilogue subtiles](blog_tiling.svg)

Each epilogue subtile is partitioned across 128 threads, so each thread holds a **fragment of 128 elements** (`FragmentSize = 128`). The `visit()` callback receives one fragment at a time — 128 values that this thread is responsible for. This is the unit of work the epilogue sees, and it matters for what you can fuse.

This makes `head_dim=128` RMSNorm fusion trivial: a head of 128 elements is exactly one thread's fragment. When `visit()` is called, the thread is already holding all 128 values of one head in its own registers. To compute RMSNorm it sums the squares across those 128 values — no cross-thread shuffle, no second fragment, no extra pass — scales, and stores. The reduction fits in a single `visit()` call.

Ideogram v4 is not so convenient. Its attention uses `head_dim=256`, so a single head no longer fits in one fragment — it straddles two, and the clean single-`visit()` reduction breaks down.


## Why head_dim=256 is hard

To see why that's a problem, look at how the epilogue runs. After the mainloop, CUTLASS's collective epilogue loops over the 4 subtiles of the CTA tile in a fixed order — Tile 0 → Tile 1 → Tile 2 → Tile 3 and for each subtile it calls `visit()` once per fragment, stores the result, and moves on. It is a single forward pass; there is no going back to an earlier subtile.


![One head split across two visit() calls](blog_head_split.svg)


RMSNorm needs `rstd` over the **whole head** — a reduction: `rstd = rsqrt(mean(x²) + eps)`, then `y = x * rstd * weight`. To compute it we need the sum of squares across *both* halves, but they arrive in separate `visit()` calls: the first half in Tile 0, the second in Tile 1. By the time we see Tile 1 and can compute `rstd`, Tile 0 has already been visited and stored — there's no way to go back and fix it up. The rest of this post is how we fused it anyway: a two-pass **revisit** schedule that keeps the first half in registers.

## The revisit epilogue fusion

CUTLASS's epilogue collective works with a fixed, single-pass loop order: visit each subtile once, store, move on. That doesn't solve our problem — we need to see Tile 1 before we can normalize Tile 0, which means going back. So we wrote an epilogue that lets the visitor walk subtiles in order the reduction needs — including coming back to a tile it already saw — instead of the stock single forward pass.

The schedule, per row-group, is three touches:

![Three-touch revisit schedule](blog_revisit.png)

1. **Tile 0, pass 0** — this is the first half of the head. We compute its sum-of-squares and move on — we can't normalize yet without the second half.
2. **Tile 1, pass 1** — the second half of the head arrives. Now we have both halves: we compute this half's sum-of-squares, add it to the first half's, and finally get `rstd`. We normalize and store this half.
3. **Tile 0, pass 2** — **revisit**: we go back to Tile 0 and scale it with the now-known `rstd`. This is the extra touch the single-pass epilogue can't do.

Everything stays on-chip — no global memory round-trip, no second kernel. A custom epilogue walks the three-touch schedule; a visitor carries the reduction state across those touches and applies the scale when `rstd` is ready. Together they fuse the norm before anything hits HBM.

## Gated-SiLU (SwiGLU) fusion

A different common pattern in diffusion transformers (and LLMs like LLaMA) is gated-SiLU. One GEMM produces an output `C`, then the layer finishes by splitting it in half and multiplying:

```python
C = A @ B
output = SiLU(C[:, :N//2]) * C[:, N//2:]
```

That cuts the output width in half — two halves become one. Same story as RMSNorm: the math is cheap, but an unfused second kernel pays a full HBM round-trip. CUTLASS has no built-in epilogue for this "pair + reduce N/2" pattern, so fusing it means a custom visitor.

The catch is layout. For output column `n`, the pair is `gate = C[:, n]` and `up = C[:, n + N/2]` — separated by half of `N`. Those two values can easily land in different fragments, different subtiles, or even different CTAs. Synchronizing across tiles would kill the epilogue's parallel model.

![Naive layout: gate and up sit N/2 apart](blog_swiglu_layout.png)

Instead we permute the columns of `B` once during weight packing. The GEMM then produces interleaved pairs `[gate0, up0, gate1, up1, ...]` instead of two separated halves. With adjacency guaranteed, a custom EVT visitor applies SiLU and the multiply on adjacent elements in the same fragment, and stores the reduced result — one kernel, no cross-tile communication.

The full walkthrough — weight packing, the visitor hooks, and the EVT wiring — is in [Crafting Efficient Kernels with Epilogue Fusion](https://blog.fal.ai/crafting-efficient-kernels-with-epilogue-fusion/).


