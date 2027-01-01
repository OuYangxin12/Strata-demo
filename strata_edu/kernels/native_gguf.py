"""Compressed GGUF expert projections. Each program reduces one output row."""
import torch
import triton
import triton.language as tl


@triton.jit
def _byte(p):
    return tl.load(p).to(tl.int32)


@triton.jit
def _half(bits):
    return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _linear(X, W, Grid, Signs, Out, K: tl.constexpr, N: tl.constexpr,
            TYPE: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr,
            Plan=None, Stage=None, Scores=None, STRIDE: tl.constexpr = 0,
            TOP: tl.constexpr = 0, DOWN: tl.constexpr = 0):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    src = batch
    base = W
    if STRIDE:
        # Each descriptor selects a resident slot or a negative staging index.
        # Cast before multiplication: the cache may span many GiB.
        slot = tl.load(Plan + batch * 3).to(tl.int64)
        ref = tl.load(Plan + batch * 3 + 1)
        if slot < 0:
            base = Stage + (-1 - slot) * STRIDE
        else:
            base = W + slot * STRIDE
        if DOWN:
            base = base + DOWN
        else:
            src = ref // TOP
    pos = tl.arange(0, BLOCK)
    # Reuse the first valid column for inactive lanes, with a zero activation.
    k = tl.where(pos < K, pos, 0)
    x = tl.load(X + src * K + pos, mask=pos < K, other=0.).to(tl.float32)
    if TYPE == "Q2_0":
        p = base + ((row * K + k) // 64) * 18
        d = _half(_byte(p) | (_byte(p + 1) << 8))
        q = (_byte(p + 2 + k % 64 // 4) >> (2 * (k % 4))) & 3
        weight = d * (q - 1)
    else:
        p = base + ((row * K + k) // 256) * SIZE
        j = k % 256 // 8
        g = j // 4
        lane = k % 8
        if TYPE == "IQ1_M":
            s = p + 48
            bits = ((_byte(s+1) >> 4) | (_byte(s+3) & 240) |
                    ((_byte(s+5) & 240) << 4) | ((_byte(s+7) & 240) << 8))
            sp = s + (j // 8) * 2
            scale = ((_byte(sp) | (_byte(sp + 1) << 8)) >> (3 * (j // 2 % 4))) & 7
            nib = _byte(p + 32 + j // 2) >> ((j % 2) * 4)
            idx = _byte(p + j) | ((nib & 7) << 8)
            grid = tl.load(Grid + idx * 8 + lane)
            weight = _half(bits) * (2 * scale + 1) * (grid + tl.where((nib & 8) == 0, 0.125, -0.125))
        else:
            d = _half(_byte(p) | (_byte(p + 1) << 8))
            if TYPE == "IQ2_S":
                high = (_byte(p + 66 + g) >> (2 * (j % 4))) & 3
                idx = _byte(p + 2 + j) | (high << 8)
                sign = _byte(p + 34 + j)
                scale = (_byte(p + 74 + g) >> (4 * (j // 2 % 2))) & 15
            else:
                q = p + 2 + g * 8
                idx = _byte(q + j % 4)
                word = _byte(q+4) | (_byte(q+5) << 8) | (_byte(q+6) << 16) | (_byte(q+7) << 24)
                sign = _byte(Signs + ((word >> (7 * (j % 4))) & 127))
                scale = (word >> 28) & 15
            grid = tl.load(Grid + idx * 8 + lane)
            weight = d * (scale + 0.5) * 0.25 * grid * tl.where(((sign >> lane) & 1) == 0, 1., -1.)
    value = tl.sum(weight * x, axis=0)
    if DOWN:
        dest = tl.load(Plan + batch * 3 + 2)
        target = Out + dest * (N + 4)
        tl.store(target + row, value)
        if row == 0:
            tl.store(target + N, tl.load(Scores + ref))
    else:
        tl.store(Out + batch * N + row, value)


@triton.jit
def _combine(Parts, Out, H: tl.constexpr, TOP: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0., tl.float32)
    # Same sequential accumulation order as add_(..., alpha=score) in the oracle.
    for rank in tl.static_range(TOP):
        part = Parts + (token * TOP + rank) * (H + 4)
        acc = tl.fma(tl.load(part + col, mask=col < H, other=0.), tl.load(part + H), acc)
    tl.store(Out + token * H + col, acc, mask=col < H)


class NativeKernels:
    def __init__(self, device, tables):
        self.grids = {kind: torch.tensor(tables._grid(name), device=device, dtype=torch.float32).contiguous()
                      for kind, name in (("IQ2_S", "iq2s"), ("IQ2_XXS", "iq2xxs"), ("IQ1_M", "iq1s"))}
        self.signs = torch.tensor(list(tables.T.KSIGNS_IQ2XS), dtype=torch.uint8, device=device)

    def linear(self, x, weights, kind, rows):
        from strata_edu.loaders.gguf_io import BLOCK_GEOMETRY
        if (x.ndim != 2 or x.device != self.signs.device or weights.device != x.device
                or weights.dtype != torch.uint8 or not weights.is_contiguous()):
            raise ValueError("Expected a CUDA activation matrix and contiguous uint8 weights on the same GPU")
        k = x.shape[1]
        block, size = BLOCK_GEOMETRY[kind]
        if kind not in (*self.grids, "Q2_0") or k % block or weights.numel() != rows * k // block * size:
            raise ValueError(f"Invalid {kind} projection geometry")
        out = torch.empty((len(x), rows), device=x.device, dtype=torch.float32)
        _linear[(rows, len(x))](x.contiguous(), weights, self.grids.get(kind, self.signs),
                               self.signs, out, k, rows, kind, size, triton.next_power_of_2(k))
        return out

    def expert(self, x, blob, fmt):
        gu = self.linear(x, blob[:fmt.down_offset], fmt.kind, 2 * fmt.inter)
        gate, up = gu.chunk(2, -1)
        hidden = torch.nn.functional.silu(gate) * up
        return self.linear(hidden, blob[fmt.down_offset:], "Q2_0", x.shape[1])

    def upload_plan(self, descriptors):
        return torch.tensor(descriptors, dtype=torch.int32, device="cpu",
                            pin_memory=True).to(self.signs.device, non_blocking=True)

    def grouped(self, x, arena, stage, stride, fmt, plan, scores, parts):
        """Two projection launches per group, independent of expert count."""
        from strata_edu.loaders.gguf_io import BLOCK_GEOMETRY

        h, d = x.shape[1], fmt.inter
        count = len(plan)
        gu = torch.empty((count, 2*d), device=x.device, dtype=torch.float32)
        grid = self.grids[fmt.kind]
        _linear[(2*d, count)](x, arena, grid, self.signs, gu, h, 2*d, fmt.kind,
                              BLOCK_GEOMETRY[fmt.kind][1], triton.next_power_of_2(h),
                              plan, stage, scores, stride, scores.shape[1], 0)
        gate, up = gu.chunk(2, -1)
        hidden = torch.nn.functional.silu(gate) * up
        _linear[(h, count)](hidden, arena, grid, self.signs, parts, d, h, "Q2_0",
                            18, triton.next_power_of_2(d), plan, stage, scores,
                            stride, scores.shape[1], fmt.down_offset)

    def combine(self, x, parts, top):
        out = torch.empty_like(x)
        _combine[(triton.cdiv(x.shape[1], 256), len(x))](parts, out, x.shape[1], top, 256)
        return out
