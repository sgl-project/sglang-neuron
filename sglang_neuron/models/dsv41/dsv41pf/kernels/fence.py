"""LNC2 fence before a collective (NKI): out = x, copied after both physical cores have finished writing x.

On LNC2 the compiler splits an XLA op across the two cores; a collective that consumes its output can start reading
before the other core's half is written (the gathered rows are then the buffer's initial zeros: observed in the
decoder tail's window-KV all-gather, rows of one core missing in some runs). The entry core_barrier on x orders this
copy after both halves; the exit barrier orders the collective after both halves of the copy.
"""
import nki
import nki.isa as nisa
import nki.language as nl

CHUNK = 1 << 20  # elements a DMA


@nki.jit
def fence_kernel(x):
    """x [2, H] (any dtype; the caller's flat buffer viewed as two halves) -> a copy; program p copies half p."""
    two, H = x.shape
    assert two == 2
    out = nl.ndarray((2, H), dtype=x.dtype, buffer=nl.shared_hbm, name="fence_out")
    nisa.core_barrier(x, (0, 1))
    pid = nl.program_id(0)
    for c0 in range(0, H, CHUNK):
        n = min(CHUNK, H - c0)
        nisa.dma_copy(dst=out.ap(pattern=[[H, 1], [1, n]], offset=pid * H + c0),
                      src=x.ap(pattern=[[H, 1], [1, n]], offset=pid * H + c0), name=f"fence_{c0}")
    nisa.core_barrier(out, (0, 1))
    return out
