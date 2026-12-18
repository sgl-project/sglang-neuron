"""What the nki that traces the kernels accepts, where nki releases differ."""

import nki


def _release(version: str) -> tuple:
    """The (major, minor) of an nki version string.

    Example:
        >>> _release("0.8.0")
        (0, 8)
    """
    major, minor = version.split("+", 1)[0].split(".")[:2]
    return int(major), int(minor)


PARTITION_STEP_ACCESS = _release(nki.__version__) < (0, 8)
"""Whether an SBUF access may skip partitions (a partition step above 1, e.g. ``t[r:128:32, :]``). nki 0.8 refuses
one when it builds the instruction's operand (the partition stride must equal the tensor's free size), so on nki 0.8 a
DMA that writes or reads such partitions is issued as DMAs over consecutive partitions instead, with the same bytes
to the same partitions."""

QUADRANT_PARTITIONS = 32
"""Partitions of one SBUF quadrant."""


def quadrant_pairs(t, partition: int, quadrants: int, columns: slice = None):
    """The view of SBUF tensor ``t`` over partitions ``partition + 32 q + j``, ``q < quadrants`` and ``j < 2`` (``q``
    outer), and ``columns`` of each (None: all).

    The 2 neighboring partitions of each quadrant form one multi-row partition (``ap(partition_axes=...)``, nki 0.8),
    the closest nki 0.8 comes to a partition step: the innermost partition row must step by one partition. Only a
    hardware-DGE ``dma_copy`` takes such an operand, with no ``scalar_offset`` on it (put it on the HBM operand). A DMA
    moves its partitions on as many DMA engines, and engines writing one group of 8 partitions share its bandwidth, so
    2 partitions in each of 4 quadrants load faster than 4 neighboring partitions of one quadrant.
    """
    free = t.get_pattern()[0][0]
    start = 0 if columns is None else (columns.start or 0)
    width = t.shape[1] - start if columns is None or columns.stop is None else columns.stop - start
    if quadrants == 1:
        return t[partition : partition + 2, start : start + width]
    return t.ap(
        pattern=[[QUADRANT_PARTITIONS * free, quadrants], [free, 2], [1, width]],
        offset=partition * free + start,
        partition_axes=[0, 1],
    )
