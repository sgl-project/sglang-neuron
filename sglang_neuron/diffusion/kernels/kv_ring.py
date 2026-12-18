# SPDX-License-Identifier: Apache-2.0
"""The K max carry of the ring's K|V buffer, which the vendored QKV kernel (``kernels/wan``) writes and the FLUX ring
kernel (``kernels/flux``) reads, kept apart so that neither kernel imports the other."""

KMAX_CARRY_SCALE = 2.0**-64  # scale of the max ||k||^2 that kv_ring_kmax writes into bf16 pad keys, normal to 2**-46
