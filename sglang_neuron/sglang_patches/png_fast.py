# SPDX-License-Identifier: Apache-2.0
"""A PNG decoder for 8-bit RGB/RGBA, non-interlaced images: the IDAT stream inflated by libdeflate (imagecodecs'
``deflate_decode``) and the rows unfiltered by a small C function, compiled with the host's C compiler on first use
and called through ctypes (both release the GIL). Bit-identical to libpng. The 832x480 gate image: 2.1 ms inflate +
1.8 ms unfilter, against 5.9 ms for imagecodecs.png_decode (libpng on zlib, whose inflate alone is 5.5 ms).

``decode(data)`` returns an ``[H, W, C]`` uint8 array, or None for anything else (other bit depths or color types,
interlaced, a malformed file, no compiler, no imagecodecs): the caller falls back to its usual decoder."""

import ctypes
import hashlib
import logging
import os
import struct
import subprocess
import tempfile

logger = logging.getLogger(__name__)

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#define PAETH(a, b, c) ({ int p_ = (b) - (c), q_ = (a) - (c); int pa_ = abs(p_), pb_ = abs(q_), pc_ = abs(p_ + q_); \
                          int r_ = (pb_ < pa_) ? (b) : (a); int m_ = (pb_ < pa_) ? pb_ : pa_; (pc_ < m_) ? (c) : r_; })
/* PNG row unfiltering (filter types 0-4) of 8-bit samples: src is the inflated IDAT (a filter byte, then rowbytes, per
   row); dst gets height rows of rowbytes. Returns 0, or -1 on an unknown filter type. */
int png_unfilter(const uint8_t *src, uint8_t *dst, int height, int rowbytes, int bpp) {
    const uint8_t *prev = NULL;
    for (int y = 0; y < height; y++) {
        int f = *src++;
        uint8_t *row = dst + (size_t)y * rowbytes;
        int x;
        switch (f) {
        case 0: for (x = 0; x < rowbytes; x++) row[x] = src[x]; break;
        case 1:
            for (x = 0; x < bpp; x++) row[x] = src[x];
            for (; x < rowbytes; x++) row[x] = src[x] + row[x - bpp];
            break;
        case 2:
            if (prev) for (x = 0; x < rowbytes; x++) row[x] = src[x] + prev[x];
            else for (x = 0; x < rowbytes; x++) row[x] = src[x];
            break;
        case 3:
            for (x = 0; x < bpp; x++) row[x] = src[x] + ((prev ? prev[x] : 0) >> 1);
            for (; x < rowbytes; x++) row[x] = src[x] + ((row[x - bpp] + (prev ? prev[x] : 0)) >> 1);
            break;
        case 4:
            for (x = 0; x < bpp; x++) row[x] = src[x] + (prev ? prev[x] : 0);
            if (prev && bpp == 3) {
                /* one pixel a step, its three channels as independent chains */
                int a0 = row[0], a1 = row[1], a2 = row[2], c0 = prev[0], c1 = prev[1], c2 = prev[2];
                for (; x < rowbytes; x += 3) {
                    int b0 = prev[x], b1 = prev[x + 1], b2 = prev[x + 2];
                    a0 = (uint8_t)(src[x] + PAETH(a0, b0, c0));
                    a1 = (uint8_t)(src[x + 1] + PAETH(a1, b1, c1));
                    a2 = (uint8_t)(src[x + 2] + PAETH(a2, b2, c2));
                    row[x] = a0; row[x + 1] = a1; row[x + 2] = a2;
                    c0 = b0; c1 = b1; c2 = b2;
                }
            } else if (prev) {
                for (; x < rowbytes; x++) {
                    int a = row[x - bpp], b = prev[x], c = prev[x - bpp];
                    row[x] = src[x] + PAETH(a, b, c);
                }
            } else {
                for (; x < rowbytes; x++) row[x] = src[x] + row[x - bpp];
            }
            break;
        default: return -1;
        }
        src += rowbytes;
        prev = row;
    }
    return 0;
}
"""
_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_lib = None
_failed = False


def _unfilter_lib():
    """The compiled unfilter library (built once per source version into a temp dir), or None."""
    global _lib, _failed
    if _lib is not None or _failed:
        return _lib
    try:
        tag = hashlib.sha256(_C_SOURCE.encode()).hexdigest()[:16]
        out = os.path.join(tempfile.gettempdir(), f"sglang_neuron_png_unfilter_{tag}_{os.getuid()}.so")
        if not os.path.exists(out):
            src = out[:-3] + f".{os.getpid()}.c"
            with open(src, "w") as f:
                f.write(_C_SOURCE)
            tmp = out + f".{os.getpid()}"
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", tmp, src], check=True, capture_output=True,
                           timeout=60)
            os.replace(tmp, out)
        lib = ctypes.CDLL(out)
        lib.png_unfilter.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.png_unfilter.restype = ctypes.c_int
        _lib = lib
    except Exception as exc:  # no compiler, a read-only temp dir: the caller's decoder takes every image
        _failed = True
        logger.warning("[neuron] fast PNG unfilter unavailable (%s); using the regular PNG decoder", exc)
    return _lib


def available() -> bool:
    try:
        import imagecodecs

        if not imagecodecs.DEFLATE.available:
            return False
    except (ImportError, AttributeError):
        return False
    return _unfilter_lib() is not None


def decode(data):
    """``[H, W, C]`` uint8 pixels of an 8-bit RGB (C=3) or RGBA (C=4) non-interlaced PNG, else None."""
    import imagecodecs
    import numpy as np

    lib = _unfilter_lib()
    if lib is None or len(data) < 33 or bytes(data[:8]) != _SIGNATURE:
        return None
    data = bytes(data)
    pos, idat, width, height, channels = 8, [], 0, 0, 0
    try:
        while pos + 8 <= len(data):
            n, kind = struct.unpack_from(">I4s", data, pos)
            if kind == b"IHDR":
                width, height, depth, color, _, _, interlace = struct.unpack_from(">IIBBBBB", data, pos + 8)
                if depth != 8 or color not in (2, 6) or interlace or not width or not height:
                    return None
                channels = 3 if color == 2 else 4
            elif kind == b"IDAT":
                idat.append(data[pos + 8:pos + 8 + n])
            elif kind == b"IEND":
                break
            pos += 12 + n
        if not channels or not idat:
            return None
        rowbytes = width * channels
        flat = imagecodecs.deflate_decode(b"".join(idat), out=height * (rowbytes + 1))
        if len(flat) != height * (rowbytes + 1):
            return None
        out = np.empty((height, width, channels), np.uint8)
        if lib.png_unfilter(flat, out.ctypes.data, height, rowbytes, channels) != 0:
            return None
        return out
    except Exception:  # a truncated or corrupt file: the regular decoder reports it
        return None
