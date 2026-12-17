"""Adaptive binary coding for one dense MVD1 refinement range.

All probabilities and the arithmetic state reset at a tile boundary. The
decoder needs only the byte range and its authenticated output length.
"""

import struct

import numpy as np

from ._entropy import njit


_MAX = 4 << 20
_MASK = (1 << 32) - 1


@njit(cache=True)
def _bit(counts, context, value, stream, state, writing):
    low, high, code, pos = state
    zero, one = counts[context]
    # Inclusive intervals, always split into two nonempty partitions.
    pivot = low + (high-low)*zero//(zero+one)
    if not writing:
        value = int(code > pivot)
    if value:
        low = pivot+1
    else:
        high = pivot
    counts[context, value] += 1
    if zero+one >= 512:
        for k in range(2):
            counts[context, k] = (counts[context, k]+1) >> 1
    while low >> 24 == high >> 24:
        if pos >= len(stream):
            raise ValueError("Truncated edge code")
        if writing:
            stream[pos] = low >> 24
        else:
            code = ((code << 8) | stream[pos]) & _MASK
        pos += 1
        low = (low << 8) & _MASK
        high = ((high << 8) | 255) & _MASK
    state[0], state[1], state[2], state[3] = low, high, code, pos
    return value


@njit(cache=True)
def _transform(raw, stream, first, writing):
    counts = np.ones((96+1024, 2), np.int32)
    counts[:16, 0] = 3
    state = np.array([0, _MASK, 0, 0], np.int64)
    if not writing:
        for i in range(4):
            state[2] = (state[2] << 8) | stream[i]
        state[3] = 4

    # A prefix tree for ordinal bytes. A continuation byte has a different
    # distribution from the start of a new run.
    previous = 0
    for i in range(first):
        group = 0 if previous == 0 else 1 if previous < 8 else 2 if previous < 128 else 3
        node = 1
        source = int(raw[i])
        for shift in range(7, -1, -1):
            bit = _bit(counts, 96+256*group+node, (source >> shift) & 1, stream, state, writing)
            node = node*2 + bit
        previous = node-256
        raw[i] = previous

    # Only a nonzero edge needs a sign and magnitude. Code the highest set
    # bit first, then the remaining bits with a model for each position.
    history, age, sign = 0, 0, 0
    for i in range(first, len(raw)):
        value = np.int64(raw[i])
        if value >= 128:
            value -= 256
        context = history + 4*min(3, age//5)
        active = _bit(counts, context, int(value != 0), stream, state, writing)
        history = (2*history + active) & 3
        if not active:
            raw[i] = 0
            age += 1
            continue
        age = 0
        sign = _bit(counts, 16+sign, int(value < 0), stream, state, writing)
        value = abs(value)
        if value > 127:
            raise ValueError("Invalid edge displacement")
        width = 0
        while width < 6:
            more = int(value >= (2 << width))
            if not _bit(counts, 18+width, more, stream, state, writing):
                break
            width += 1
        magnitude = 1 << width
        for k in range(width):
            bit = _bit(counts, 32+8*width+k, (value >> k) & 1, stream, state, writing)
            magnitude |= bit << k
        raw[i] = 256-magnitude if sign else magnitude
    low, _, code, pos = state
    if writing:
        if pos+4 > len(stream):
            raise ValueError("Edge output overflow")
        for i in range(4):
            stream[pos+i] = (low >> (24-8*i)) & 255
        return pos+4
    if pos != len(stream) or code != low:
        raise ValueError("Invalid edge code termination")
    return pos


def _prefix(data, expected, magic):
    if (type(expected) is not int or not 24 <= expected <= _MAX or len(data) < 24
            or data[:4] != magic):
        raise ValueError("Invalid range header")
    edges, indices = struct.unpack_from("<II", data, 16)
    if not edges or 24+edges+indices != expected:
        raise ValueError("Invalid range counts")
    return indices


def encode(raw):
    """Compress a validated dense MVD1 chunk without changing its ordinals."""
    indices = _prefix(raw, len(raw), b"MVD1")
    source = np.frombuffer(raw, dtype=np.uint8, offset=24).copy()
    # Binary probabilities stay above 1/514. Allow 14 decisions per byte.
    buf = np.empty(len(source)*20 + 8, np.uint8)
    n = _transform(source, buf, indices, True)
    return b"MVR1" + raw[4:24] + buf[:n].tobytes()


def decode(data, expected):
    """Rebuild the dense chunk for the standard structural checks."""
    indices = _prefix(data, expected, b"MVR1")
    if len(data) < 28 or len(data) > _MAX:
        raise ValueError("Invalid edge code length")
    raw = np.zeros(expected-24, np.uint8)
    # The shared JIT kernel also has a write branch for encoding.
    _transform(raw, np.frombuffer(data, np.uint8, offset=24).copy(), indices, False)
    return b"MVD1" + data[4:24] + raw.tobytes()
