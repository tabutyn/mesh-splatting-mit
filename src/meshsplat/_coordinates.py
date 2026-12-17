"""Exact coding of quantized coordinates, with optional per-axis dictionaries."""

import struct

import numpy as np

from ._entropy import bits, njit, symbol


CONTEXTS = 8 + 3*64


def dictionary(positions, threshold):
    """Repeated coordinates are common on meshed grids, including irregular grids."""
    axes = []
    for values in positions.T:
        histogram = np.bincount(values, minlength=65536)
        peaks = np.flatnonzero(histogram[1:-1] > max(2, threshold * histogram.mean())) + 1
        axes.append(np.r_[0, peaks, 65535].astype("<u2"))
    return axes


def local_dictionaries(positions):
    """Try peaks relative to nearby bins on each axis of a nonuniform grid."""
    hist = np.stack([np.bincount(col, minlength=65536) for col in positions.T])
    # The global contribution keeps isolated, low-count outliers from
    # earning a two-byte entry just because their surroundings are empty.
    floor = hist.mean(axis=1, keepdims=True) / 5
    for radius in (16, 64, 256):
        padded = np.pad(hist, ((0, 0), (radius+1, radius)))
        prefix = np.cumsum(padded, axis=1)
        span = 2*radius+1
        nearby = (prefix[:, span:]-prefix[:, :-span]-hist) / (span-1)
        for threshold in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32):
            peaks = hist > np.maximum(2, (nearby+floor)*threshold)
            yield [np.r_[0, np.flatnonzero(row[1:-1])+1, 65535].astype("<u2")
                   for row in peaks]


def serialize(axes):
    return b"".join(struct.pack("<H", len(axis)-2) + axis[1:-1].tobytes() for axis in axes)


def parse(data):
    axes = []
    pos = 0
    for _ in range(3):
        if pos+2 > len(data):
            raise ValueError("Missing axis dictionary")
        n, = struct.unpack_from("<H", data, pos)
        pos += 2
        if n > 65534 or pos+2*n > len(data):
            raise ValueError("Invalid axis dictionary size")
        values = np.frombuffer(data, "<u2", n, pos)
        axis = np.r_[0, values, 65535].astype("<u2")
        if np.any(axis[1:] <= axis[:-1]):
            raise ValueError("Unsorted axis dictionary")
        axes.append(axis)
        pos += 2*n
    return axes, pos


def coding_grid(axes):
    """Map each coordinate to a rank and a truncated binary code inside its gap."""
    if not axes:
        return np.empty((0, 0, 3), np.int32)
    grid = np.empty((3, 65536, 3), np.int32)
    x = np.arange(65536)
    for j, axis in enumerate(axes):
        rank = np.searchsorted(axis, x, side="right") - 1
        # A set mask bit excludes the two dictionary endpoints. In a gap
        # with n possible values, cut of them fit in floor(log2(n)) bits.
        first = axis[rank].astype(np.int32)
        n = axis[np.minimum(rank+1, len(axis)-1)] - first - 1
        width = np.floor(np.log2(np.maximum(n, 1))).astype(np.int32)
        cut = (2 << width) - n
        offset = x - first - 1
        long = offset >= cut
        code = np.where(long, ((offset+cut) >> 1) | (((offset+cut) & 1) << width), offset)
        grid[j, :, 0] = rank
        grid[j, :, 1] = np.where(offset >= 0, code, 0)
        # Zero means an exact dictionary hit. A single interior value can
        # have a zero-bit payload, so store the width plus one.
        grid[j, :, 2] = np.where(offset >= 0, width + long + 1, 0)
    return grid


@njit(cache=True)
def encode(rows, grid):
    indexed = len(grid) > 0
    size = len(rows) * (4 if indexed else 3)
    tokens = np.empty(size, np.int32)
    widths = np.zeros(size, np.uint8)
    values = np.zeros(size, np.uint32)
    previous = np.zeros(3, np.int64)
    activity = np.zeros(3, np.int64)
    ptr, mask = 0, 0
    for i in range(len(rows)):
        before = mask
        if indexed:
            mask = 0
            for j in range(3):
                if grid[j, rows[i, j], 2]:
                    mask |= 1 << j
            tokens[ptr] = before*256 + mask
            ptr += 1
        for j in range(3):
            v, offset, width = int(rows[i, j]), 0, 0
            if indexed:
                v, offset, width = grid[j, v]
            context = 8 + 64*j + (before*8+mask if indexed else activity[j])
            delta = ((v - previous[j] + 32768) & 65535) - 32768
            previous[j] = v
            activity[j] = min(abs(delta), 3)
            # Four leading mantissa bits share a symbol with the exponent.
            scaled = (2*delta if delta >= 0 else -2*delta-1) + 16
            b = 0
            while scaled >= (32 << b):
                b += 1
            tokens[ptr] = (context << 8) + 16*b + (scaled >> b) - 16
            values[ptr] = (scaled & ((1 << b)-1)) | (int(offset) << b)
            widths[ptr] = b + max(0, width-1)
            ptr += 1
    return tokens, values, widths


@njit(cache=True)
def decode(rows, axes, data, tail, tables, state, inherited=None):
    indexed = len(axes[0]) > 0
    previous = np.zeros(3, np.int64)
    activity = np.zeros(3, np.int64)
    mask = 0
    for i in range(len(rows)):
        before = mask
        if inherited is not None and inherited[i]:
            # The parent supplied these exact words. Advance the predictive
            # state as if they had been sent, without consuming any bits.
            mask = 0
            for j in range(3):
                v = int(rows[i, j])
                rank = v
                if indexed:
                    axis = axes[j]
                    rank = np.searchsorted(axis, v, side="right") - 1
                    if axis[rank] != v:
                        mask |= 1 << j
                delta = ((rank - previous[j] + 32768) & 65535) - 32768
                previous[j] = rank
                activity[j] = min(abs(delta), 3)
            continue
        if indexed:
            mask = symbol(data, tables, state, before)
            if mask > 7:
                raise ValueError("Invalid coordinate mask")
        for j in range(3):
            context = 8 + 64*j + (before*8+mask if indexed else activity[j])
            token = symbol(data, tables, state, context)
            b = token >> 4
            code = ((16 + (token & 15)) << b) + bits(tail, state, b) - 16
            if code > 65535:
                raise ValueError("Invalid coordinate residual")
            delta = (code >> 1) ^ -(code & 1)
            rank = (previous[j] + delta) & 65535
            activity[j] = min(abs(delta), 3)
            previous[j] = rank
            v = rank
            if indexed:
                axis = axes[j]
                if rank >= len(axis):
                    raise ValueError("Invalid coordinate rank")
                v = int(axis[rank])
                if mask & (1 << j):
                    if rank+1 >= len(axis) or int(axis[rank+1]) <= v+1:
                        raise ValueError("Invalid coordinate gap")
                    n = int(axis[rank+1]) - v - 1
                    width = 0
                    while (2 << width) <= n:
                        width += 1
                    cut = (2 << width) - n
                    offset = bits(tail, state, width)
                    if offset >= cut:
                        offset = 2*offset + bits(tail, state, 1) - cut
                    v += 1 + offset
            rows[i, j] = v
