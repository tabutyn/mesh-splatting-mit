"""Shared integer coding for MVM3. Optional JIT changes no on-disk decisions."""

import struct

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f


# Byte-normalized range asymmetric numeral system. A decoder's state fits
# in 31 unsigned bits, including on JavaScript engines with signed shifts.
SCALE = 12
TOTAL = 1 << SCALE
LOW = 1 << 23


def model(histogram):
    """Give every observed symbol a slot, then distribute by largest remainder."""
    counts = np.asarray(histogram, dtype=np.int64)
    weights = np.zeros(counts.shape, dtype=np.int32)
    for i in np.flatnonzero(counts.any(axis=1)):
        row = counts[i]
        used = np.flatnonzero(row)
        total = row.sum()
        # Only give a mandatory slot to observations that would round to
        # zero. Repeating the allocation preserves very skewed distributions.
        left = TOTAL
        while True:
            small = row[used] * left < total
            if not small.any():
                break
            weights[i, used[small]] = 1
            left -= int(small.sum())
            total -= row[used[small]].sum()
            used = used[~small]
        q, rem = np.divmod(row[used] * left, total)
        extra = left - int(q.sum())
        q[np.argsort(-rem, kind="stable")[:extra]] += 1
        weights[i, used] = q
    return weights


def tables(weights):
    """Serialize sparse rows. The final weight is determined by normalization."""
    rows = np.flatnonzero(weights.any(axis=1))
    out = bytearray(struct.pack("<H", len(rows)))
    for i in rows:
        nonzero = np.flatnonzero(weights[i])
        out.extend(struct.pack("<HB", i, len(nonzero)-1))
        for j in nonzero[:-1]:
            out.append(j)
            weight = int(weights[i, j])
            if weight >= 128:
                out.append((weight & 127) | 128)
                weight >>= 7
            out.append(weight)
        out.append(nonzero[-1])
    return out


def read_tables(data, contexts):
    """Validate all frequencies before allocating the decode lookup."""
    weights = np.zeros((contexts, 256), np.int32)
    pos = 2
    previous = -1
    try:
        for _ in range(struct.unpack_from("<H", data)[0]):
            i, n = struct.unpack_from("<HB", data, pos)
            pos += 3
            if not previous < i < contexts:
                raise ValueError("Invalid entropy context")
            previous = i
            left, last = TOTAL, -1
            for k in range(n+1):
                sym = data[pos]
                pos += 1
                if sym <= last:
                    raise ValueError("Invalid entropy symbol order")
                last = sym
                weight = left
                if k < n:
                    weight = data[pos]
                    pos += 1
                    if weight >= 128:
                        high = data[pos]
                        pos += 1
                        if not high:
                            raise ValueError("Invalid entropy weight")
                        weight = (weight & 127) + 128 * high
                    if not 0 < weight < left:
                        raise ValueError("Invalid entropy distribution")
                weights[i, sym] = weight
                left -= weight
    except (struct.error, IndexError) as exc:
        raise ValueError("Truncated entropy table") from exc
    if pos != len(data):
        raise ValueError("Trailing entropy table bytes")
    lookup = np.zeros((contexts, TOTAL), np.uint8)
    symbols = np.arange(256, dtype=np.uint8)
    for i in np.flatnonzero(weights.any(axis=1)):
        lookup[i] = np.repeat(symbols, weights[i])
    return weights.ravel(), starts(weights), lookup.ravel()


def starts(weights):
    return (np.cumsum(weights, axis=1, dtype=np.int32) - weights).ravel()


@njit(cache=True)
def encode_symbols(tokens, weights, base):
    # Tokens pack a context in the upper bits and the symbol in the low byte.
    out = np.empty(4 + 2 * len(tokens), np.uint8)
    end = len(out)
    state = LOW
    for i in range(len(tokens)-1, -1, -1):
        token = tokens[i]
        freq = int(weights[token])
        if not freq:
            raise ValueError("Missing entropy symbol")
        while state >= ((LOW >> SCALE) << 8) * freq:
            end -= 1
            out[end] = state & 255
            state >>= 8
        state = ((state // freq) << SCALE) + state % freq + int(base[token])
    for b in range(4):
        out[end-4+b] = (state >> (8*b)) & 255
    return out[end-4:]


@njit(cache=True)
def encode_bits(values, widths):
    """Concatenate low bits first without byte-aligning individual codes."""
    out = np.empty(4*len(widths), np.uint8)
    pos, count, tail = 0, 0, 0
    for i in range(len(widths)):
        n = int(widths[i])
        tail |= int(values[i]) << count
        count += n
        while count >= 8:
            out[pos] = tail & 255
            pos += 1
            count -= 8
            tail >>= 8
    nbits = pos*8 + count
    if count:
        out[pos] = tail
        pos += 1
    return out[:pos], nbits


@njit(cache=True, inline="always")
def symbol(data, tables_, state, context):
    weights, base, lookup = tables_
    x, pos = int(state[0]), int(state[1])
    slot = x & (TOTAL-1)
    sym = int(lookup[(context << SCALE) + slot])
    index = (context << 8) + sym
    freq = int(weights[index])
    if not freq:
        raise ValueError("Missing entropy context")
    x = freq * (x >> SCALE) + slot - int(base[index])
    while x < LOW:
        if pos >= len(data):
            raise ValueError("Truncated entropy block")
        x = (x << 8) | int(data[pos])
        pos += 1
    state[0], state[1] = x, pos
    return sym


@njit(cache=True, inline="always")
def bits(data, state, width):
    pos, count, tail = int(state[2]), int(state[3]), int(state[4])
    while count < width:
        if pos >= len(data):
            raise ValueError("Truncated residual bits")
        tail |= int(data[pos]) << count
        pos += 1
        count += 8
    state[2], state[3], state[4] = pos, count-width, tail >> width
    return tail & ((1 << width)-1)


def begin(data):
    if len(data) < 4:
        raise ValueError("Missing entropy state")
    initial, = struct.unpack_from("<I", data)
    if not LOW <= initial < LOW * 256:
        raise ValueError("Invalid entropy state")
    return np.array([initial, 4, 0, 0, 0], np.int64)


def finish(state, data, tail, nbits):
    if (tuple(state[:2]) != (LOW, len(data)) or state[2] != len(tail)
            or 8 * state[2] - state[3] != nbits or state[4] != 0):
        raise ValueError("Unused entropy data or nonzero padding")
