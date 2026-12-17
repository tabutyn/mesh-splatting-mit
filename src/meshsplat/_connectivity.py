"""Causal fan and valence prediction in the original triangle order."""

import numpy as np

from ._coordinates import CONTEXTS as FIRST
from ._entropy import bits, njit, symbol


CONTEXTS = 3 * 96
SUFFIX = FIRST + CONTEXTS - 32
PREFIX_BITS = 7
# A bounded cache, even for a block referencing millions of distant IDs.
# Check tags so a collision cannot credit a vertex with another one's degree.
EMPTY = 65536
OPEN = 2


@njit(cache=True, inline="always")
def _slot(fan, vertex):
    key = vertex & 65535
    return key if vertex >= 0 and fan[key, 0] == vertex else EMPTY


@njit(cache=True, inline="always")
def _reference(code, prev, fan, key, first, recent, head, j, mode):
    if code < 3:
        return prev[code]
    if mode == OPEN:
        if code < 5:
            return fan[key, code+2]
        if code < 7:
            return fan[first, code+2]
        if code == 7:
            return fan[key, 7]
        if code >= 24:
            if code == 24:
                return fan[key, 3]
            if code == 25:
                return fan[key, 2]
            if code == 26:
                return fan[first, 2]
            if code == 27:
                return fan[key, 4]
            if code == 28:
                return fan[key, 8]
            if code == 29:
                return fan[first, 5]
            return fan[_slot(fan, prev[1]), 5 if code == 30 else 7]
    if code == 3:
        return fan[key, 3]
    if code == 4 and j == 2:
        return fan[first, 2]
    if code == 5:
        return fan[key, 2]
    if code == 6 and j == 2:
        return fan[first, 3]
    if code == 7:
        return fan[key, 4]
    if 8 <= code < 24:
        return recent[(head-1-(code-8)) & 15]
    return -1


@njit(cache=True, inline="always")
def _context(valence, fan, first, key, prev, j):
    if not valence:
        return FIRST + 8*j
    if j == 0:
        middle = _slot(fan, prev[1])
        return (FIRST + 16*min(3, fan[first, 1]) + 4*min(3, fan[middle, 1])
                + min(3, fan[key, 1]))
    # On the second corner, 'first' and 'key' are the same vertex.
    # The previous triangle's last corner supplies independent information.
    if valence == OPEN and j == 1:
        key = _slot(fan, prev[2])
    return FIRST + 96*j + 24*min(3, fan[first, 1]) + 8*min(2, fan[key, 1] // 2)


@njit(cache=True, inline="always")
def _group(code):
    if code < 32:
        return 5 if code < 3 else 6 if code < 8 else 7
    return 0 if code == 32 else 1 if code <= 34 else 2 if code < 64 else 3 if code < 96 else 4


@njit(cache=True, inline="always")
def _edge(fan, key, side, opposite, other):
    # A reversed half-edge closes an existing fan. Remember two unmatched
    # neighbors on each side. Eviction only affects future prediction.
    if fan[key, opposite] == other:
        fan[key, opposite] = fan[key, opposite+1]
        fan[key, opposite+1] = -1
    elif fan[key, opposite+1] == other:
        fan[key, opposite+1] = -1
    else:
        fan[key, side+1] = fan[key, side]
        fan[key, side] = other


@njit(cache=True)
def _advance(face, prev, fan, recent, head, mode):
    for j in range(3):
        v = face[j]
        key = v & 65535
        if mode == OPEN:
            if fan[key, 0] != v:
                fan[key, 5:9] = -1
            _edge(fan, key, 5, 7, face[(j+2) % 3])
            _edge(fan, key, 7, 5, face[(j+1) % 3])
        fan[key, 1] = min(4, 1 + fan[key, 1]) if fan[key, 0] == v else 1
        fan[key, 0] = v
        fan[key, 2] = face[(j+1) % 3]
        fan[key, 3] = face[(j+2) % 3]
        fan[key, 4] = prev[j]
        prev[j] = v
        recent[head] = v
        head = (head+1) & 15
    return head


@njit(cache=True)
def suffix_counts(histogram, tokens, values, widths):
    # The low bit distinguishes the two signs of a zigzag displacement.
    # The high bits locate it in a magnitude interval. Interior bits are
    # much less predictable and can stay in the original packed bitstream.
    for i in range(len(tokens)):
        b = int(widths[i])
        if b:
            v = int(values[i])
            remain = max(0, b-PREFIX_BITS)
            category = (v & 1) | ((v >> (remain+1)) << 1)
            histogram[(tokens[i] & 255)-32, category] += 1


@njit(cache=True)
def insert_suffixes(enabled, tokens, values, widths):
    output = np.empty(2*len(tokens), np.int32)
    pos = 0
    for i in range(len(tokens)):
        t = tokens[i]
        output[pos] = t
        pos += 1
        b = int(widths[i])
        code = t & 255
        if b and enabled[code-32]:
            v = int(values[i])
            remain = max(0, b-PREFIX_BITS)
            category = (v & 1) | ((v >> (remain+1)) << 1)
            output[pos] = ((SUFFIX+code) << 8) | category
            pos += 1
            values[i] = (v >> 1) & ((1 << remain)-1)
            widths[i] = remain
    return output[:pos], values, widths


@njit(cache=True, inline="always")
def _suffix(data, tail, tables, state, code, b):
    ctx = SUFFIX + code
    end = (ctx << 8) + 255
    if b and end < len(tables[0]) and (tables[0][end] or tables[1][end]):
        category = symbol(data, tables, state, ctx)
        if category >= 1 << min(PREFIX_BITS, b):
            raise ValueError("Invalid residual prefix")
        remain = max(0, b-PREFIX_BITS)
        return ((category & 1) | (bits(tail, state, remain) << 1)
                | ((category >> 1) << (remain+1)))
    return bits(tail, state, b)


@njit(cache=True)
def _visit(rows, vertices, order, history, valence, encoding, output, stream):
    """Both directions advance the same fan only after a complete triangle."""
    tokens, values, widths = output
    data, tail, tables, state = stream
    fan = np.full((EMPTY+1, 9 if valence == OPEN else 5), -1, np.int32)
    fan[:, 1] = 0
    recent = np.full(16, -1, np.int32)
    prev = np.full(3, -1, np.int32)
    face = np.empty(3, np.int32)
    predictions = np.empty(7, np.int64)
    limit = (32 if valence == OPEN else 24) if history else 8
    predictors = 7 if valence == OPEN else 6
    front, tip, head, older = 0, 0, 0, 0
    for i in range(len(rows)):
        predictions[2] = min(prev[0], prev[1], prev[2]) + 1
        predictions[3] = max(prev[0], prev[1], prev[2]) + 1
        group = 0
        for j in range(3):
            last = face[j-1] if j else prev[2]
            key = _slot(fan, last)
            first = _slot(fan, face[0] if j else prev[0])
            context = _context(valence, fan, first, key, prev, j) + group
            predictions[0] = front
            predictions[1] = last + 1
            predictions[4] = prev[j] + 1
            predictions[5] = tip + 1
            predictions[6] = older + 1
            column = (j+order) % 3
            if encoding:
                v = np.int64(rows[i, column])
                code = -1
                for k in range(limit):
                    if v == _reference(k, prev, fan, key, first, recent, head, j, valence):
                        code = k
                        break
                if code < 0:
                    best, predictor = 1 << 32, 0
                    for k in range(predictors):
                        delta = v-predictions[k]
                        z = 2*delta if delta >= 0 else -2*delta-1
                        if z < best:
                            best, predictor = z, k
                    b = 0
                    while (2 << b) <= best+1:
                        b += 1
                    code = 32 + 32*predictor + b
                    values[i*3+j] = best+1 - (1 << b)
                    widths[i*3+j] = b
                tokens[i*3+j] = context*256 + code
            else:
                code = symbol(data, tables, state, context)
                if code < limit:
                    v = _reference(code, prev, fan, key, first, recent, head, j, valence)
                elif 32 <= code < 32*(predictors+1):
                    b = code & 31
                    if b > 30:
                        raise ValueError("Invalid residual width")
                    z = (1 << b) + _suffix(data, tail, tables, state, code, b) - 1
                    v = predictions[(code >> 5)-1] + ((z >> 1) ^ -(z & 1))
                else:
                    raise ValueError("Reserved connectivity symbol")
                if not 0 <= v < vertices:
                    raise ValueError("Invalid predicted vertex reference")
                rows[i, column] = v
            if code >= 64:
                tip = v
            group = _group(code)
            face[j] = v
            # Two fronts help when the triangulator alternates between
            # newly emitted vertices and a row farther back in the mesh.
            if v+64 < front:
                older = max(older, v)
            front = max(front, v+1)
        if face[0] == face[1] or face[1] == face[2] or face[2] == face[0]:
            raise ValueError("Repeated triangle vertex")
        head = _advance(face, prev, fan, recent, head, valence)


def _buffers(n):
    return np.empty(n, np.int32), np.zeros(n, np.uint32), np.zeros(n, np.uint8)


def encode(rows, vertices, profile):
    output = _buffers(rows.size)
    empty = np.empty(0, np.uint8)
    table = np.empty(0, np.int32)
    stream = (empty, empty, (table, table, empty), np.empty(0, np.int64))
    _visit(rows, vertices, *profile, True, output, stream)
    return output


def decode(rows, vertices, profile, data, tail, tables, state):
    _visit(rows, vertices, *profile, False, _buffers(0), (data, tail, tables, state))
