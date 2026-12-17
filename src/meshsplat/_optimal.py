"""Optional rate optimization for the existing valence-v1 bitstream.

Several codes can name the same vertex. Picking the shortest residual can
make the next corner expensive: its probability model depends on the class
of the previous code. Solve all three corners together. No decisions or
new tables need to be sent to the decoder.
"""

import numpy as np

from ._connectivity import (EMPTY, OPEN, PREFIX_BITS, _advance, _buffers, _context,
                            _group, _reference, _slot)
from ._entropy import TOTAL, njit


def prices(histogram):
    """Costs in 1/256 bits, with a finite penalty for an unseen symbol."""
    smoothed = histogram.astype(np.float64) + .001
    probability = smoothed / smoothed.sum(axis=1, keepdims=True)
    return np.rint(-256*np.log2(probability)).astype(np.int32)


def suffix_prices(weights):
    """Cost of a residual's sign and high bits in the fitted suffix model."""
    widths = np.minimum(np.arange(len(weights)) % 32, PREFIX_BITS)
    # A disabled context sends the category verbatim. An enabled context
    # can make two equally wide displacements quite different in cost.
    cost = np.broadcast_to(widths[:, None]*256, weights.shape).astype(np.int32)
    enabled = weights.any(axis=1)
    total = TOTAL + (2.**widths[enabled, None])*.001
    cost[enabled] = np.rint(-256*np.log2((weights[enabled]+.001)/total)).astype(np.int32)
    return cost


@njit(cache=True, inline="always")
def _residual(prediction, vertex):
    difference = np.int64(vertex) - np.int64(prediction)
    n = (2*difference if difference >= 0 else -2*difference-1) + 1
    width = 0
    while (2 << width) <= n:
        width += 1
    return width, n - (1 << width)


@njit(cache=True)
def _choose(cost, extra, payload, codes, counts, contexts, face, tips, best, choice):
    # tips[0] is the predictor on entry. tips[1..3] are decoded corners.
    # Above code 63 the predictor changes to the current corner. Otherwise
    # it stays in place. The fan and frontier depend only on the vertices.
    for j in range(2, -1, -1):
        n = counts[j]
        for tip in range(j+1):
            width, tail = _residual(tips[tip]+1, face[j])
            payload[j, n] = tail
            codes[j, n] = 192 + width
            for group in range(8 if j else 1):
                if j and (3 <= group <= 4) != (tip == j):
                    continue
                context = contexts[j] + group
                minimum = 1 << 44
                for k in range(n+1):
                    code = codes[j, k]
                    score = np.int64(cost[context, code])
                    if code >= 32:
                        bits = code & 31
                        if bits and len(extra):
                            remain = max(0, bits-PREFIX_BITS)
                            value = payload[j, k]
                            category = (value & 1) | ((value >> (remain+1)) << 1)
                            score += remain*256 + extra[code-32, category]
                        else:
                            # Before fitting suffixes, favor a small alphabet.
                            score += 192*bits
                    if j < 2:
                        following = j+1 if code >= 64 else tip
                        score += best[j+1, following, _group(code)]
                    if score < minimum:
                        minimum = score
                        choice[j, tip, group] = k
                best[j, tip, group] = minimum


@njit(cache=True)
def _encode(rows, order, history, valence, cost, extra, output):
    tokens, values, widths = output
    fan = np.full((EMPTY+1, 9 if valence == OPEN else 5), -1, np.int32)
    fan[:, 1] = 0
    recent = np.full(16, -1, np.int32)
    prev = np.full(3, -1, np.int32)
    face = np.empty(3, np.int32)
    contexts = np.empty(3, np.int32)
    predictions = np.empty(6, np.int64)
    # At most 32 direct references, six residuals and one moving tip.
    codes = np.empty((3, 39), np.int32)
    payload = np.empty((3, 39), np.int64)
    counts = np.empty(3, np.int32)
    best = np.empty((3, 3, 8), np.int64)
    choice = np.empty((3, 3, 8), np.int32)
    tips = np.zeros(4, np.int64)
    limit = (32 if valence == OPEN else 24) if history else 8
    front, head, older = 0, 0, 0
    for i in range(len(rows)):
        predictions[2] = min(prev[0], prev[1], prev[2]) + 1
        predictions[3] = max(prev[0], prev[1], prev[2]) + 1
        for j in range(3):
            last = face[j-1] if j else prev[2]
            key = _slot(fan, last)
            first = _slot(fan, face[0] if j else prev[0])
            contexts[j] = _context(valence, fan, first, key, prev, j)
            vertex = np.int64(rows[i, (j+order) % 3])
            n = 0
            for k in range(limit):
                if vertex == _reference(k, prev, fan, key, first, recent, head, j, valence):
                    codes[j, n] = k
                    n += 1
            predictions[0] = front
            predictions[1] = last + 1
            predictions[4] = prev[j] + 1
            predictions[5] = older + 1
            for k in range(6 if valence == OPEN else 5):
                width, suffix = _residual(predictions[k], vertex)
                codes[j, n] = (224 if k == 5 else 32 + 32*k) + width
                payload[j, n] = suffix
                n += 1
            counts[j] = n
            face[j] = tips[j+1] = vertex
            if vertex+64 < front:
                older = max(older, vertex)
            front = max(front, vertex+1)

        _choose(cost, extra, payload, codes, counts, contexts, face, tips, best, choice)
        tip, group = 0, 0
        for j in range(3):
            k = choice[j, tip, group]
            p = i*3+j
            code = codes[j, k]
            if k == counts[j]:
                width, suffix = _residual(tips[tip]+1, face[j])
                code = 192 + width
                values[p] = suffix
            elif code >= 32:
                values[p] = payload[j, k]
            tokens[p] = (contexts[j]+group)*256 + code
            if code >= 32:
                widths[p] = code & 31
            if code >= 64:
                tip = j+1
            group = _group(code)
        tips[0] = tips[tip]
        head = _advance(face, prev, fan, recent, head, valence)


def encode(rows, profile, cost, extra=None):
    if extra is None:
        extra = np.empty((0, 0), np.int32)
    output = _buffers(rows.size)
    _encode(rows, *profile, cost, extra, output)
    return output
