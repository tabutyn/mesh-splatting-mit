"""Lossless, block-addressable geometry for MVM3.

An encoder can search predictor profiles without requiring the decoder to
reproduce the search. Positions, triangle IDs, winding and corner order are
all bit-exact. Each block depends only on the shared model.
"""

from itertools import chain, product
import struct
import zlib

import numpy as np

from . import _connectivity as connectivity
from . import _coordinates as coordinates
from . import _entropy as entropy
from .predict import BLOCK, VALENCE as CODING


_PREFIX = struct.Struct("<4sI")
_RECORD = struct.Struct("<III")
_MAX_MODEL = 1 << 20
_CONTEXTS = coordinates.CONTEXTS + connectivity.CONTEXTS


def _blocks(rows):
    for i in range(0, len(rows), BLOCK):
        yield rows[i:i+BLOCK]


def _hist(tokens):
    return np.bincount(tokens, minlength=_CONTEXTS*256).reshape(_CONTEXTS, 256)


def _sample_cost(rows, encoder, overhead=0):
    """Compare complete bitstreams on evenly spaced independent blocks."""
    blocks = list(_blocks(rows))
    if len(blocks) > 3:
        blocks = [blocks[0], blocks[len(blocks)//2], blocks[-1]]
    emitted = [encoder(block) for block in blocks]
    weights = entropy.model(sum(_hist(t) for t, _, _ in emitted))
    starts = entropy.starts(weights)
    overhead += len(entropy.tables(weights))
    size = 0
    for tokens, _, widths in emitted:
        size += len(entropy.encode_symbols(tokens, weights.ravel(), starts))
        size += (int(widths.sum())+7)//8
    return overhead + (size * len(rows)) // sum(map(len, blocks))


def _choose_axes(positions):
    if len(positions) < 256:
        return []
    axes = []
    grid = coordinates.coding_grid(axes)
    best = _sample_cost(positions, lambda b: coordinates.encode(b, grid))
    for threshold in (4, 8):
        candidate = coordinates.dictionary(positions, threshold)
        grid = coordinates.coding_grid(candidate)
        cost = _sample_cost(positions, lambda b: coordinates.encode(b, grid),
                            len(coordinates.serialize(candidate)))
        if cost < best:
            best, axes = cost, candidate
    return axes


def _choose_profile(faces, vertices):
    # Try rotated traversal without ever rotating a stored face. On small
    # inputs the simpler context model can win just on table size.
    profiles = [(1, True, 2), (0, True, 2), (2, True, 2), (1, False, 2),
                (1, True, 1), (0, True, 1), (1, False, 1), (1, True, 0)]
    return min(profiles, key=lambda p: _sample_cost(
        faces, lambda b: connectivity.encode(b, vertices, p)))


def _suffix_model(counts):
    """Spend a context only when the symbol saves its own table cost."""
    weights = entropy.model(counts)
    for k in np.flatnonzero(counts.any(axis=1)):
        used = weights[k] > 0
        bits = min(connectivity.PREFIX_BITS, int(k) & 31)
        prices = np.log2(entropy.TOTAL / weights[k, used])
        overhead = 8*(len(entropy.tables(weights[k:k+1]))-2)
        if np.dot(counts[k, used], bits-prices) <= overhead:
            weights[k] = 0
    return weights


def _section(rows, encoder, inherited=None, *, suffixes=False):
    def symbols(i, block):
        values = encoder(block)
        if inherited is None:
            return values
        # The per-row tokens include a mask when dictionaries are used.
        stride = len(values[0]) // len(block)
        keep = np.repeat(~inherited[i*BLOCK:i*BLOCK+len(block)], stride)
        return tuple(x[keep] for x in values)

    histogram = np.zeros((_CONTEXTS, 256), np.int64)
    if suffixes:
        extra = np.zeros((224, 256), np.int64)
    for i, block in enumerate(_blocks(rows)):
        emitted = symbols(i, block)
        histogram += _hist(emitted[0])
        if suffixes:
            connectivity.suffix_counts(extra, *emitted)
    weights = entropy.model(histogram)
    if suffixes:
        suffix_model = _suffix_model(extra)
        enabled = suffix_model.any(axis=1)
        weights = np.vstack((weights, suffix_model))
    base = entropy.starts(weights)
    result = bytearray()
    for i, block in enumerate(_blocks(rows)):
        tokens, values, widths = symbols(i, block)
        if suffixes:
            tokens, values, widths = connectivity.insert_suffixes(enabled, tokens, values, widths)
        ans = entropy.encode_symbols(tokens, weights.ravel(), base)
        tail, nbits = entropy.encode_bits(values, widths)
        crc = zlib.crc32(block)
        if len(ans)+len(tail) < block.nbytes:
            result.extend(_RECORD.pack(len(ans), nbits, crc))
            result.extend(ans)
            result.extend(tail)
        else:
            result.extend(_RECORD.pack(0, 0, crc))
            result.extend(memoryview(block).cast("B"))
    return weights, result, histogram


def _topology(faces, vertices, profile, passes):
    weights, data, histogram = _section(faces, lambda b: connectivity.encode(b, vertices, profile))
    if passes:
        from . import _optimal
        best_cost = None
        size = len(data) + len(entropy.tables(weights))
        for _ in range(passes):
            cost = _optimal.prices(histogram)
            model, candidate, histogram = _section(
                faces, lambda b: _optimal.encode(b, profile, cost))
            total = len(candidate) + len(entropy.tables(model))
            if total >= size:
                break
            best_cost = cost
            size, weights, data = total, model, candidate
        # Compare complete encoded blocks with the winning references fixed.
        # Short or noisy inputs can remain cheaper with plain packed bits.
        def winning(block):
            if best_cost is None:
                return connectivity.encode(block, vertices, profile)
            return _optimal.encode(block, profile, best_cost)

        model, candidate, _ = _section(faces, winning, suffixes=True)
        if len(candidate) + len(entropy.tables(model)) < size:
            return model, candidate
    return weights, data


def _refit_suffixes(faces, profile, weights, data, passes):
    """Reprice the winning traversal using its measured residual distribution."""
    from . import _optimal
    size = len(data) + len(entropy.tables(weights))
    for _ in range(passes):
        if len(weights) == _CONTEXTS:
            break
        cost = _optimal.prices(weights[:_CONTEXTS])
        extra = _optimal.suffix_prices(weights[_CONTEXTS:])
        model, trial, _ = _section(
            faces, lambda b: _optimal.encode(b, profile, cost, extra), suffixes=True)
        total = len(trial) + len(entropy.tables(model))
        if total >= size:
            break
        size, weights, data = total, model, trial
    return weights, data


def _position_section(positions, inherited, exhaustive):
    """Include the actual inherited mask, aliases and table sizes in the cost."""
    def candidate(axes):
        grid = coordinates.coding_grid(axes)
        model, data, _ = _section(positions, lambda b: coordinates.encode(b, grid), inherited)
        dictionary = coordinates.serialize(axes)
        return len(dictionary)+len(entropy.tables(model))+len(data), dictionary, model, data

    axes = _choose_axes(positions)
    best = candidate(axes)
    if not exhaustive:
        return best[1:]
    seen = {best[1]}
    ranked = [(best[0], axes)] if axes else []

    def consider(trial):
        nonlocal best, axes
        serialized = coordinates.serialize(trial)
        if serialized in seen:
            return
        seen.add(serialized)
        result = candidate(trial)
        if result[0] < best[0]:
            best, axes = result, trial
        return result[0]

    thresholds = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 128)
    absolute = (coordinates.dictionary(positions, t) for t in thresholds)
    local = coordinates.local_dictionaries(positions) if len(positions) >= 256 else ()
    consider([])
    for trial in chain(absolute, local):
        size = consider(trial)
        if size is not None:
            ranked.append((size, trial))
    # A long axis and a short one need not share a threshold. Compare
    # complete streams because the hit masks couple the three predictors.
    if axes:
        finalists = sorted(ranked, key=lambda r: r[0])[:12]
        for i in range(3):
            for _, trial in finalists:
                mixed = axes.copy()
                mixed[i] = trial[i]
                consider(mixed)
    return best[1:]


def encode_geometry(positions, faces, *, passes=0, inherited=None, exhaustive=False):
    """Encode uint16 positions and uint32 faces, optionally optimizing references.

    Each pass refits the symbol model and keeps only an actual byte saving.
    Exhaustive mode tries all 18 traversal profiles on the complete input.
    Only the final model and the chosen payloads go on the wire.
    """
    if type(passes) is not int or not 0 <= passes <= 32:
        raise ValueError("Expected 0 to 32 optimization passes")
    positions, faces = np.asarray(positions), np.asarray(faces)
    for array, dtype in ((positions, "<u2"), (faces, "<u4")):
        if (array.ndim != 2 or array.shape[1] != 3 or array.dtype != np.dtype(dtype)
                or not 1 <= len(array) < (1 << 29)):
            raise ValueError("Expected uint16 positions and uint32 triangles")
    if faces.max() >= len(positions):
        raise ValueError("Out-of-range triangle index")
    if inherited is not None:
        inherited = np.asarray(inherited)
        if (inherited.dtype != np.bool_ or inherited.shape != (len(positions),)
                or not inherited.any()):
            raise ValueError("Invalid inherited vertex mask")
    positions = np.ascontiguousarray(positions)
    # The shared visit kernel has a write path when used as a decoder.
    faces = np.require(faces, requirements=["C", "W"])
    dictionary, p_model, p_data = _position_section(positions, inherited, exhaustive)
    profile = _choose_profile(faces, len(positions))
    f_model, f_data = _topology(faces, len(positions), profile, passes)
    if exhaustive:
        size = len(f_data)+len(entropy.tables(f_model))
        for other in product(range(3), (True, False), (2, 1, 0)):
            if other == profile:
                continue
            trial, data = _topology(faces, len(positions), other, passes)
            total = len(data)+len(entropy.tables(trial))
            if total < size:
                profile, f_model, f_data, size = other, trial, data, total
        f_model, f_data = _refit_suffixes(faces, profile, f_model, f_data, passes)
    flags = int(bool(dictionary)) | (2 if inherited is not None else 0) | (4 if len(f_model) > _CONTEXTS else 0)
    meta = bytes((flags, *profile)) + dictionary
    f_model[:_CONTEXTS] += p_model
    meta += entropy.tables(f_model)
    return b"".join((_PREFIX.pack(b"VLB1", len(meta)), meta, p_data, f_data))


def _metadata(data):
    if len(data) < 6 or data[0] > 7 or data[1] > 2 or data[2] > 1 or data[3] > 2:
        raise ValueError("Invalid valence model flags")
    profile = data[1], bool(data[2]), data[3]
    axes, used = (coordinates.parse(data[4:]) if data[0] & 1 else
                  ([np.empty(0, "<u2")]*3, 0))
    contexts = _CONTEXTS + (224 if data[0] & 4 else 0)
    return tuple(axes), profile, entropy.read_tables(data[4+used:], contexts), bool(data[0] & 2)


def segments(data, vertices, triangles):
    """Yield the shared model, then independently decodable geometry records."""
    raw = memoryview(data).cast("B")
    if len(raw) < _PREFIX.size:
        raise ValueError("Missing valence header")
    magic, size = _PREFIX.unpack_from(raw)
    pos = size + _PREFIX.size
    if magic != b"VLB1" or not 6 <= size <= _MAX_MODEL or pos > len(raw):
        raise ValueError("Invalid valence header")
    yield raw[:pos]
    for count, stride in ((vertices, 6), (triangles, 12)):
        for start in range(0, count, BLOCK):
            expected = min(BLOCK, count-start) * stride
            if pos+_RECORD.size > len(raw):
                raise ValueError("Missing geometry block")
            length, nbits, _ = _RECORD.unpack_from(raw, pos)
            used = length + (nbits+7)//8 if length else expected
            end = pos + _RECORD.size + used
            if (not length and nbits or length and (length < 4 or used >= expected)
                    or end > len(raw)):
                raise ValueError("Invalid geometry block length")
            yield raw[pos:end]
            pos = end
    if pos != len(raw):
        raise ValueError("Trailing geometry blocks")


def decode_geometry(data, vertices, triangles, *, max_geometry_bytes=512 << 20, basis=None):
    """Decode with bounded output, strict entropy termination and per-block CRCs."""
    if (not all(type(n) is int and 1 <= n < 1 << 29 for n in (vertices, triangles))
            or max(6*vertices+12*triangles, memoryview(data).nbytes) > max_geometry_bytes):
        raise ValueError("Invalid valence geometry size")
    parts = segments(data, vertices, triangles)
    axes, profile, tables, dependent = _metadata(next(parts)[_PREFIX.size:])
    if dependent != (basis is not None):
        raise ValueError("Missing or unexpected parent coordinates")
    positions = np.empty((vertices, 3), "<u2")
    if dependent:
        inherited, parent = map(np.asarray, basis)
        if (inherited.dtype != np.bool_ or inherited.shape != (vertices,)
                or parent.dtype != np.dtype("<u2") or not inherited.any()
                or parent.shape != (inherited.sum(), 3)):
            raise ValueError("Inconsistent inherited positions")
        positions[inherited] = parent
    faces = np.empty((triangles, 3), "<u4")
    for rows in (positions, faces):
        for i, block in enumerate(_blocks(rows)):
            part = next(parts)
            length, nbits, crc = _RECORD.unpack_from(part)
            payload = np.frombuffer(part, np.uint8, offset=_RECORD.size)
            if length:
                ans, tail = payload[:length], payload[length:]
                state = entropy.begin(ans)
                if rows is positions:
                    mask = inherited[i*BLOCK:(i+1)*BLOCK] if dependent else None
                    coordinates.decode(block, axes, ans, tail, tables, state, mask)
                else:
                    connectivity.decode(block, vertices, profile, ans, tail, tables, state)
                entropy.finish(state, ans, tail, nbits)
            else:
                block.view(np.uint8).ravel()[:] = payload
                if rows is faces and (block.max() >= vertices or any(
                        np.any(block[:, i] == block[:, i-1]) for i in range(3))):
                    raise ValueError("Invalid raw triangle")
            if zlib.crc32(block) != crc:
                raise ValueError("Incorrect decoded geometry checksum")
    next(parts, None)  # run the final exact-length check
    if dependent and not np.array_equal(positions[inherited], parent):
        raise ValueError("Parent positions do not match")
    return positions, faces
