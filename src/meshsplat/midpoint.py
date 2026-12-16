"""Conservative absolute-depth fallback for partially visible edge profiles."""

import numpy as np


def recover_midpoints(matches, lengths, stats):
    """Return row IDs and signed distances for otherwise unresolved edges.

    Input columns are distinct matching cameras for ONE reference and scale.
    Each triplet is in units of edge length. The patch matcher has already
    rejected ambiguous peaks, poor visibility and near-duplicate viewpoints.
    No endpoint is required here. Never pool multiple scales as more votes.
    """
    middle = matches[:, :, 1]
    finite = np.isfinite(middle)
    count = finite.sum(axis=1)
    rows = np.flatnonzero((count >= 3) & np.isfinite(lengths) & (lengths > 0))
    stats[0] += len(lengths)
    if not len(rows):
        return rows, np.empty(0, dtype=np.float64)

    values = np.where(finite[rows], middle[rows], np.inf)
    ordered = np.sort(values, axis=1)
    n = count[rows]
    index = np.arange(len(rows))
    median = .5 * (ordered[index, n // 2] + ordered[index, (n - 1) // 2])
    agree = np.abs(values - median[:, None]) <= .085
    votes = agree.sum(axis=1)
    mean = np.where(agree, values, 0.).sum(axis=1) / np.maximum(votes, 1)
    residual = np.where(agree, values - mean[:, None], 0.)
    error = np.sqrt((residual * residual).sum(axis=1) /
                    np.maximum(votes * (votes - 1), 1))
    # Reject split depth modes, uncertain clusters, and large jumps between
    # surfaces. Absolute depth retains registration bias, so attenuate it.
    valid = ((votes >= 3) & (2 * votes > n) & (error <= .037) &
             (np.abs(mean) < .36) & (np.abs(mean) > np.maximum(.045, 2 * error)))
    selected = rows[valid]
    offsets = .70 * mean[valid] * lengths[selected]
    stats[1:] += (len(selected), np.count_nonzero(offsets))
    return selected, offsets
