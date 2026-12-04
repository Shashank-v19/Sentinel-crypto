import numpy as np

_CHUNK_SIZE = 524_288


def calculate_entropy(image):
    """Shannon entropy using zero-copy ravel and numpy bincount."""
    arr = np.asarray(image, dtype=np.uint8).ravel()
    counts = np.bincount(arr, minlength=256)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def npcr(img1, img2):
    """Number of Pixel Change Rate computed in cache-friendly chunks."""
    a1 = np.asarray(img1, dtype=np.uint8).ravel()
    a2 = np.asarray(img2, dtype=np.uint8).ravel()
    diff_count = 0
    for start in range(0, a1.size, _CHUNK_SIZE):
        end = start + _CHUNK_SIZE
        diff_count += int(np.count_nonzero(a1[start:end] != a2[start:end]))
    return float(diff_count) / a1.size * 100.0


def uaci(img1, img2):
    """Unified Average Change Intensity computed in uint8 chunks (low RAM)."""
    a1 = np.asarray(img1, dtype=np.uint8).ravel()
    a2 = np.asarray(img2, dtype=np.uint8).ravel()
    total_diff = 0
    for start in range(0, a1.size, _CHUNK_SIZE):
        end = start + _CHUNK_SIZE
        c1 = a1[start:end]
        c2 = a2[start:end]
        total_diff += int(np.sum(np.maximum(c1, c2) - np.minimum(c1, c2), dtype=np.uint64))
    return float(total_diff) / (a1.size * 255.0) * 100.0