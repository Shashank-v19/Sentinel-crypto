import array
import hashlib
import numpy as np


def logistic_map(size, x0=0.5, r=3.99):
    """Generate a Logistic Map sequence as a float64 NumPy array."""
    seq = array.array('d', [0.0]) * size
    x = float(x0)
    r_val = float(r)
    for i in range(size):
        x = r_val * x * (1.0 - x)
        seq[i] = x
    return np.frombuffer(seq, dtype=np.float64).copy()


def logistic_map_bytes(size, x0=0.5, r=3.99):
    """Generate quantized uint8 Logistic Map chaos bytes using 1 byte per pixel."""
    buf = bytearray(size)
    x = float(x0)
    r_val = float(r)
    to_int = int
    for i in range(size):
        x = r_val * x * (1.0 - x)
        buf[i] = to_int(x * 255.0)
    return np.frombuffer(buf, dtype=np.uint8)


def apply_chaos_xor(image, features, session_id=None):
    """Symmetric Chaos + CNN-feature XOR cipher with minimal RAM allocations."""
    flat = np.asarray(image, dtype=np.uint8).ravel()
    n = flat.size

    x0 = float(np.sum(features)) % 1.0
    if session_id:
        h_val = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)
        x0_salt = h_val / 4294967295.0
        x0 = (x0 + x0_salt) % 1.0

    if x0 <= 0 or x0 >= 1:
        x0 = 0.5

    out = logistic_map_bytes(n, x0=x0)

    key_u8 = (np.asarray(features).ravel() * 255).astype(np.uint8)
    key_len = key_u8.size
    q, rem = divmod(n, key_len)
    if q:
        view = out[:q * key_len].reshape(q, key_len)
        view ^= key_u8
    if rem:
        out[q * key_len:] ^= key_u8[:rem]

    out ^= flat
    return out.reshape(image.shape)