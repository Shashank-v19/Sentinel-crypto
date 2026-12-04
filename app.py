import os
import io
import re
import hmac
import zlib
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image, PngImagePlugin
import onnxruntime as ort
from encryption import encrypt_image
from decryption import decrypt_image
from metrics import calculate_entropy, npcr, uaci
import uuid
import hashlib

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 86400

# ---------------------------------------------------------------------------
# Storage: use persistent static/uploads locally; fall back to /tmp on
# read-only serverless filesystems (e.g. Vercel).
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
TMP_UPLOAD_FOLDER = "/tmp/uploads"


def _resolve_upload_folder():
    try:
        os.makedirs(LOCAL_UPLOAD_FOLDER, exist_ok=True)
        probe = os.path.join(LOCAL_UPLOAD_FOLDER, ".write_test")
        with open(probe, "wb") as f:
            f.write(b"ok")
        os.remove(probe)
        return LOCAL_UPLOAD_FOLDER
    except OSError:
        os.makedirs(TMP_UPLOAD_FOLDER, exist_ok=True)
        return TMP_UPLOAD_FOLDER


UPLOAD_FOLDER = _resolve_upload_folder()
SESSION_META_KEY = "SentinelCryptoSession"
MAX_INLINE_DATA_URL_BYTES = 2_500_000

# ---------------------------------------------------------------------------
# ONNX Runtime — encoder model (tuned for low-RAM / low-core systems)
# Output shape: (1, 8, 8, 64) → flattened to 4096-dim feature vector
# ---------------------------------------------------------------------------
_ONNX_PATH = os.path.join(os.path.dirname(__file__), "models", "encoder.onnx")
_ort_opts = ort.SessionOptions()
_ort_opts.intra_op_num_threads = 1
_ort_opts.inter_op_num_threads = 1
_ort_opts.enable_mem_pattern = True
_ort_opts.enable_cpu_mem_arena = True
_session = ort.InferenceSession(_ONNX_PATH, sess_options=_ort_opts, providers=["CPUExecutionProvider"])
_input_name  = _session.get_inputs()[0].name
_output_name = _session.get_outputs()[0].name


def run_inference(image_norm_32x32):
    """Run ONNX encoder → flat 1-D float32 feature vector (4096,)."""
    inp = np.expand_dims(image_norm_32x32, axis=0).astype(np.float32)
    out = _session.run([_output_name], {_input_name: inp})[0][0]  # (8,8,64)
    return out.flatten()


# ---------------------------------------------------------------------------
# Image helpers (Pillow only — no OpenCV)
# ---------------------------------------------------------------------------
def decode_image(file_bytes):
    """Raw bytes → numpy BGR uint8 array."""
    with Image.open(io.BytesIO(file_bytes)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def load_image_and_norm(file_bytes, size=(32, 32)):
    """Decode uploaded image once → (BGR uint8 array, normalized 32x32 float32)."""
    with Image.open(io.BytesIO(file_bytes)) as img:
        rgb_img = img.convert("RGB")
        image_bgr = np.asarray(rgb_img, dtype=np.uint8)[:, :, ::-1].copy()
        image_norm = np.asarray(rgb_img.resize(size), dtype=np.float32) / 255.0
    return image_bgr, image_norm


def save_image(numpy_bgr, path):
    """numpy BGR uint8 → PNG on disk."""
    Image.fromarray(numpy_bgr[:, :, ::-1].astype(np.uint8)).save(path, format="PNG")


def image_to_bytes(numpy_bgr, metadata=None, compress_level=4):
    """numpy BGR uint8 → PNG bytes, optionally embedding PNG tEXt metadata."""
    buf = io.BytesIO()
    pnginfo = None
    if metadata:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in metadata.items():
            pnginfo.add_text(k, v)
    Image.fromarray(numpy_bgr[:, :, ::-1].astype(np.uint8)).save(
        buf, format="PNG", pnginfo=pnginfo, compress_level=compress_level
    )
    return buf.getvalue()


def _derive_session_keys(session_id):
    """Derive independent encryption and MAC keys from the session ID."""
    sid_bytes = session_id.strip().encode("utf-8")
    enc_key = hashlib.sha256(b"sentinel-enc-v1:" + sid_bytes).digest()
    mac_key = hashlib.sha256(b"sentinel-mac-v1:" + sid_bytes).digest()
    return enc_key, mac_key


def _keystream(enc_key, length):
    """Generate a deterministic byte stream of `length` bytes from `enc_key`."""
    blocks = []
    generated = 0
    counter = 0
    while generated < length:
        block = hashlib.sha256(enc_key + counter.to_bytes(4, "big")).digest()
        blocks.append(block)
        generated += len(block)
        counter += 1
    return b"".join(blocks)[:length]


def seal_features(features, session_id):
    """Compress, encrypt, and HMAC-authenticate CNN features under `session_id`."""
    raw = np.asarray(features, dtype=np.float32).tobytes()
    compressed = zlib.compress(raw, level=9)
    enc_key, mac_key = _derive_session_keys(session_id)
    stream = _keystream(enc_key, len(compressed))
    ciphertext = bytes(a ^ b for a, b in zip(compressed, stream))
    tag = hmac.new(mac_key, ciphertext, hashlib.sha256).digest()
    return base64.b64encode(b"\x01" + tag + ciphertext).decode("ascii")


def unseal_features(token, session_id):
    """Verify HMAC and decrypt CNN features using `session_id`."""
    payload = base64.b64decode(token.encode("ascii"), validate=True)
    if len(payload) < 34 or payload[0] != 1:
        raise ValueError("Corrupted session metadata.")
    tag = payload[1:33]
    ciphertext = payload[33:]
    enc_key, mac_key = _derive_session_keys(session_id)
    expected_tag = hmac.new(mac_key, ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Invalid Session Key for this encrypted image.")
    stream = _keystream(enc_key, len(ciphertext))
    compressed = bytes(a ^ b for a, b in zip(ciphertext, stream))
    raw = zlib.decompress(compressed)
    features = np.frombuffer(raw, dtype=np.float32).copy()
    if features.size == 0:
        raise ValueError("Invalid feature payload.")
    return features


def extract_session_metadata(file_bytes):
    """Read sealed session token from PNG metadata if present."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            return img.info.get(SESSION_META_KEY)
    except Exception:
        return None


def _build_image_response_url(png_bytes, filename):
    """Return an inline data URL (stateless) when within payload limits, else /uploads/<filename>."""
    if len(png_bytes) <= MAX_INLINE_DATA_URL_BYTES:
        encoded = base64.b64encode(png_bytes).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return f"/uploads/{filename}"


def resize_and_normalise(file_bytes, size=(32, 32)):
    """Returns (H,W,3) float32 in [0,1] for the encoder."""
    return np.array(
        Image.open(io.BytesIO(file_bytes)).convert("RGB").resize(size),
        dtype=np.float32
    ) / 255.0


# ---------------------------------------------------------------------------
# Route: serve files from /tmp/uploads
# (Vercel can't serve /tmp via static folder)
# ---------------------------------------------------------------------------
@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route('/')
def sender_page():
    return render_template('sender.html')


@app.route('/receiver')
def receiver_page():
    return render_template('receiver.html')


# ---------------------------------------------------------------------------
# API: Encryption
# ---------------------------------------------------------------------------
@app.route('/api/encrypt', methods=['POST'])
def api_encrypt():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})

    file_bytes = request.files['image'].read()
    image, image_norm = load_image_and_norm(file_bytes)
    del file_bytes

    features   = run_inference(image_norm)          # (4096,)
    del image_norm
    session_id = uuid.uuid4().hex

    encrypted = encrypt_image(image, features, session_id=session_id)

    # Seal CNN features with session_id inside PNG metadata so decryption
    # works permanently across restarts, serverless cold starts, and time.
    sealed_token = seal_features(features, session_id)
    enc_filename = f"{session_id}_encrypted.png"
    enc_bytes = image_to_bytes(
        encrypted,
        metadata={SESSION_META_KEY: sealed_token},
        compress_level=1,
    )

    # Save compressed features locally as a tiny fallback (~8 KB); only write
    # the PNG to disk if it exceeds the inline data-URL size limit.
    np.savez_compressed(
        os.path.join(UPLOAD_FOLDER, f"{session_id}_features.npz"),
        features=features,
    )
    if len(enc_bytes) > MAX_INLINE_DATA_URL_BYTES:
        with open(os.path.join(UPLOAD_FOLDER, enc_filename), "wb") as f:
            f.write(enc_bytes)

    # Metrics
    entropy = calculate_entropy(encrypted)
    n       = npcr(image, encrypted)
    u       = uaci(image, encrypted)
    del image, encrypted

    x0_base  = float(np.sum(features)) % 1.0
    h_val    = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)
    x0_salt  = h_val / 4294967295.0
    x0_final = (x0_base + x0_salt) % 1.0
    if x0_final <= 0 or x0_final >= 1:
        x0_final = 0.5

    return jsonify({
        'status': 'success',
        'encryptedUrl': _build_image_response_url(enc_bytes, enc_filename),
        'sessionId': session_id,
        'metrics': {
            'entropy': round(float(entropy), 4),
            'npcr':    round(float(n), 4),
            'uaci':    round(float(u), 4)
        },
        'formulaData': {'x0': round(float(x0_final), 8)}
    })


# ---------------------------------------------------------------------------
# API: Decryption
# ---------------------------------------------------------------------------
@app.route('/api/decrypt', methods=['POST'])
def api_decrypt():
    if 'image' not in request.files:
        return jsonify({'error': 'No encrypted image uploaded'})

    sessionId = (request.form.get('sessionId') or '').strip()
    if not sessionId:
        return jsonify({'error': 'No sessionId provided'})

    file_bytes = request.files['image'].read()
    sealed_token = extract_session_metadata(file_bytes)
    encrypted  = decode_image(file_bytes)
    del file_bytes

    features = None
    if sealed_token:
        try:
            features = unseal_features(sealed_token, sessionId)
        except ValueError as exc:
            return jsonify({'error': str(exc)})
    else:
        if re.fullmatch(r"[a-fA-F0-9]{1,64}", sessionId):
            for folder in (UPLOAD_FOLDER, TMP_UPLOAD_FOLDER):
                npz_path = os.path.join(folder, f"{sessionId}_features.npz")
                if os.path.exists(npz_path):
                    with np.load(npz_path) as data:
                        features = data["features"]
                    break
                npy_path = os.path.join(folder, f"{sessionId}_features.npy")
                if os.path.exists(npy_path):
                    features = np.load(npy_path)
                    break

    if features is None:
        return jsonify({
            'error': 'Session not found. Please upload the original encrypted PNG along with its matching Session Key.'
        })

    decrypted = decrypt_image(encrypted, features, session_id=sessionId)
    del encrypted

    dec_filename = f"{sessionId}_decrypted.png"
    dec_bytes = image_to_bytes(decrypted, compress_level=4)
    del decrypted
    if len(dec_bytes) > MAX_INLINE_DATA_URL_BYTES and re.fullmatch(r"[a-fA-F0-9]{1,64}", sessionId):
        with open(os.path.join(UPLOAD_FOLDER, dec_filename), "wb") as f:
            f.write(dec_bytes)

    return jsonify({
        'status': 'success',
        'decryptedUrl': _build_image_response_url(dec_bytes, dec_filename)
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
