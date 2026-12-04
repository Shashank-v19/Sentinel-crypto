from chaos import apply_chaos_xor


def decrypt_image(encrypted, features, session_id=None):
    """Decrypt `encrypted` using hybrid Logistic Map chaos and CNN features."""
    return apply_chaos_xor(encrypted, features, session_id=session_id)