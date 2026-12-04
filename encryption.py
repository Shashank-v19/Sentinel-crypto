from chaos import apply_chaos_xor


def encrypt_image(image, features, session_id=None):
    """Encrypt `image` using hybrid Logistic Map chaos and CNN features."""
    return apply_chaos_xor(image, features, session_id=session_id)