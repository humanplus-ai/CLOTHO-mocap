"""Canonicalization architecture presets shared by training and evaluation."""

CANO_SIZE_PRESETS = {
    "S": dict(depth=4, nhead=4, ffn=384, enc_d_model=256, enc_layers=3, enc_nhead=4),
    # S backbone with the 384-wide pretrained AE encoder used by S finetuning.
    "S1": dict(depth=4, nhead=4, ffn=384, enc_d_model=384, enc_layers=4, enc_nhead=8),
    "M": dict(depth=5, nhead=4, ffn=448, enc_d_model=320, enc_layers=4, enc_nhead=8),
    "B": dict(depth=6, nhead=4, ffn=512, enc_d_model=384, enc_layers=4, enc_nhead=8),
    "L": dict(depth=8, nhead=4, ffn=640, enc_d_model=448, enc_layers=5, enc_nhead=8),
    "XL": dict(depth=10, nhead=8, ffn=768, enc_d_model=512, enc_layers=6, enc_nhead=8),
}


def get_cano_size_preset(size):
    if size not in CANO_SIZE_PRESETS:
        raise ValueError(f"unknown model size: {size!r}, expected one of {tuple(CANO_SIZE_PRESETS)}")
    return CANO_SIZE_PRESETS[size].copy()
