"""Zero-dependency byte-level educational tokenizer for Strata-Edu."""

from __future__ import annotations

from typing import List, Sequence


class ByteTokenizer:
    """UTF-8 byte-level tokenizer with reserved special tokens (BOS=0, EOS=1, PAD=2, UNK=3).

    Maps every byte 0..255 to token ID `byte + 4` (260 total base tokens), so it works
    with any `vocab_size >= 260` (UTF-8 English, Chinese, code, JSON) with zero external files.
    """

    BOS_ID = 0
    EOS_ID = 1
    PAD_ID = 2
    UNK_ID = 3
    BYTE_OFFSET = 4

    def __init__(self, vocab_size: int = 512):
        if vocab_size < 260:
            raise ValueError(f"ByteTokenizer requires vocab_size >= 260, got {vocab_size}")
        self.vocab_size = vocab_size

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        raw = text.encode("utf-8")
        ids = [self.BOS_ID] if add_bos else []
        ids.extend(self.BYTE_OFFSET + b for b in raw)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for tid in token_ids:
            if tid < self.BYTE_OFFSET:
                if not skip_special:
                    buf.extend(f"<sp:{tid}>".encode("utf-8"))
                continue
            b = tid - self.BYTE_OFFSET
            if 0 <= b <= 255:
                buf.append(b)
            else:
                # Synthetic model may occasionally predict IDs >= 260; render deterministically
                buf.extend(f"[{tid}]".encode("utf-8"))
        return buf.decode("utf-8", errors="replace")
