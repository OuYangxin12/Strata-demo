"""Tokenizers for Strata-Edu: ByteTokenizer, HFTokenizerAdapter, and GGUFVocabTokenizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence


class TokenizerLike(Protocol):
    eos_token_id: Optional[int]
    bos_token_id: Optional[int]

    def encode(self, text: str, add_bos: bool = True) -> List[int]: ...
    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str: ...


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (BOS=0, EOS=1, PAD=2, UNK=3)."""

    BOS_ID = 0
    EOS_ID = 1
    PAD_ID = 2
    UNK_ID = 3
    BYTE_OFFSET = 4

    def __init__(self, vocab_size: int = 512):
        if vocab_size < 260:
            raise ValueError(f"ByteTokenizer requires vocab_size >= 260, got {vocab_size}")
        self.vocab_size = vocab_size
        self.bos_token_id: Optional[int] = self.BOS_ID
        self.eos_token_id: Optional[int] = self.EOS_ID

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
                buf.extend(f"[{tid}]".encode("utf-8"))
        return buf.decode("utf-8", errors="replace")


class HFTokenizerAdapter:
    """Loads a real HuggingFace tokenizer (`transformers.AutoTokenizer` or `tokenizers.Tokenizer`)."""

    def __init__(self, model_dir: str | os.PathLike[str], bos_token_id: Optional[int] = None, eos_token_id: Optional[int] = None):
        self.model_dir = Path(model_dir)
        self._impl: Any = None
        self._kind: str = ""
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        # 1. Prefer `transformers.AutoTokenizer` (handles chat templates & special tokens)
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=False)
            self._impl = tok
            self._kind = "transformers"
            if self.bos_token_id is None:
                self.bos_token_id = tok.bos_token_id
            if self.eos_token_id is None:
                self.eos_token_id = tok.eos_token_id
            return
        except Exception:
            pass

        # 2. Fallback to lightweight `tokenizers` Rust crate (`tokenizer.json`)
        tok_json = self.model_dir / "tokenizer.json"
        if tok_json.exists():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._impl = Tokenizer.from_file(str(tok_json))
                self._kind = "tokenizers"
                return
            except Exception:
                pass

        raise RuntimeError(
            f"Could not load HuggingFace tokenizer from {self.model_dir}. "
            "Install `transformers` or `tokenizers` (`pip install tokenizers` / `pip install transformers`)."
        )

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        if self._kind == "transformers":
            return list(self._impl.encode(text, add_special_tokens=add_bos))
        ids = list(self._impl.encode(text).ids)
        if add_bos and self.bos_token_id is not None and (not ids or ids[0] != self.bos_token_id):
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        return str(self._impl.decode(list(token_ids), skip_special_tokens=skip_special))


class GGUFVocabTokenizer:
    """Zero-dependency tokenizer built directly from GGUF `tokenizer.ggml.tokens` metadata.

    - Supports GPT-2 byte-level unicode pieces (e.g. `Ġ` -> space, `Ċ` -> newline) AND
      SentencePiece `▁` space pieces AND raw `<0xXX>` byte fallback tokens.
    - When `tokenizer.ggml.merges` is present, applies genuine BPE merge ranks!
    """

    def __init__(self, metadata: Dict[str, Any]):
        tokens = metadata.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("GGUF metadata missing non-empty `tokenizer.ggml.tokens`")
        self.add_bos = metadata.get("tokenizer.ggml.add_bos_token", True)
        self.id_to_piece: List[str] = [str(t) for t in tokens]
        self.piece_to_id: Dict[str, int] = {p: i for i, p in enumerate(self.id_to_piece)}
        self.bos_token_id: Optional[int] = (
            int(metadata["tokenizer.ggml.bos_token_id"])
            if "tokenizer.ggml.bos_token_id" in metadata
            else None
        )
        self.eos_token_id: Optional[int] = (
            int(metadata["tokenizer.ggml.eos_token_id"])
            if "tokenizer.ggml.eos_token_id" in metadata
            else None
        )
        self._special_ids = {i for i in (self.bos_token_id, self.eos_token_id) if i is not None}

        # Optional BPE merges from GGUF metadata
        merges = metadata.get("tokenizer.ggml.merges")
        self._merge_ranks: Dict[tuple[str, str], int] = {}
        if isinstance(merges, list):
            for rank, m in enumerate(merges):
                parts = str(m).split(" ")
                if len(parts) == 2:
                    self._merge_ranks[(parts[0], parts[1])] = rank

        # GPT-2 byte encoder/decoder tables (used by Qwen / GPT-2 GGUF models)
        self._byte_to_unicode = _gpt2_bytes_to_unicode()
        self._unicode_to_byte = {v: k for k, v in self._byte_to_unicode.items()}
        self._uses_gpt2_bytes = "Ġ" in self.piece_to_id or "Ċ" in self.piece_to_id

    def _bpe(self, symbols: List[str]) -> List[str]:
        if not self._merge_ranks or len(symbols) < 2:
            return symbols
        word = list(symbols)
        while len(word) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self._merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos and self.add_bos and self.bos_token_id is not None:
            ids.append(self.bos_token_id)

        raw = text.encode("utf-8")
        if self._uses_gpt2_bytes:
            syms = [self._byte_to_unicode[b] for b in raw]
            for piece in self._bpe(syms):
                tid = self.piece_to_id.get(piece)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in piece:
                        if ch in self.piece_to_id:
                            ids.append(self.piece_to_id[ch])
            return ids

        # Direct piece / `<0xXX>` byte-fallback encoding
        for b in raw:
            ch = chr(b) if 32 <= b < 127 else f"<0x{b:02X}>"
            tid = self.piece_to_id.get(ch)
            if tid is None:
                tid = self.piece_to_id.get(f"<0x{b:02X}>", 0)
            ids.append(tid)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        if self._uses_gpt2_bytes:
            pieces: List[str] = []
            for tid in token_ids:
                if skip_special and tid in self._special_ids:
                    continue
                if 0 <= tid < len(self.id_to_piece):
                    pieces.append(self.id_to_piece[tid])
            joined = "".join(pieces)
            raw = bytearray()
            for ch in joined:
                b = self._unicode_to_byte.get(ch)
                if b is not None:
                    raw.append(b)
                else:
                    raw.extend(ch.encode("utf-8"))
            return raw.decode("utf-8", errors="replace")

        raw = bytearray()
        for tid in token_ids:
            if skip_special and tid in self._special_ids:
                continue
            if not (0 <= tid < len(self.id_to_piece)):
                continue
            p = self.id_to_piece[tid]
            if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
                try:
                    raw.append(int(p[3:5], 16))
                    continue
                except ValueError:
                    pass
            raw.extend(p.replace("▁", " ").encode("utf-8"))
        return raw.decode("utf-8", errors="replace")


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def load_hf_or_fallback_tokenizer(
    model_dir: str | os.PathLike[str],
    vocab_size: int,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
) -> TokenizerLike:
    """Load real HF tokenizer if present & installed, otherwise gracefully fall back to ByteTokenizer."""
    root = Path(model_dir)
    if (root / "tokenizer.json").exists() or (root / "tokenizer_config.json").exists():
        try:
            return HFTokenizerAdapter(root, bos_token_id=bos_token_id, eos_token_id=eos_token_id)
        except RuntimeError:
            pass
    tok = ByteTokenizer(vocab_size=max(260, vocab_size))
    if bos_token_id is not None:
        tok.bos_token_id = bos_token_id
    if eos_token_id is not None:
        tok.eos_token_id = eos_token_id
    return tok
