"""Token counting helpers with encoder caching."""

from __future__ import annotations

import tiktoken

_encoders: dict[str, tiktoken.Encoding] = {}


def count_tokens(text: str, encoding_name: str) -> int:
    if not text:
        return 0
    if encoding_name not in _encoders:
        _encoders[encoding_name] = tiktoken.get_encoding(encoding_name)
    # LongBench / web text can contain substrings that match reserved tokens.
    # Count them as normal text, not as special tokens.
    return len(_encoders[encoding_name].encode(text, disallowed_special=()))
