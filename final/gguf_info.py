"""
gguf_info.py - read a model's architecture straight from its .gguf file header
(layers, attention heads, hidden size, context length, ...). No extra packages.

    python gguf_info.py models/qwen2.5-1.5b-instruct-q4_k_m.gguf
"""
import json
import os
import struct
import sys

# GGUF value types
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
            7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


def _read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _read_value(f, vtype, keep=True):
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == STRING:
        return _read_str(f)
    if vtype == ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if etype in _SCALARS and not keep:            # skip big arrays fast
            f.seek(n * struct.calcsize(_SCALARS[etype]), 1)
            return f"<array of {n}>"
        items = [_read_value(f, etype, keep) for _ in range(n)]
        return items if keep else f"<array of {n}>"
    raise ValueError(f"unknown GGUF type {vtype}")


def read_metadata(path):
    """All header key/values; long arrays (the vocabulary) are replaced by their length."""
    meta = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta["gguf.version"], meta["gguf.tensor_count"] = version, n_tensors
        for _ in range(n_kv):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = _read_value(f, vtype, keep=not key.startswith("tokenizer.ggml."))
    return meta


def summary(path):
    """The numbers that describe the transformer, in plain names."""
    m = read_metadata(path)
    arch = m.get("general.architecture", "?")
    g = lambda k, d=None: m.get(f"{arch}.{k}", d)
    hidden, heads = g("embedding_length"), g("attention.head_count")
    kv = g("attention.head_count_kv", heads)
    vocab = m.get("tokenizer.ggml.tokens", "")
    return {
        "name": m.get("general.name") or os.path.basename(path),
        "architecture": arch,
        "file": os.path.basename(path),
        "file_mb": round(os.path.getsize(path) / 2**20),
        "layers": g("block_count"),
        "hidden_size": hidden,
        "ffn_size": g("feed_forward_length"),
        "attention_heads": heads,
        "kv_heads": kv,
        "head_dim": hidden // heads if hidden and heads else None,
        "context_trained": g("context_length"),
        "rope_freq_base": g("rope.freq_base"),
        "norm_eps": g("attention.layer_norm_rms_epsilon"),
        "vocab_size": int(vocab.split()[2].rstrip(">")) if isinstance(vocab, str) and vocab.startswith("<array") else None,
        "tokenizer": m.get("tokenizer.ggml.model"),
        "tensors": m.get("gguf.tensor_count"),
        "quantization_file_type": m.get("general.file_type"),
    }


if __name__ == "__main__":
    print(json.dumps(summary(sys.argv[1]), indent=1))
