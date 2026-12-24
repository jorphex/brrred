"""Pinned NemoChonk-Nano-95B-A7B-Preview MXFP4 directory, revision f3fb9c7."""

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import stat

from src.core.gguf import Reader, check


FILE_BYTES = 53_382_640_032
HEADER_BYTES = 19_266_285  # Through the final descriptor, before alignment padding.
HEADER_SHA256 = "7ef8ca40b9ea6a5c21224c1ca0c074c5e3f54540e84ca74492b3cd49de768421"


class _NemoReader(Reader):
    max_array = 532_391  # Tekken merge count


def _read(path, size_bytes, header_bytes, digest):
    """Return tensor descriptors and metadata. Tensor content needs separate verification."""
    path = Path(path)
    check(path.suffix != ".part" and stat.S_ISREG(path.stat().st_mode),
          "expected a regular NemoChonk model file, not a partial download")
    with path.open("rb", buffering=0) as src:
        size = os.fstat(src.fileno()).st_size
        check(size == size_bytes, "unexpected NemoChonk model size")
        header = src.read(header_bytes)
    check(sha256(header).hexdigest() == digest, "unexpected NemoChonk model header")
    reader = _NemoReader(BytesIO(header), headers_only=True)
    reader.blocks[39] = (32, 17)  # GGML MXFP4, one E8M0 exponent and 16 packed E2M1 pairs
    meta, tensors = reader.read(size, 0)
    return tensors, meta


def target(path):
    return _read(path, FILE_BYTES, HEADER_BYTES, HEADER_SHA256)


def draft(path):
    """The separate MTP file carries its own embedding and output tables."""
    return _read(path, 3_530_462_432, 19_184_859,
                 "f6ba30f80023b61e95c4012dbe89ab1a2a75614921c2bc7bd171dbfe986465ab")
