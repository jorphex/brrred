"""Print the GGUF tensor directory without reading or mapping weights."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.core.gguf import read_shards


def inspect(path):
    meta, tensors = read_shards(path, headers_only=True)
    arch = meta["general.architecture"]
    return {"architecture": arch,
            "parameters": {k.removeprefix(arch + "."): v for k, v in meta.items()
                           if k.startswith(arch + ".")},
            "tensors": {name: asdict(d) for name, d in tensors.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_shard", type=Path)
    print(json.dumps(inspect(parser.parse_args().first_shard), allow_nan=False, sort_keys=True))
