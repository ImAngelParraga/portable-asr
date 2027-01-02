#!/usr/bin/env python3
"""Copy a Parakeet GGUF, keeping only the letters English and Spanish use.

Needs the `gguf` package. Every vocabulary piece containing another letter gets
an output bias so low that the decoder never picks it.
"""

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parakeet_asr_worker import contains_foreign_letters

PIECES_FIELD = "parakeet.tokenizer.pieces"
OUTPUT_BIAS_TENSOR = "joint.joint_net.2.bias"
BLOCKED_BIAS = -1e4


def blocked_piece_ids(pieces: list[str]) -> list[int]:
    return [index for index, piece in enumerate(pieces) if contains_foreign_letters(piece)]


def restrict(source: Path, target: Path) -> int:
    from gguf import GGUFReader

    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(source, partial)
    reader = GGUFReader(partial, "r+")
    blocked = blocked_piece_ids(reader.fields[PIECES_FIELD].contents())
    bias = next(tensor for tensor in reader.tensors if tensor.name == OUTPUT_BIAS_TENSOR)
    bias.data[blocked] = BLOCKED_BIAS
    reader.data.flush()
    partial.replace(target)
    return len(blocked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.exists():
        parser.error(f"{args.target} already exists")
    print(f"Blocked {restrict(args.source, args.target)} vocabulary pieces")


if __name__ == "__main__":
    main()
