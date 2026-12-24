"""Emit device assembly only. Never build or execute a HIP host program."""

import argparse
from pathlib import Path
import re
import subprocess


def inspect(asm):
    if "amdgcn-amd-amdhsa-unknown-gfx1201" not in asm:
        raise ValueError("unexpected device target")
    fields = ("TotalNumSgprs", "NumVgprs", "ScratchSize", "LDSByteSize", "Occupancy")
    print("kernel", *fields, "SGPR_spills VGPR_spills")
    for name in ("q8_vector", "q8_experts", "q8_seven", "q8_eight", "wmma_fragment"):
        body = asm.split("\n" + name + ":", 1)[1].split("; Kernel info:", 1)
        opcode = "v_wmma_f32_16x16x16_f16" if name == "wmma_fragment" else "v_(?:dual_)?fmac_f32"
        if not re.search(opcode, body[0]):
            raise ValueError(f"{name} missing {opcode}")
        info = dict(re.findall(r"^; (\w+): (\d+)", body[1].split(".globl", 1)[0], re.M))
        meta = re.search(rf"^    \.name:\s+{name}\n(.*?)\.wavefront_size:\s+(\d+)",
                         asm, re.M | re.S)
        if not meta or meta[2] != "32":
            raise ValueError(f"{name} missing wave32 metadata")
        spills = dict(re.findall(r"\.(\w+_spill_count):\s+(\d+)", meta[1]))
        print(name, *(info[key] for key in fields), spills["sgpr_spill_count"],
              spills["vgpr_spill_count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rocm", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    output = args.build / "candidates.s"
    subprocess.run([args.rocm / "llvm/bin/clang++", "-x", "hip", "--offload-arch=gfx1201",
                    "--offload-device-only", f"--rocm-path={args.rocm}", "-std=c++17", "-O3",
                    "-S", "src/kernels/candidates.hip", "-o", output], check=True)
    inspect(output.read_text())
