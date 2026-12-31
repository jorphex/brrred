"""Run the offline release checks in a disposable CPU-only build."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(dir=root, prefix="build-check-") as build:
        env = dict(os.environ, TMPDIR=build, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

        def run(*args):
            subprocess.run(args, cwd=root, env=env, check=True)

        run("ruff", "check", "--no-cache", ".")
        run(sys.executable, "-B", "-m", "unittest", "tests/test_hip_invariants.py")
        run("cmake", "-S", ".", "-B", build, "-G", "Ninja", "-DENGINE_BUILD_HIP=OFF",
            "-DBUILD_TESTING=ON", f"-DPython3_EXECUTABLE={sys.executable}")
        run("cmake", "--build", build, "--parallel", "2")
        run("ctest", "--test-dir", build, "--no-tests=error", "--output-on-failure")


if __name__ == "__main__":
    main()
