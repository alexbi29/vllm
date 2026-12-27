# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the optional Glimmer SM120 module without modifying FlashInfer."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "vllm/models/muse_glimmer/nvidia/_scale6.so"
MAINLOOP = Path("cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp")


def build(work: Path):
    package = distribution("flashinfer-python")
    if package.version != "0.7.7":
        raise RuntimeError("Muse scale6 needs FlashInfer 0.7.7")
    data = Path(package.locate_file("flashinfer/data"))
    for line in (HERE / "headers.sha256").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Incompatible FlashInfer source: {name}")
    overlay = work / MAINLOOP
    overlay.parent.mkdir(parents=True)
    shutil.copyfile(data / "cutlass/include" / MAINLOOP, overlay)
    subprocess.run(
        [
            "patch",
            "--batch",
            "--fuzz=0",
            str(overlay),
            "-i",
            str(HERE / "mainloop.patch"),
        ],
        check=True,
    )
    includes = [
        work,
        *(
            data / s
            for s in (
                "cccl/cub",
                "cccl/libcudacxx/include",
                "cccl/thrust",
                "include",
                "csrc",
                "cutlass/include",
                "cutlass/tools/util/include",
                "spdlog/include",
            )
        ),
    ]
    defines = [
        "FLASHINFER_ENABLE_" + name
        for name in ("FP8_E8M0", "FP4_E2M1", "F16", "BF16", "FP8_E4M3", "FP8_E5M2")
    ]
    flags = [
        "nvcc",
        "-std=c++17",
        "-O3",
        "--threads=1",
        "--expt-relaxed-constexpr",
        "-use_fast_math",
        "-DNDEBUG",
        "-static-global-template-stub=false",
        "-Xcompiler=-fPIC,-fvisibility=hidden",
        "-gencode=arch=compute_120f,code=sm_120f",
        "-DENABLE_BF16",
        "-DENABLE_FP4",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        *[f"-D{x}" for x in defines],
        *[f"-I{x}" for x in includes],
    ]

    def compile_one(name: str):
        obj = work / (name + ".o")
        src = "expand.cu" if name == "expand" else "kernel.cu"
        args = [] if name == "expand" else [f"-DTILE={name}", f"-DENTRY=scale6_{name}"]
        subprocess.run(
            [*flags, *args, "-c", str(HERE / src), "-o", str(obj)], check=True
        )
        return obj

    jobs = max(1, min(2, int(os.getenv("MAX_JOBS", "1"))))
    with ThreadPoolExecutor(jobs) as pool:
        objs = list(pool.map(compile_one, ["0", "1", "3", "4", "expand"]))
    lib = work / OUTPUT.name
    subprocess.run(
        ["nvcc", "--shared", *map(str, objs), "-lcuda", "-o", str(lib)], check=True
    )
    os.replace(lib, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as folder:
        build(Path(folder))
