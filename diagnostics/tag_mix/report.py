"""Measure post-filter tag shares with the original nettest loaders, without a model."""

import argparse
import csv
import ctypes as ct
import io
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import yaml

HERE = Path(__file__).resolve().parent


def split_entry(entry):
    tag, sep, path = entry.partition("::")
    if sep and (not tag or not path):
        raise ValueError(f"Invalid binpack entry {entry!r}")
    return (tag, path) if sep else ("untagged", entry)


def build(loader, dest):
    # Work in a private copy. Never replace the shared training library.
    shutil.copytree(loader / "cpp", dest)
    header = (dest / "lib/parallel_dataloader.h").read_text()
    patch = "c4.patch" if "inferSourceKind" in header else "main.patch"
    subprocess.run(
        ["git", "apply", "--unidiff-zero", HERE / patch],
        cwd=dest,
        check=True,
        stdout=sys.stderr,
    )
    lib = dest / "counts.so"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++20",
            "-O3",
            "-march=native",
            "-pthread",
            "-DNDEBUG",
            "-DNNUE_LOADER_STATISTICS",
            "-fPIC",
            "-shared",
            "-I.",
            "training_data_loader.cpp",
            "training_data_loader_abi.cpp",
            HERE / "counts.cpp",
            "-o",
            lib,
        ],
        cwd=dest,
        check=True,
    )
    return lib


def measure(rank, world, workers, loader, lib, stage, paths):
    # Use this revision's dataclasses, including its defaults and C ABI.
    cfg = SimpleNamespace(**runpy.run_path(str(loader / "config.py")))
    opts = {key.replace("-", "_"): value for key, value in stage.items()}
    skip = cfg.DataloaderSkipConfig(
        **{
            f.name: opts[f.name]
            for f in fields(cfg.DataloaderSkipConfig)
            if f.name in opts
        }
    )
    io = cfg.DataloaderIOConfig(
        **{
            f.name: opts[f.name]
            for f in fields(cfg.DataloaderIOConfig)
            if f.name in opts
        }
    )
    api = ct.CDLL(str(lib))
    create = api.create_sparse_batch_stream
    create.restype = ct.c_void_p
    create.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        ct.c_int,
        ct.c_int,
        ct.POINTER(ct.c_char_p),
        ct.c_int,
        ct.c_bool,
        cfg.CDataloaderSkipConfig,
        cfg.CDataloaderDDPConfig,
        cfg.CDataloaderHllConfig,
        cfg.CDataloaderIOConfig,
    ]
    api.count_batch.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.POINTER(ct.c_uint64),
    ]
    api.count_batch.restype = ct.c_bool
    api.destroy_sparse_batch_stream.argtypes = [ct.c_void_p]
    api.destroy_sparse_batch_stream.restype = None

    files = (ct.c_char_p * len(paths))(*map(os.fsencode, paths))
    batch = stage["batch-size"] // world
    steps = max(1, stage["epoch-size"] // stage["batch-size"])
    stream = create(
        stage["features"].replace("^", "").encode(),
        stage["ls-keys"].encode(),
        workers,
        len(paths),
        files,
        batch,
        True,
        cfg.CDataloaderSkipConfig(skip),
        cfg.CDataloaderDDPConfig(cfg.DataloaderDDPConfig(rank, world)),
        cfg.CDataloaderHllConfig(cfg.DataloaderHllConfig()),
        cfg.CDataloaderIOConfig(io),
    )
    if not stream:
        raise RuntimeError("Unable to create training stream")
    epochs = []
    try:
        for epoch in range(stage["max_epochs"]):
            counts = (ct.c_uint64 * len(paths))()
            for step in range(steps):
                if not api.count_batch(stream, batch, len(paths), counts):
                    raise RuntimeError(
                        f"Missing, short or untagged batch at {rank=} {epoch=} {step=}"
                    )
            epochs.append(list(counts))
    finally:
        api.destroy_sparse_batch_stream(stream)
    return epochs


def summarize(tags, ranks, expected):
    combined = Counter()
    for epoch in range(len(ranks[0])):
        counts = Counter()
        for result in ranks:
            for tag, count in zip(tags, result[epoch]):
                counts[tag] += count
        if sum(counts.values()) != expected:
            raise RuntimeError("Unexpected global row count")
        combined.update(counts)
        yield epoch + 1, counts
    yield "both" if len(ranks[0]) == 2 else "all", combined


def run_report(run, loader, data, world, workers):
    name = run["tag_mix"]
    stage = dict(run["other_options"], max_epochs=run["max_epochs"])
    tags, names = zip(*(split_entry(x) for x in run["binpacks"]))
    paths = [data / path for path in names]
    missing = {p for p in paths if not p.is_file()}
    if missing:
        raise FileNotFoundError(
            f"{name}: missing {len(missing)} binpacks including {min(missing)}"
        )
    batch = stage["batch-size"]
    if (
        world < 1
        or workers < 1
        or batch % world
        or len(paths) > 65535
        or stage["max_epochs"] < 1
    ):
        raise ValueError(
            "Check rank and worker counts, batch divisibility, file count and epochs"
        )
    print(f"Sampling {name}, {world} ranks, {workers} workers/rank", file=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(loader, Path(tmp) / "cpp")
        with ProcessPoolExecutor(world) as pool:
            jobs = [
                pool.submit(measure, rank, world, workers, loader, lib, stage, paths)
                for rank in range(world)
            ]
            ranks = [job.result() for job in jobs]
    expected = max(1, stage["epoch-size"] // batch) * batch
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["stage", "epoch", "tag", "rows", "total_rows", "percent"])
    for epoch, counts in summarize(tags, ranks, expected):
        total = sum(counts.values())
        for tag, rows in sorted(counts.items()):
            writer.writerow(
                [name, epoch, tag, rows, total, f"{100 * rows / total:.6f}"]
            )
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=HERE.parents[1] / "testing.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--trainers", type=Path, default=Path("scratch/packages/trainer")
    )
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument(
        "--stage", action="append", help="Only run this stage (repeatable)"
    )
    args = parser.parse_args()
    steps = yaml.safe_load(args.recipe.read_text())["training"]["steps"]
    stages = {step["run"]["tag_mix"]: step for step in steps}
    for i, name in enumerate(args.stage or stages):
        step = stages[name]
        loader = args.trainers / step["trainer"]["sha"] / "nnue-pytorch/data_loader"
        report = run_report(
            step["run"], loader, args.data, args.world_size, args.workers
        )
        sys.stdout.write(report if i == 0 else report.partition("\n")[2])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
