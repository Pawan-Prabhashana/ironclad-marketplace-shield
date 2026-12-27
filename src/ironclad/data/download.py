"""Download the public datasets, verify them, and prepare what training needs."""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

RAW = Path("data/raw")
INTERIM = Path("data/interim")


@dataclass(frozen=True)
class File:
    url: str
    path: str
    sha256: str
    unzip: bool = False


@dataclass(frozen=True)
class Dataset:
    about: str
    licence: str
    files: tuple[File, ...]


_ESCI = "https://github.com/amazon-science/esci-data/raw/main/shopping_queries_dataset/shopping_queries_dataset_"
_CARE = "https://github.com/YingtongDou/CARE-GNN/raw/master/data/"

DATASETS = {
    "esci": Dataset(
        "Amazon Shopping Queries: real searches with human relevance labels",
        "Apache-2.0",
        (
            File(f"{_ESCI}examples.parquet", "esci/examples.parquet",
                 "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"),
            File(f"{_ESCI}products.parquet", "esci/products.parquet",
                 "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"),
        ),
    ),
    "fraud": Dataset(
        "YelpChi and Amazon review graphs with fraud labels",
        "Apache-2.0 repository (CARE-GNN)",
        (
            File(f"{_CARE}YelpChi.zip", "fraud/YelpChi.zip", "3a31296b951e6c8158dddb783ff2c62709fa987d106bbe21e59f8e119053cec3", unzip=True),  # noqa: E501
            File(f"{_CARE}Amazon.zip", "fraud/Amazon.zip", "c1b7a1f8cd8621467d5121b690fef61a7d398e4f582232bb3e8a154424f7a5b9", unzip=True),  # noqa: E501
        ),
    ),
    "open_bandit": Dataset(
        "Open Bandit sample: clicks logged by a random and a Thompson-sampling policy",
        "Apache-2.0 repository (Open Bandit Pipeline)",
        (File("https://github.com/st-tech/zr-obp/archive/refs/heads/master.zip", "open_bandit.zip", ""),),
    ),
    "video_games": Dataset(
        "Amazon Video Games purchase sequences, as prepared for SASRec",
        "Apache-2.0 repository (SASRec)",
        (File("https://github.com/kang205/SASRec/raw/master/data/Video.txt", "sequences/Video.txt", "b7376fe24430743f411dc7f567285657b2adb3f74361cc7ba0aee94f3024b651"),),  # noqa: E501
    ),
}  # fmt: skip


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(file: File) -> Path:
    target = RAW / file.path
    if target.exists() and (not file.sha256 or checksum(target) == file.sha256):
        print(f"  have {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"  fetching {file.url}")
    with httpx.stream("GET", file.url, follow_redirects=True, timeout=60) as reply:
        reply.raise_for_status()
        with partial.open("wb") as out:
            for block in reply.iter_bytes(1 << 20):
                out.write(block)
    if file.sha256 and checksum(partial) != file.sha256:
        partial.unlink()
        raise RuntimeError(f"{file.url} does not match its expected checksum")
    partial.rename(target)
    return target


def _extract(archive: Path, folder: Path) -> None:
    root = folder.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for name in zipped.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise RuntimeError(f"{archive} contains an unsafe path: {name}")
        zipped.extractall(root)


def prepare_esci() -> None:
    """Keep the US ranking task and the catalogue it refers to."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    INTERIM.mkdir(parents=True, exist_ok=True)
    columns = ["query", "query_id", "product_id", "esci_label", "split"]
    examples = pq.read_table(
        RAW / "esci/examples.parquet",
        columns=columns,
        filters=[("product_locale", "=", "us"), ("small_version", "=", 1)],
    )
    pq.write_table(examples, INTERIM / "ex_us.parquet", compression="zstd")
    wanted = pc.unique(examples["product_id"])
    fields = ["product_id", "product_title", "product_bullet_point", "product_brand", "product_color"]
    writer = None
    source = pq.ParquetFile(RAW / "esci/products.parquet")
    for batch in source.iter_batches(batch_size=20_000, columns=[*fields, "product_locale"]):
        table = pa.Table.from_batches([batch])
        keep = pc.and_(pc.equal(table["product_locale"], "us"), pc.is_in(table["product_id"], value_set=wanted))
        table = table.filter(keep).select(fields)
        table = table.set_column(
            2, "product_bullet_point", pc.utf8_slice_codeunits(table["product_bullet_point"], 0, 400)
        )
        writer = writer or pq.ParquetWriter(INTERIM / "prod_us.parquet", table.schema, compression="zstd")
        writer.write_table(table)
    if writer:
        writer.close()


def prepare_bandit() -> None:
    folder = RAW / "open_bandit_source"
    _extract(RAW / "open_bandit.zip", folder)
    shutil.copytree(next(folder.glob("*/obd")), RAW / "open_bandit", dirs_exist_ok=True)
    shutil.rmtree(folder)


def download(names: list[str]) -> None:
    unknown = set(names) - DATASETS.keys()
    if unknown:
        raise SystemExit(f"Unknown dataset {', '.join(sorted(unknown))}. Choose from {', '.join(DATASETS)}.")
    for name in names or DATASETS:
        dataset = DATASETS[name]
        print(f"{name}: {dataset.about} [{dataset.licence}]")
        for file in dataset.files:
            path = fetch(file)
            if file.unzip:
                _extract(path, path.parent)
        if name == "esci":
            prepare_esci()
        if name == "open_bandit":
            prepare_bandit()
