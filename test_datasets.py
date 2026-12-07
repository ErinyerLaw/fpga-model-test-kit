"""Prepare the public validation inputs used by the test suite."""

import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


CIFAR_URLS = (
    "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
    "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz",
)
CIFAR_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"


def file_hash(path, algorithm="sha256"):
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_stream(stream, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with partial.open("wb") as target:
            shutil.copyfileobj(stream, target)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def download(url, destination):
    if not destination.is_file():
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=60) as stream:
            save_stream(stream, destination)
    return destination


def cifar_archive(root):
    archive = root / ".downloads/cifar-10-binary.tar.gz"
    failures = []
    for url in CIFAR_URLS:
        try:
            download(url, archive)
            if file_hash(archive, "md5") != CIFAR_MD5:
                archive.unlink()
                raise ValueError("archive checksum differs from the published checksum")
            return archive
        except (OSError, ValueError) as error:
            failures.append(f"{url}: {error}")
    raise OSError("CIFAR-10 download failed. " + " | ".join(failures))


def cifar_input(root, allow_download):
    batch = root / "cifar-10-batches-bin/test_batch.bin"
    if not batch.is_file() and allow_download:
        with tarfile.open(cifar_archive(root), "r:gz") as source:
            with source.extractfile("cifar-10-batches-bin/test_batch.bin") as stream:
                save_stream(stream, batch)
    if not batch.is_file():
        raise FileNotFoundError(f"Place the CIFAR-10 binary test batch at {batch} or use --download")
    if batch.stat().st_size != 10000 * 3073:
        raise ValueError(f"{batch} is not the 10,000-image CIFAR-10 binary split")
    return batch


def coco_input(root, limit, allow_download):
    annotations = root / "coco/annotations/instances_val2017.json"
    images = root / "coco/val2017"
    if not annotations.is_file() and allow_download:
        archive = download(f"{COCO_URL}/annotations/annotations_trainval2017.zip",
                           root / ".downloads/annotations_trainval2017.zip")
        with ZipFile(archive) as source, source.open("annotations/instances_val2017.json") as entry:
            save_stream(entry, annotations)
    if not annotations.is_file():
        raise FileNotFoundError(f"Place the COCO instance annotations at {annotations} or use --download")
    records = sorted(json.loads(annotations.read_text(encoding="utf-8-sig"))["images"], key=lambda row: row["id"])
    if not records or (limit is None and len(records) != 5000):
        raise ValueError(f"{annotations} does not describe the requested COCO val2017 split")
    names = [row["file_name"] for row in records[:limit]]
    if any(Path(name).name != name or "/" in name or "\\" in name for name in names):
        raise ValueError(f"Unexpected image path in {annotations}")
    missing = [name for name in names if not (images / name).is_file()]
    if missing and not allow_download:
        raise FileNotFoundError(f"{len(missing)} selected COCO images are missing from {images}")
    if missing and any(not re.fullmatch(r"[0-9]{12}\.jpg", name) for name in missing):
        raise ValueError("Automatic downloads require official COCO val2017 image names")
    if missing and limit is not None and limit <= 100:
        for name in missing:
            download(f"{COCO_URL}/val2017/{name}", images / name)
    elif missing:
        archive = download(f"{COCO_URL}/zips/val2017.zip", root / ".downloads/val2017.zip")
        with ZipFile(archive) as source:
            for name in missing:
                with source.open(f"val2017/{name}") as entry:
                    save_stream(entry, images / name)
    return images, annotations
