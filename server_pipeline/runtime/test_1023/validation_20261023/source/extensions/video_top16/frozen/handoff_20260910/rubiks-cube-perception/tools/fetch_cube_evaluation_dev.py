#!/usr/bin/env python3
"""Materialize a small, video-stratified development diagnostic pack.

The source server is read-only.  Selected image bytes and both original
LabelMe annotations are streamed through stdout as an in-memory tar archive;
the script then verifies every file against the frozen unified manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.cube_perception.data import iter_jsonl  # noqa: E402


DEFAULT_MANIFEST = (
    REPO_ROOT / "artifacts" / "data" / "cube_point_dataset_20260911" / "unified_manifest.jsonl"
)
DEFAULT_OUTPUT = REPO_ROOT / "external" / "evaluation_dev"
PACK_SCHEMA = "cube-development-pack-v1"


REMOTE_TAR_PROGRAM = r'''
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

CFG = json.loads(__CONFIG_JSON__)


def add_bytes(archive, name, payload):
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = 0o644
    info.mtime = 0
    archive.addfile(info, io.BytesIO(payload))


point_zip_path = CFG["point_zip_path"]
with zipfile.ZipFile(point_zip_path) as point_zip:
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT) as output:
        for item in CFG["items"]:
            sample_id = item["sample_id"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample_id):
                raise ValueError("unsafe sample id: " + sample_id)
            image_member = item["image_member"]
            image_suffix = Path(image_member).suffix.lower()
            add_bytes(output, "images/" + sample_id + image_suffix, point_zip.read(image_member))
            add_bytes(output, "labels/points/" + sample_id + ".json", point_zip.read(item["point_annotation_member"]))
            add_bytes(output, "labels/masks/" + sample_id + ".json", Path(item["mask_annotation_path"]).read_bytes())
'''


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: int, *parts: Any) -> str:
    joined = ":".join(str(part) for part in parts)
    return hashlib.sha256(f"{seed}:{joined}".encode("utf-8")).hexdigest()


def video_stratified_sample(
    records: Iterable[Mapping[str, Any]], *, count: int, seed: int
) -> list[dict[str, Any]]:
    """Select records round-robin across videos after stable within-video shuffle."""
    if count < 0:
        raise ValueError("count must be non-negative")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in records:
        record = dict(source)
        if record.get("split") != "development":
            raise ValueError(f"non-development record reached selector: {record.get('sample_id')}")
        video_id = record.get("video_id")
        if video_id in (None, "", "UNKNOWN"):
            raise ValueError(f"development record lacks video_id: {record.get('sample_id')}")
        groups[str(video_id)].append(record)
    for video_id, group in groups.items():
        group.sort(key=lambda item: stable_rank(seed, video_id, item["sample_id"]))
    video_order = sorted(groups, key=lambda video_id: stable_rank(seed, "video", video_id))
    offsets = {video_id: 0 for video_id in video_order}
    selected = []
    while len(selected) < min(count, sum(map(len, groups.values()))):
        progress = False
        for video_id in video_order:
            offset = offsets[video_id]
            if offset >= len(groups[video_id]):
                continue
            selected.append(groups[video_id][offset])
            offsets[video_id] += 1
            progress = True
            if len(selected) >= count:
                break
        if not progress:
            break
    return selected


def remote_items(selected: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    zip_paths = {record["image"]["zip_path"] for record in selected}
    hosts = {record["image"].get("host") for record in selected}
    if len(zip_paths) != 1 or len(hosts) != 1:
        raise ValueError("selected records must share one remote ZIP and host")
    items = []
    for record in selected:
        mask_annotation = record.get("mask", {}).get("annotation", {})
        if not mask_annotation.get("path"):
            raise ValueError(f"{record['sample_id']}: missing original mask annotation path")
        items.append({
            "sample_id": record["sample_id"],
            "image_member": record["image"]["member"],
            "point_annotation_member": record["annotation"]["member"],
            "mask_annotation_path": mask_annotation["path"],
        })
    return str(next(iter(hosts))), items


def fetch_tar(host: str, point_zip_path: str, items: list[dict[str, Any]], timeout: int) -> bytes:
    config = {"point_zip_path": point_zip_path, "items": items}
    program = REMOTE_TAR_PROGRAM.replace(
        "__CONFIG_JSON__", repr(json.dumps(config, ensure_ascii=False))
    ).encode("utf-8")
    completed = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, "python3", "-"],
        input=program,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"remote transfer failed with exit {completed.returncode}:\n"
            + completed.stderr.decode("utf-8", errors="replace")[-4000:]
        )
    return completed.stdout


def expected_members(selected: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    expected = {}
    for record in selected:
        sample_id = record["sample_id"]
        suffix = Path(record["image"]["member"]).suffix.lower()
        expected[f"images/{sample_id}{suffix}"] = (sample_id, "image")
        expected[f"labels/points/{sample_id}.json"] = (sample_id, "point_annotation")
        expected[f"labels/masks/{sample_id}.json"] = (sample_id, "mask_annotation")
    return expected


def extract_verified(
    payload: bytes, output: Path, selected: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    expected = expected_members(selected)
    by_id = {record["sample_id"]: record for record in selected}
    observed: dict[str, dict[str, str]] = defaultdict(dict)
    failures = []
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError("remote tar contains duplicate member names")
        unexpected = sorted(set(names) - set(expected))
        missing = sorted(set(expected) - set(names))
        if unexpected or missing:
            raise ValueError(f"remote tar member mismatch: unexpected={unexpected}, missing={missing}")
        for member in members:
            if not member.isfile():
                raise ValueError(f"non-file tar member is forbidden: {member.name}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read tar member {member.name}")
            data = source.read()
            sample_id, kind = expected[member.name]
            record = by_id[sample_id]
            expected_sha = {
                "image": record["image"]["sha256"],
                "point_annotation": record["annotation"]["sha256"],
                "mask_annotation": record["mask"]["annotation"]["sha256"],
            }[kind]
            actual_sha = sha256_bytes(data)
            if actual_sha != expected_sha:
                failures.append({
                    "sample_id": sample_id,
                    "kind": kind,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                })
                continue
            destination = output / Path(member.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, destination)
            observed[sample_id][kind] = str(destination.resolve())
    return observed, failures


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_pack(
    manifest: Path,
    output: Path,
    *,
    count: int,
    seed: int,
    timeout: int,
) -> dict[str, Any]:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output}")
    records = list(iter_jsonl(manifest))
    development = [record for record in records if record.get("split") == "development"]
    train_ids = {record["sample_id"] for record in records if record.get("split") == "train"}
    selected = video_stratified_sample(development, count=count, seed=seed)
    selected_ids = {record["sample_id"] for record in selected}
    if selected_ids & train_ids:
        raise ValueError("selected development IDs overlap training IDs")
    if not selected:
        raise ValueError("no development records selected")
    host, items = remote_items(selected)
    zip_paths = {record["image"]["zip_path"] for record in selected}
    payload = fetch_tar(host, next(iter(zip_paths)), items, timeout)
    output.mkdir(parents=True, exist_ok=True)
    observed, failures = extract_verified(payload, output, selected)
    if failures:
        raise RuntimeError(f"SHA-256 verification failed: {failures}")

    local_records = []
    for record in selected:
        copied = json.loads(json.dumps(record))
        paths = observed[record["sample_id"]]
        copied["source_image"] = copied["image"]
        copied["image"] = {
            **copied["image"],
            "storage": "local_file",
            "path": paths["image"],
            "local_path": paths["image"],
            "source_storage": "remote_zip",
        }
        copied["annotation"]["local_path"] = paths["point_annotation"]
        copied["mask"]["annotation"]["local_path"] = paths["mask_annotation"]
        copied["development_pack"] = {
            "schema_version": PACK_SCHEMA,
            "purpose": "development-only localization and mask diagnostics",
            "blind_eligible": False,
            "selection": "deterministic_round_robin_video_stratified",
            "selection_seed": seed,
        }
        local_records.append(copied)

    write_jsonl(output / "evaluation_manifest.jsonl", local_records)
    group_counts = dict(sorted(Counter(str(record["video_id"]) for record in local_records).items()))
    summary = {
        "schema_version": PACK_SCHEMA,
        "source_manifest": str(manifest.resolve()),
        "source_manifest_sha256": sha256_file(manifest),
        "remote_host": host,
        "purpose": "development-only CPU localization and mask diagnostics",
        "blind_eligible": False,
        "requested_count": count,
        "selected_count": len(local_records),
        "selection_seed": seed,
        "selection_method": "deterministic_round_robin_video_stratified",
        "video_group_count": len(group_counts),
        "samples_by_video": group_counts,
        "split_counts": dict(sorted(Counter(record["split"] for record in local_records).items())),
        "train_sample_id_overlap_count": len(selected_ids & train_ids),
        "sha256_failure_count": 0,
        "files_verified": len(local_records) * 3,
        "contains_original_point_labelme": True,
        "contains_original_mask_labelme": True,
        "contains_train_records": False,
    }
    write_json(output / "summary.json", summary)
    readme = f"""# Evaluation development pack

This pack contains {len(local_records)} records selected only from the grouped
`development` split, stratified across {len(group_counts)} source videos. Each
record includes the original JPEG, the original point LabelMe JSON, and the
original mask LabelMe JSON. All {len(local_records) * 3} files were checked
against SHA-256 values in the unified manifest after transfer.

Use `evaluation_manifest.jsonl` for CPU error diagnosis. This pack is not an
independent blind test and cannot establish the final per-facelet IoU criterion.
No training-split sample is included.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    products = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = path.relative_to(output).as_posix()
        products[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(output / "file_manifest.json", {
        "schema_version": PACK_SCHEMA,
        "file_count_before_this_manifest": len(products),
        "files": products,
    })
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--timeout", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 1 <= args.count <= 60:
        raise SystemExit("--count must be between 1 and 60")
    summary = build_pack(
        args.manifest, args.output, count=args.count, seed=args.seed, timeout=args.timeout
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
