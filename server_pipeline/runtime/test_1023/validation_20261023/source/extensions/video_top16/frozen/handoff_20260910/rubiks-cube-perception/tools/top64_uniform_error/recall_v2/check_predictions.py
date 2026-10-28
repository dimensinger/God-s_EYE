"""Pre-judge input check for a predictions file (GTR-v1 milestone P1, section 4).

The judge in ``evaluation.py`` is deliberately forgiving per frame: a frame it
cannot evaluate becomes a named state that still counts in the denominator, so
one bad row never silently improves a rate.  Forgiveness is wrong *before* the
run, though -- a predictions file whose key set does not match the frozen
manifest, or that carries a NaN pose, is not a dataset with a few hard frames.
It is a different dataset, and its acceptance number is not comparable to the
frozen one.

So this is the strict gate.  It answers one question: may this predictions file
be judged against this manifest at all?  Nothing here reads GT *geometry* for
scoring -- the GT file is used only for its camera matrix, which the
in-front-of-camera test needs.

Usage::

    python -m tools.top64_uniform_error.recall_v2.check_predictions \\
        --predictions <predictions.jsonl> --manifest <frozen manifest> \\
        [--gt <hidden_gt.jsonl>] [--json <report.json>]

Exit codes (CI reads these; they are also written into the report):

===  ==========================================================
  0  clean
  2  bad arguments or unreadable input
  3  duplicate frame_key
  4  key set differs from the manifest
  5  non-finite value in the file
  6  malformed candidate record
  7  candidate geometry invalid under the real projection model
  8  duplicate candidate_id inside one frame
===  ==========================================================
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import geometry_metric as gm
from .evaluation import DuplicateFrameKey, load_manifest

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_DUPLICATE_KEY = 3
EXIT_KEYSET_MISMATCH = 4
EXIT_NON_FINITE = 5
EXIT_SCHEMA = 6
EXIT_GEOMETRY = 7
EXIT_DUPLICATE_CANDIDATE = 8

CANDIDATE_FIELDS = ("rvec", "tvec", "theta1_deg", "theta2_deg")

# Highest exit code wins, so the report names the most structural problem first.
SEVERITY = [EXIT_GEOMETRY, EXIT_SCHEMA, EXIT_DUPLICATE_CANDIDATE, EXIT_NON_FINITE,
            EXIT_KEYSET_MISMATCH, EXIT_DUPLICATE_KEY, EXIT_OK]


class NonFiniteValue(ValueError):
    """Raised for a JSON ``NaN``/``Infinity`` literal.

    ``json.loads`` accepts these by default, so a non-finite pose can pass a
    plain parse without complaint.  It must not: section 1.4 makes finiteness
    part of the geometry contract, and a NaN propagates into every comparison
    as ``False`` rather than raising.
    """


def _reject_constant(name: str):
    raise NonFiniteValue(f"JSON literal {name!r} is not a finite number")


def read_predictions(path: Path) -> list[dict]:
    """Read JSONL, rejecting non-finite literals and duplicate frame_keys."""
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line, parse_constant=_reject_constant))
        except NonFiniteValue as error:
            raise NonFiniteValue(f"{path}:{number}: {error}") from error
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number} is not valid JSON: {error}") from error
    seen: dict[str, int] = {}
    for index, record in enumerate(records):
        key = record.get("frame_key")
        if key in seen:
            raise DuplicateFrameKey(
                f"{path}: frame_key {key!r} at rows {seen[key]} and {index}")
        seen[key] = index
    return records


def _camera_matrices(gt_path: Path | None, observations_path: Path | None) -> dict:
    """frame_key -> K, from whichever reference file is available."""
    for path in (gt_path, observations_path):
        if path is None:
            continue
        matrices = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "scene" in record:
                matrices[record["frame_key"]] = np.asarray(record["scene"]["K"],
                                                           dtype=np.float64)
            elif "K" in record:
                matrices[record["frame_key"]] = np.asarray(record["K"], dtype=np.float64)
        if matrices:
            return matrices
    return {}


def check_candidates(record: dict, camera: np.ndarray | None) -> list[dict]:
    """Schema and geometry findings for one prediction record."""
    findings = []
    key = record.get("frame_key")
    candidates = record.get("candidates")
    if not isinstance(candidates, list):
        return [{"frame_key": key, "code": EXIT_SCHEMA,
                 "detail": "candidates is missing or not a list"}]
    if not candidates:
        findings.append({"frame_key": key, "code": EXIT_SCHEMA,
                         "detail": "candidates is empty"})
    # Section 1.2's rule for repeated frame_keys applies inside a frame too: the
    # judge keys checked candidates by candidate_id, so a duplicate would
    # silently collapse two candidates into one.
    id_counts: dict = {}
    for candidate in candidates:
        if isinstance(candidate, dict) and "candidate_id" in candidate:
            ident = candidate["candidate_id"]
            id_counts[ident] = id_counts.get(ident, 0) + 1
    duplicated = sorted(str(ident) for ident, count in id_counts.items() if count > 1)
    if duplicated:
        findings.append({
            "frame_key": key, "code": EXIT_DUPLICATE_CANDIDATE,
            "detail": f"{len(duplicated)} candidate_id value(s) repeat inside this "
                      f"frame; the judge keys candidates by candidate_id",
            "duplicated_candidate_ids": duplicated[:20]})
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            findings.append({"frame_key": key, "code": EXIT_SCHEMA,
                             "detail": f"candidate {index} is not an object"})
            continue
        missing = [field for field in CANDIDATE_FIELDS if field not in candidate]
        if missing:
            findings.append({"frame_key": key, "code": EXIT_SCHEMA,
                             "detail": f"candidate {index} missing {missing}"})
            continue
        if camera is None:
            continue
        state = gm.candidate_geometry_state(candidate, camera)
        if not state["valid"]:
            findings.append({"frame_key": key, "code": EXIT_GEOMETRY,
                             "detail": f"candidate {index}: {state['reason']}",
                             "reason": state["reason"]})
    return findings


def check(predictions_path: Path, manifest_path: Path, *,
          gt_path: Path | None = None,
          observations_path: Path | None = None) -> dict:
    """Run every check and return the report (never raises for a finding)."""
    report = {"predictions": str(predictions_path), "manifest": str(manifest_path),
              "exit_code": EXIT_OK, "findings": [], "counts": {}}

    try:
        expected = load_manifest(manifest_path)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        report["findings"].append({"code": EXIT_USAGE,
                                   "detail": f"manifest unreadable: {error}"})
        report["exit_code"] = EXIT_USAGE
        return report

    try:
        records = read_predictions(predictions_path)
    except DuplicateFrameKey as error:
        report["findings"].append({"code": EXIT_DUPLICATE_KEY, "detail": str(error)})
        report["exit_code"] = EXIT_DUPLICATE_KEY
        return report
    except NonFiniteValue as error:
        report["findings"].append({"code": EXIT_NON_FINITE, "detail": str(error)})
        report["exit_code"] = EXIT_NON_FINITE
        return report
    except Exception as error:  # noqa: BLE001
        report["findings"].append({"code": EXIT_USAGE,
                                   "detail": f"predictions unreadable: {error}"})
        report["exit_code"] = EXIT_USAGE
        return report

    if len(expected) != len(set(expected)):
        report["findings"].append(
            {"code": EXIT_DUPLICATE_KEY,
             "detail": "the manifest itself repeats a frame_key"})

    present = {record["frame_key"] for record in records}
    wanted = set(expected)
    missing = sorted(wanted - present)
    extra = sorted(present - wanted)
    report["counts"] = {"manifest": len(expected), "predictions": len(records),
                        "missing": len(missing), "extra": len(extra)}
    if missing or extra:
        report["findings"].append(
            {"code": EXIT_KEYSET_MISMATCH,
             "detail": f"{len(missing)} manifest keys have no prediction, "
                       f"{len(extra)} predictions are not in the manifest",
             "missing_sample": missing[:20], "extra_sample": extra[:20]})

    cameras = _camera_matrices(gt_path, observations_path)
    if not cameras:
        report["findings"].append(
            {"code": EXIT_USAGE, "severity": "warning",
             "detail": "no camera matrix available; geometry checks were skipped. "
                       "Pass --gt or --observations to enable them."})

    for record in records:
        report["findings"].extend(
            check_candidates(record, cameras.get(record["frame_key"])))

    codes = {finding["code"] for finding in report["findings"]
             if finding.get("severity") != "warning"}
    for code in SEVERITY:
        if code in codes:
            report["exit_code"] = code
            break
    report["ok"] = report["exit_code"] == EXIT_OK
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None)
    parser.add_argument("--observations", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None,
                        help="write the report here as well as to stdout")
    parser.add_argument("--quiet", action="store_true",
                        help="print only the exit code and counts")
    args = parser.parse_args(argv)

    report = check(args.predictions, args.manifest, gt_path=args.gt,
                   observations_path=args.observations)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "exit_code": report["exit_code"],
                      "counts": report["counts"],
                      "n_findings": len(report["findings"])},
                     ensure_ascii=False) if args.quiet else text)
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
