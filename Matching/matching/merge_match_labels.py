"""Merge eye labels from one match_labels.json into another (keyed by GPKG fids).

Adds records whose (before_fid, after_fid) pair is not yet in the target; pairs
already present are left untouched and reported (with a warning when the two
labels disagree). The target is backed up before writing.

Example (add confirmed pipeline-review matches to the 3D manual-match DB):
  python -m matching.merge_match_labels \\
    --source ../../segmentation/pipeline_review_lr_v2/eval/match_labels.json \\
    --target ../../segmentation/manual_match_2024_2025_3d/eval/match_labels.json \\
    --labels confirmed_match
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from .evaluate_matches import VALID_LABELS, load_labels_db, save_labels_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--labels",
        default="confirmed_match",
        help="Comma-separated labels to copy (e.g. confirmed_match,not_match)",
    )
    parser.add_argument(
        "--replace-unsure",
        action="store_true",
        help="Overwrite target records labeled 'unsure' when the source has a different label",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    wanted = {s.strip() for s in args.labels.split(",") if s.strip()}
    unknown = wanted - set(VALID_LABELS)
    if unknown:
        raise SystemExit(f"Unknown labels {sorted(unknown)}; valid: {sorted(VALID_LABELS)}")

    src = load_labels_db(args.source)
    dst = load_labels_db(args.target)
    existing = {
        (r.get("before_fid"), r.get("after_fid")): r for r in dst["labels"].values()
        if r.get("before_fid") is not None and r.get("after_fid") is not None
    }

    added, replaced, skipped, conflicts = [], [], 0, []
    for rec in src["labels"].values():
        if rec.get("label") not in wanted:
            continue
        pair = (rec.get("before_fid"), rec.get("after_fid"))
        if None in pair:
            continue
        old = existing.get(pair)
        if (
            args.replace_unsure
            and old is not None
            and old.get("label") == "unsure"
            and rec.get("label") != "unsure"
        ):
            new = dict(rec)
            new["label_id"] = old["label_id"]
            new["merged_from"] = str(args.source.resolve())
            new["replaced_label"] = f"{old.get('label')}/{old.get('reason') or ''}"
            dst["labels"][old["label_id"]] = new
            existing[pair] = new
            replaced.append(pair)
            continue
        if old is not None:
            skipped += 1
            if existing[pair].get("label") != rec.get("label"):
                conflicts.append((pair, existing[pair].get("label"), rec.get("label")))
            continue
        new = dict(rec)
        new["label_id"] = f"merged_b{pair[0]}_a{pair[1]}"
        new["merged_from"] = str(args.source.resolve())
        dst["labels"][new["label_id"]] = new
        existing[pair] = new
        added.append(pair)

    print(f"source: {args.source}  ->  target: {args.target}")
    print(
        f"  add {len(added)} new pair(s); replace {len(replaced)} unsure; "
        f"{skipped} already in target"
    )
    for pair, old, new in conflicts:
        print(f"  WARNING label differs for fid pair {pair}: target={old} source={new} (target kept)")
    if args.dry_run or not (added or replaced):
        print("  (nothing written)")
        return
    if args.target.exists():
        backup = args.target.with_name(
            f"{args.target.stem}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}{args.target.suffix}"
        )
        shutil.copy2(args.target, backup)
        print(f"  backup: {backup}")
    save_labels_db(dst, args.target, also_geojson=True)


if __name__ == "__main__":
    main()
