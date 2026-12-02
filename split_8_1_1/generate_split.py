"""Reproduce the fixed 8:1:1 image-group split without modifying any images.

Dependencies: Python 3.10+, Pillow and NumPy. Run this file directly.
Image paths in the lists are relative to Dataset, not to this script directory.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import io
import json
import random
import platform

import numpy as np
import PIL
from PIL import Image

OUTPUT = Path(__file__).resolve().parent
DATASET = OUTPUT.parent
SEED = 42
PHASH_MAX = 8
DHASH_MAX = 12
CORRELATION_MIN = 0.93
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def numeric_key(name):
    return int(Path(name).stem)


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def allocate(total, weights):
    """Largest remainder allocation with stable tie-breaking."""
    keys = list(weights)
    scale = sum(weights.values())
    raw = {k: total * weights[k] / scale for k in keys}
    result = {k: int(raw[k]) for k in keys}
    remainder = total - sum(result.values())
    order = sorted(keys, key=lambda k: (-(raw[k] - result[k]), keys.index(k)))
    for key in order[:remainder]:
        result[key] += 1
    return result


def subset(groups, target):
    """Select complete groups with exactly the requested number of files."""
    possibilities = {0: ()}
    for group in groups:
        weight = len(group["members"])
        for count, chosen in sorted(list(possibilities.items()), reverse=True):
            new_count = count + weight
            if new_count <= target and new_count not in possibilities:
                possibilities[new_count] = (*chosen, group["group_id"])
        if target in possibilities:
            return set(possibilities[target])
    raise ValueError(f"Cannot allocate {target} files without splitting image groups")


def main():
    with (OUTPUT / "image_metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
        metadata = {r["filename"]: r for r in csv.DictReader(stream)}
    files = sorted(DATASET.glob("*.png"), key=lambda p: numeric_key(p.name))
    if set(metadata) != {p.name for p in files}:
        raise ValueError("Image inventory changed; review metadata before creating a new split")
    n = len(files)
    cosine = np.cos(np.pi * (2 * np.arange(32)[None, :] + 1) * np.arange(8)[:, None] / 64)
    rows = []
    for p in files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest != metadata[p.name]["sha256"]:
            raise ValueError(f"Image content changed: {p.name}")
        with Image.open(p) as source:
            rgb = source.convert("RGB")
            small = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
            coefficients = (cosine @ small @ cosine.T).ravel()
            bits = coefficients > np.median(coefficients[1:])
            bits[0] = False
            phash = int("".join("1" if x else "0" for x in bits), 2)
            gray = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            dhash = int("".join("1" if x else "0" for x in (gray[:, 1:] > gray[:, :-1]).ravel()), 2)
            pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            rows.append({"filename": p.name, "sha256": digest, "pixel_sha256": pixel_hash,
                         "width": rgb.width, "height": rgb.height, "phash": phash,
                         "dhash": dhash, "small": small,
                         "foreground_fraction": float(metadata[p.name]["foreground_fraction"])})

    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def unite(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    exact = defaultdict(list)
    for i, row in enumerate(rows):
        exact[row["pixel_sha256"]].append(i)
    pairs = []
    for members in exact.values():
        for i in members[1:]:
            unite(members[0], i)
            pairs.append({"file_a": rows[members[0]]["filename"], "file_b": rows[i]["filename"],
                          "reason": "identical_pixels", "phash_distance": 0, "dhash_distance": 0,
                          "correlation": 1.0})
    for i, a in enumerate(rows):
        for j in range(i + 1, n):
            b = rows[j]
            if a["pixel_sha256"] == b["pixel_sha256"] or (a["width"], a["height"]) != (b["width"], b["height"]):
                continue
            hd = (a["phash"] ^ b["phash"]).bit_count()
            dd = (a["dhash"] ^ b["dhash"]).bit_count()
            if hd > PHASH_MAX or dd > DHASH_MAX:
                continue
            correlation = float(np.corrcoef(a["small"].ravel(), b["small"].ravel())[0, 1])
            if correlation >= CORRELATION_MIN:
                unite(i, j)
                pairs.append({"file_a": a["filename"], "file_b": b["filename"], "reason": "near_duplicate",
                              "phash_distance": hd, "dhash_distance": dd, "correlation": correlation})

    components = defaultdict(list)
    for i in range(n):
        components[find(i)].append(i)
    square_areas = [r["foreground_fraction"] for r in rows if r["width"] == r["height"]]
    quartiles = np.quantile(square_areas, [0.25, 0.5, 0.75]).tolist()
    groups = []
    for k, members in enumerate(sorted(components.values(), key=lambda x: min(x)), 1):
        group_id = f"G{k:04d}"
        first = rows[members[0]]
        if first["width"] != first["height"]:
            stratum = "landscape"
        else:
            fraction = float(np.median([rows[i]["foreground_fraction"] for i in members]))
            stratum = f"square_foreground_Q{int(np.searchsorted(quartiles, fraction, side='right')) + 1}"
        group = {"group_id": group_id, "members": members, "stratum": stratum}
        groups.append(group)
        for i in members:
            rows[i]["group_id"] = group_id
            rows[i]["stratum"] = stratum

    targets = allocate(n, RATIOS)
    strata = defaultdict(list)
    for g in groups:
        strata[g["stratum"]].append(g)
    strata = dict(sorted(strata.items()))
    weights = {k: sum(len(g["members"]) for g in v) for k, v in strata.items()}
    val_targets = allocate(targets["val"], weights)
    test_targets = allocate(targets["test"], weights)
    assignments = {}
    rng = random.Random(SEED)
    for stratum, candidates in strata.items():
        candidates = list(candidates)
        rng.shuffle(candidates)
        val_groups = subset(candidates, val_targets[stratum])
        remaining = [g for g in candidates if g["group_id"] not in val_groups]
        rng.shuffle(remaining)
        test_groups = subset(remaining, test_targets[stratum])
        for g in candidates:
            split = "val" if g["group_id"] in val_groups else "test" if g["group_id"] in test_groups else "train"
            assignments[g["group_id"]] = split
            for i in g["members"]:
                rows[i]["split"] = split

    actual = Counter(r["split"] for r in rows)
    assert actual == targets, (actual, targets)
    partition = {s: {r["filename"] for r in rows if r["split"] == s} for s in RATIOS}
    assert set.union(*partition.values()) == {p.name for p in files}
    assert all(not partition[a] & partition[b] for a in RATIOS for b in RATIOS if a != b)
    assert all(len({rows[i]["split"] for i in g["members"]}) == 1 for g in groups)
    assert all(len({rows[i]["split"] for i in members}) == 1 for members in exact.values())
    by_name = {r["filename"]: r for r in rows}
    assert all(by_name[p["file_a"]]["split"] == by_name[p["file_b"]]["split"] for p in pairs)
    representatives = {min(members) for members in exact.values()}
    unique_counts = Counter(rows[i]["split"] for i in representatives)

    for split in RATIOS:
        names = sorted(partition[split], key=numeric_key)
        (OUTPUT / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        names = [rows[i]["filename"] for i in sorted(representatives) if rows[i]["split"] == split]
        (OUTPUT / f"{split}_unique.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    manifest_fields = ["filename", "split", "group_id", "stratum", "width", "height", "foreground_fraction", "sha256", "pixel_sha256"]
    manifest = [{k: r[k] for k in manifest_fields} for r in rows]
    (OUTPUT / "split_manifest.csv").write_text(csv_text(manifest, manifest_fields), encoding="utf-8-sig")
    group_rows = [{"group_id": g["group_id"], "split": assignments[g["group_id"]], "stratum": g["stratum"],
                   "size": len(g["members"]), "members": "|".join(rows[i]["filename"] for i in g["members"])} for g in groups]
    (OUTPUT / "image_groups.csv").write_text(csv_text(group_rows, ["group_id", "split", "stratum", "size", "members"]), encoding="utf-8-sig")
    (OUTPUT / "pairs_to_keep_together.csv").write_text(csv_text(pairs, ["file_a", "file_b", "reason", "phash_distance", "dhash_distance", "correlation"]), encoding="utf-8-sig")
    summary = {"split_version": "2026-12-02-v1", "status": "new_prospective_split", "seed": SEED,
               "runtime": {"python":platform.python_version(),"numpy":np.__version__,"Pillow":PIL.__version__},
               "images": n, "unique_pixel_contents": len(exact), "duplicate_extra_files": n-len(exact),
               "exact_duplicate_groups": sum(len(v)>1 for v in exact.values()), "image_groups": len(groups),
               "near_duplicate_pair_links": sum(p["reason"]=="near_duplicate" for p in pairs),
               "targets": targets, "counts": dict(actual), "percentages": {k:100*v/n for k,v in actual.items()},
               "unique_only_counts": dict(unique_counts), "stratum_counts": weights,
               "split_stratum_counts": {s:dict(Counter(r["stratum"] for r in rows if r["split"]==s)) for s in RATIOS},
               "phash_max_distance": PHASH_MAX, "dhash_max_distance": DHASH_MAX,
               "minimum_correlation": CORRELATION_MIN, "foreground_area_quartiles": quartiles,
               "physical_meter_ids_available": False,
               "checks": {"complete_coverage":True,"no_filename_overlap":True,"no_pixel_duplicate_overlap":True,"no_detected_image_group_overlap":True}}
    (OUTPUT / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
