"""Read-only thyroid image inventory and group-aware development splitting.

Never infers patient identity from filenames. dHash collisions are *candidates*,
not proven duplicate images; review them and document the unresolved leakage risk.
Images and existing split manifests are never modified by this module.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageOps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def difference_hash(image):
    """64-bit dHash of a grayscale 9x8 thumbnail; hexadecimal storage."""
    thumb = ImageOps.grayscale(image).resize((9, 8))
    pixels = list(thumb.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value |= int(pixels[y * 9 + x + 1] > pixels[y * 9 + x]) << (y * 8 + x)
    return f"{value:016x}"


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parent[y] = x


def build_manifest(dataset_root, *, metadata_by_relative_path: Mapping | None = None,
                   groups_verified=False, split_by_relative_path: Mapping | None = None,
                   near_distance=4):
    """Read folders 0/1 recursively and return (DataFrame, aggregate QC dictionary).

    Metadata maps POSIX relative paths to mappings containing optional `patient_id`
    and `study_id`. IDs are accepted only when groups_verified=True; this flag is
    a caller assertion about provenance, not a guarantee of identity correctness.
    Split mapping is optional and is never used to call any cohort independent.
    IDs and paths can be sensitive; store any manifest privately.
    """
    import pandas as pd

    root = Path(dataset_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("dataset_root must be a directory")
    if not isinstance(near_distance, int) or not 0 <= near_distance <= 4:
        raise ValueError("near_distance must be an integer from 0 to 4")
    metadata = metadata_by_relative_path or {}
    split_map = split_by_relative_path or {}
    if metadata and not groups_verified:
        raise ValueError("Identity metadata requires groups_verified=True")
    rows, errors = [], Counter()
    for label in (0, 1):
        folder = root / str(label)
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class directory {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            # Avoid following symlinks outside the supplied dataset root.
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root):
                errors["outside_dataset_symlink"] += 1
                continue
            rel = path.relative_to(root).as_posix()
            try:
                digest = sha256_file(resolved)
                with Image.open(resolved) as image:
                    image.verify()
                with Image.open(resolved) as image:
                    width, height = image.size
                    fmt, mode = image.format, image.mode
                    perceptual = difference_hash(image)
                meta = metadata.get(rel, {})
                if not isinstance(meta, Mapping):
                    raise TypeError("metadata entry must be a mapping")
                rows.append({
                    "sample_id": hashlib.sha256(rel.encode("utf-8")).hexdigest(),
                    "relative_path": rel, "filepath": str(resolved), "label": label,
                    "sha256": digest, "dhash": perceptual, "width": width,
                    "height": height, "format": fmt, "mode": mode,
                    "patient_id": meta.get("patient_id"), "study_id": meta.get("study_id"),
                    "split": split_map.get(rel),
                })
            except (OSError, ValueError, TypeError) as exc:
                errors[type(exc).__name__] += 1
    if not rows:
        raise ValueError("No valid images found in class directories")
    df = pd.DataFrame(rows)
    if not df.sample_id.is_unique:
        raise ValueError("Sample IDs are not unique")
    df, near_pairs = assign_duplicate_groups(df, near_distance=near_distance)
    conflicts = int(df.groupby("sha256")["label"].nunique().gt(1).sum())
    near_conflicts = sum(df.iloc[a].label != df.iloc[b].label for a, b in near_pairs)
    counts = Counter(int(x) for x in df.label)
    qc = {"valid_images": len(df), "class_counts": dict(counts), "errors": dict(errors),
          "unique_sha256": int(df.sha256.nunique()),
          "exact_duplicate_groups": int((df.groupby("sha256").size() > 1).sum()),
          "extra_exact_copies": len(df) - int(df.sha256.nunique()),
          "conflicting_exact_hash_groups": conflicts, "near_candidate_pairs": len(near_pairs),
          "cross_label_near_candidates": int(near_conflicts),
          "patient_ids_verified_by_caller": bool(groups_verified),
          "patient_separation_proven": False,
          "limitation": "No patient identity is inferred; near hashes are candidates, and patient independence is not established."}
    return df, qc


def assign_duplicate_groups(df, *, near_distance=4):
    """Connect exact and near-hash candidate pairs, transitively, in memory.

    Five bit bands find every 64-bit dHash pair at distance <=4. Transitive
    clusters may over-group and should be reviewed; never delete on this basis.
    Returns a copy and positional-index near-pairs (excluding exact copies).
    """
    if not isinstance(near_distance, int) or not 0 <= near_distance <= 4:
        raise ValueError("near_distance must be an integer from 0 to 4")
    df = df.reset_index(drop=True).copy()
    required = {"sample_id", "sha256", "dhash"}
    if not required.issubset(df.columns) or not df.sample_id.is_unique:
        raise ValueError("Unique sample_id, sha256 and dhash are required")
    uf, exact = _UnionFind(len(df)), {}
    for i, h in enumerate(df.sha256):
        if h in exact:
            uf.join(exact[h], i)
        else:
            exact[h] = i
    bands = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    buckets, near = defaultdict(list), []
    for i, h in enumerate(df.dhash):
        v = int(h, 16)
        candidates = set()
        keys = []
        for band, (shift, width) in enumerate(bands):
            key = (band, (v >> shift) & ((1 << width) - 1))
            keys.append(key)
            candidates.update(buckets[key])
        for j in candidates:
            if df.iloc[j].sha256 != df.iloc[i].sha256 and (v ^ int(df.iloc[j].dhash, 16)).bit_count() <= near_distance:
                near.append((j, i))
                uf.join(j, i)
        for key in keys:
            buckets[key].append(i)
    members = defaultdict(list)
    for i, sample in enumerate(df.sample_id):
        members[uf.find(i)].append(sample)
    names = {key: hashlib.sha256("|".join(sorted(ids)).encode()).hexdigest()[:16]
             for key, ids in members.items()}
    df["duplicate_group_id"] = [names[uf.find(i)] for i in range(len(df))]
    return df, near


def grouping_components(df, *, groups_verified=False, group_column="patient_id"):
    """Unify duplicate components and verified patient/study components.

    When identity is unavailable, grouping by duplicate cluster reduces known
    leakage but does not establish patient independence. Partial verified group
    coverage fails closed rather than silently treating missing IDs as unique.
    """
    import pandas as pd
    df = df.reset_index(drop=True)
    if "duplicate_group_id" not in df or df.duplicate_group_id.isna().any():
        raise ValueError("complete duplicate_group_id required")
    if groups_verified:
        if group_column not in ("patient_id", "study_id") or group_column not in df:
            raise ValueError("explicit patient_id or study_id column required")
        groups = df[group_column]
        if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
            raise ValueError("verified group IDs must be complete")
    uf = _UnionFind(len(df))
    seen_dup, seen_identity = {}, {}
    for i, row in df.iterrows():
        duplicate = row["duplicate_group_id"]
        if duplicate in seen_dup:
            uf.join(i, seen_dup[duplicate])
        else:
            seen_dup[duplicate] = i
        if groups_verified:
            identity = str(row[group_column]).strip()
            if identity in seen_identity:
                uf.join(i, seen_identity[identity])
            else:
                seen_identity[identity] = i
    return pd.Series([uf.find(i) for i in range(len(df))], index=df.index, name="group_component")


def development_group_folds(df, *, n_splits=5, seed=42, groups_verified=False,
                            group_column="patient_id"):
    """Return positional train/validation indices for development data only.

    Excludes any rows tagged test, external, or unknown split. If no split is
    provided all rows are exploratory development data. Caller must not present
    reshuffled historical test images as independent final evaluation.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    required = {"sample_id", "label", "sha256", "duplicate_group_id"}
    if not required.issubset(df.columns) or not df.sample_id.is_unique:
        raise ValueError("manifest lacks required unique fields")
    if df.groupby("sha256")["label"].nunique().gt(1).any():
        raise ValueError("Conflicting exact-image labels must be resolved first")
    if "split" in df and df["split"].notna().any():
        permitted = df["split"].astype(str).str.lower().isin(["train", "validation", "val", "development", "dev"])
        indices = np.flatnonzero(permitted.to_numpy())
    else:
        indices = np.arange(len(df))
    subset = df.iloc[indices].reset_index(drop=True)
    if set(subset.label.unique()) != {0, 1}:
        raise ValueError("Development data must contain both binary classes")
    groups = grouping_components(subset, groups_verified=groups_verified, group_column=group_column)
    if groups.nunique() < n_splits:
        raise ValueError("Not enough independent groups for the requested folds")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for train, val in splitter.split(subset, subset.label, groups):
        if set(groups.iloc[train]) & set(groups.iloc[val]):
            raise AssertionError("Group leakage detected")
        if set(subset.label.iloc[train]) != {0, 1} or set(subset.label.iloc[val]) != {0, 1}:
            raise ValueError("A fold lacks a class; reduce folds or improve grouping")
        folds.append((indices[train], indices[val]))
    return folds


def audit_existing_split_leakage(df, *, groups_verified=False, group_column="patient_id"):
    """Count group intersections across supplied splits, without exposing IDs."""
    if "split" not in df or df.split.isna().any():
        raise ValueError("Complete existing split labels required")
    components = grouping_components(df, groups_verified=groups_verified, group_column=group_column)
    names = sorted(df.split.astype(str).unique())
    result = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga = set(components[df.split.astype(str).to_numpy() == a])
            gb = set(components[df.split.astype(str).to_numpy() == b])
            result[f"{a} vs {b}"] = len(ga & gb)
    return {"overlapping_components": result,
            "patient_independence_verifiable": bool(groups_verified and group_column == "patient_id"),
            "note": "Zero detected overlaps does not rule out unobserved same-patient or near-duplicate cases."}
