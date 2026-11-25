"""Road genome census over built models (docs/GENOME.md).

Runs ``roader.validate.genome.genes`` over a list of models and writes
<out>/genome.json (every record, per model) and <out>/genome.md (per gene: bound,
real-site distribution with the site holding each extreme, synthetic ranges, and
values outside the bound).

Models come from:

- ``--model LABEL=PATH``: an existing native model (``model.json``) of a real site;
- ``--unit CONFIG``: a real site built model-only (``run_pipeline``, no solids or
  gates) into <out>/models/<site>/model.json, reused when it exists;
- ``--scenes truth`` / ``--scenes built``: the synthetic catalogue
  (``tests/pipeline/scenes.py``) at its defaults and at the ``PARAM_RANGES``
  extremes. ``truth`` reads each scene's truth model (every variant: default, each
  parameter at its low and high, all low, all high). ``built`` runs the scene's
  points and vectors through ``run_pipeline`` (D-018 holdout, no solids) for the
  default, all-low and all-high variants, saved under <out>/scenes/ and reused.

    python scripts/genome_census.py --out data/genome --model woburn=path/to/model.json \
        --unit configs/units/dallas_high_five_i635_us75.toml --scenes truth --scenes built
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from roader.model.serialize import dumps, loads
from roader.validate.genome import GENES, genes


def site_model(unit: Path, out: Path) -> tuple[str, Path]:
    from roader import build as B
    from roader.io import load_unit_config, read_vectors

    cfg = load_unit_config(unit)
    path = out / "models" / cfg.site_id / "model.json"
    if not path.exists():
        B.verify_inputs(cfg)
        frame = cfg.frame()
        src = cfg.lidar[0]
        points, rec = B.read_points(src.path, cfg.aoi_lonlat, frame, 0, name=src.name, year=src.year, quality_level=src.quality_level)
        vectors = read_vectors(cfg.vectors, frame)
        unit_rec = B.build_unit_record(cfg, [rec])
        pavement = B.pavement_points(points, vectors)
        model = B.run_pipeline(points, vectors, frame, unit_rec, holdout=B.holdout_for(points, pavement)).model
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(dumps(model))
    return cfg.site_id, path


def variants(name: str, corners_only: bool) -> list[tuple[str, dict]]:
    from tests.pipeline import scenes as S

    ranges = S.PARAM_RANGES.get(name, {})
    out = [("default", {})]
    if not corners_only:
        for key, (lo, hi) in sorted(ranges.items()):
            out += [(f"{key}=lo", {key: lo}), (f"{key}=hi", {key: hi})]
    if ranges and (corners_only or len(ranges) > 1):
        out += [("all=lo", {k: lo for k, (lo, _hi) in ranges.items()}), ("all=hi", {k: hi for k, (_lo, hi) in ranges.items()})]
    return out


def built_scene(scene, path: Path):
    from roader.io import from_synthetic
    from roader.pipeline import holdout_for, run_pipeline
    from tests.pipeline import scenes as S

    if path.exists():
        return loads(path.read_text())
    sp = S.scene_points(scene, spacing=0.6, seed=7)
    pts = from_synthetic(sp)
    model = run_pipeline(pts, S.scene_vectors(scene), scene.model.frame, scene.model.unit, holdout=holdout_for(pts, S.pavement_xyz(sp))).model
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(model))
    return model


def scene_records(mode: str, out: Path, only: list[str] | None) -> dict:
    from tests.pipeline import scenes as S

    result = {}
    for name in sorted(S.SCENES):
        if only and name not in only:
            continue
        for tag, params in variants(name, corners_only=mode == "built"):
            label = f"{name}[{tag}]"
            t0 = time.time()
            entry = {"kind": f"scene-{mode}", "scene": name, "params": params}
            try:
                scene = S.SCENES[name](**params)
                model = scene.model if mode == "truth" else built_scene(scene, out / "scenes" / name / tag.replace("=", "_") / "model.json")
                entry["records"] = [r.to_dict() for r in genes(model)]
            except Exception as exc:  # noqa: BLE001 - a scene that does not build is a census result
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["trace"] = traceback.format_exc(limit=3)
            entry["seconds"] = round(time.time() - t0, 1)
            print(f"{label} {mode} {entry['seconds']} s{' ERROR ' + entry['error'] if 'error' in entry else ''}", flush=True)
            result[f"{label}:{mode}"] = entry
    return result


TAN = re.compile(r"tan=(-?[0-9.]+)")
T30, T45 = 0.577, 1.0  # |tan| of 30 deg and 45 deg


def _tan(note: str) -> float:
    m = TAN.search(note)
    return abs(float(m.group(1))) if m else 0.0


def combinations(recs: list[dict]) -> collections.Counter:
    """Instances of the gene pairs behind past failures (docs/GENOME.md, C1-C18) in one model's records."""
    by = collections.defaultdict(list)
    for r in recs:
        by[r["gene"]].append(r)
    st_tan = collections.defaultdict(float)
    for r in by["support_skew_excess"]:
        st_tan[r["elements"][0]] = max(st_tan[r["elements"][0]], _tan(r["note"]))
    road_tan = collections.defaultdict(float)
    for r in by["deck_length_m"]:
        road_tan[r["elements"][1]] = max(road_tan[r["elements"][1]], st_tan[r["elements"][0]])
    def per(gene, key=0):
        return {r["elements"][key]: r["value"] for r in by[gene]}
    taper, radius, slope, length = per("deck_taper_rate"), per("deck_min_radius_m"), per("deck_cross_slope"), per("deck_length_m")
    out = collections.Counter()
    out["C1 support skew beyond the D-118 held bound (D-171)"] = sum(r["value"] > 0 for r in by["support_skew_excess"])
    out["C2 skew>=45 deck end within 30 m of an open road end (D-167/D-171)"] = sum(_tan(r["note"]) >= T45 and "open" in r["note"] and r["value"] < 30 for r in by["deck_end_to_road_end_m"])
    out["C3 skew>=30 deck end or abutment within 0.6 m of a lower pavement (D-166/D-170)"] = sum(_tan(r["note"]) >= T30 and r["value"] < 0.6 for r in by["deck_end_to_crossed_pavement_m"] + by["abutment_to_crossed_pavement_m"])
    out["C4 skew>=30 deck with taper > 1:15"] = sum(st_tan[s] >= T30 and v > 1 / 15 for s, v in taper.items())
    out["C5 skew>=30 deck with radius < 100 m"] = sum(st_tan[s] >= T30 and v < 100 for s, v in radius.items())
    out["C6 skew>=30 deck with cross slope > 6%"] = sum(st_tan[s] >= T30 and v > 0.06 for s, v in slope.items())
    out["C7 skew>=30 deck end within 5 m of a junction area (D-073/D-173)"] = sum(_tan_end(r, by) >= T30 and r["value"] < 5 for r in by["deck_end_to_junction_m"])
    out["C8 junction intervals on one road under 10 m apart or overlapping (D-172)"] = sum(r["value"] < 10 for r in by["junction_spacing_m"])
    out["C9 unlinked one-way pavements overlapping (gap < 0, D-165)"] = sum(r["value"] < 0 for r in by["parallel_oneway_gap_m"])
    out["C10 twins > 1 m apart in height and < 20 m apart"] = sum(1 for r in by["twin_dz_m"] if r["value"] > 1 and any(t["elements"] == r["elements"] and t["value"] < 20 for t in by["twin_separation_m"]))
    out["C11 skew>=30 structure with a pier under 1 m above ground (D-169)"] = sum(st_tan[r["elements"][0]] >= T30 and r["value"] < 1 for r in by["pier_ground_gap_m"])
    out["C12 fill gentler than 1:6 on a road carrying a skew>=30 deck (D-156)"] = sum(r["value"] > 6 and road_tan[r["elements"][1]] >= T30 for r in by["side_slope_ratio"])
    out["C13 crossing skew > 45 deg at a point with 3+ levels"] = sum(r["value"] > 45 and any(l["elements"] == r["elements"] and l["value"] >= 3 for l in by["levels_at_point"]) for r in by["crossing_skew_deg"])
    out["C14 deck over 300 m with radius < 200 m"] = sum(length[s] > 300 and radius.get(s, 1e9) < 200 for s in length)
    out["C15 crossing skew > 60 deg (D-106 cap)"] = sum(r["value"] > 60 for r in by["crossing_skew_deg"])
    out["C16 ramp on the 20 m curvature cap (D-064)"] = sum(r["value"] <= 20.5 for r in by["ramp_min_radius_m"])
    out["C17 skew>=30 deck with relief > 5 m under it"] = sum(st_tan[r["elements"][0]] >= T30 and r["value"] > 5 for r in by["relief_under_structure_m"])
    out["C18 vertical clearance below 4.27 m"] = sum(r["value"] < 4.267 for r in by["vertical_clearance_m"])
    return out


def _tan_end(r: dict, by: dict) -> float:
    for e in by["deck_end_to_road_end_m"]:
        if e["elements"][0] == r["elements"][0] and e["note"].split()[0] == r["note"].split()[0]:
            return _tan(e["note"])
    return 0.0


def _fmt(v: float | None) -> str:
    if v is None:
        return ""
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.3g}" if abs(v) < 1 else f"{v:.2f}"


def summary(doc: dict) -> str:
    lines = [
        "# Road genome census",
        "",
        "Generated by `scripts/genome_census.py`. Real = real-site models; truth / built = synthetic catalogue scenes",
        "(truth models at defaults and `PARAM_RANGES` extremes; pipeline-built models at defaults and all-low / all-high corners).",
        "",
        "| gene | unit | bound | real n | real min (site) | real median | real max (site) | truth min–max | built min–max | real outside bound |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, gene in GENES.items():
        real, truth, built = [], [], []
        for label, entry in doc["models"].items():
            for r in entry.get("records", []):
                if r["gene"] != name:
                    continue
                item = (r["value"], label.split(":")[0])
                {"site": real, "scene-truth": truth, "scene-built": built}[entry["kind"]].append(item)
        bound = f"[{_fmt(gene.low)}, {_fmt(gene.high)}]"
        row = [name, gene.unit, bound, str(len(real))]
        if real:
            vals = np.array([v for v, _ in real])
            lo, hi = min(real), max(real)
            row += [f"{_fmt(lo[0])} ({lo[1]})", _fmt(float(np.median(vals))), f"{_fmt(hi[0])} ({hi[1]})"]
        else:
            row += ["", "", ""]
        for group in (truth, built):
            row.append(f"{_fmt(min(group)[0])} – {_fmt(max(group)[0])}" if group else "none")
        out_n = sum(1 for v, _ in real if (gene.low is not None and v < gene.low) or (gene.high is not None and v > gene.high))
        row.append(str(out_n))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Gene pairs behind past failures (instances, models)", "", "| combination | real | truth | built |", "|---|---|---|---|"]
    table: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    names: list[str] = []
    for entry in doc["models"].values():
        if "records" not in entry:
            continue
        for name, n in combinations(entry["records"]).items():
            if name not in names:
                names.append(name)
            if n:
                cell = table[name][entry["kind"]]
                cell[0] += n
                cell[1] += 1
    for name in names:
        lines.append(f"| {name} | " + " | ".join(f"{table[name][k][0]} ({table[name][k][1]})" for k in ("site", "scene-truth", "scene-built")) + " |")
    errors = [(label, e["error"]) for label, e in doc["models"].items() if "error" in e]
    if errors:
        lines += ["", "## Models that did not build", ""] + [f"- `{label}`: {err}" for label, err in errors]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], help="LABEL=PATH of a real site's model.json")
    ap.add_argument("--unit", action="append", default=[], type=Path, help="unit config to build model-only")
    ap.add_argument("--scenes", action="append", default=[], choices=["truth", "built"])
    ap.add_argument("--scene", action="append", default=None, help="limit scenes to these names")
    ap.add_argument("--merge", action="store_true", help="add to an existing <out>/genome.json instead of replacing it")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "genome.json"
    doc = json.loads(target.read_text()) if args.merge and target.exists() else {"models": {}}
    doc["genes"] = {name: {k: v for k, v in vars(g).items()} for name, g in GENES.items()}
    models = [tuple(spec.split("=", 1)) for spec in args.model]
    for unit in args.unit:
        models.append(site_model(unit, args.out))
    for label, path in models:
        t0 = time.time()
        records = [r.to_dict() for r in genes(loads(Path(path).read_text()))]
        doc["models"][f"{label}:site"] = {"kind": "site", "records": records}
        print(f"{label} site {len(records)} records {time.time() - t0:.1f} s", flush=True)
    for mode in args.scenes:
        doc["models"].update(scene_records(mode, args.out, args.scene))
    doc["models"] = dict(sorted(doc["models"].items()))
    target.write_text(json.dumps(doc, indent=1, sort_keys=True))
    (args.out / "genome.md").write_text(summary(doc))
    print(f"wrote {target} and {args.out / 'genome.md'}")


if __name__ == "__main__":
    main()
