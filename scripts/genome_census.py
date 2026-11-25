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
import json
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
