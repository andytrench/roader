# Road genome census

A census of the geometric features ("genes") the pipeline has been run on, so that
failures can be predicted from untested values and combinations instead of found site
by site. This is read-only analysis: no rule, threshold or pipeline behaviour changes
here. Requirement and decision ids refer to [ROADWAY_MODEL_SPEC.md](../ROADWAY_MODEL_SPEC.md)
and [DECISIONS.md](../DECISIONS.md).

- Code: `src/roader/validate/genome.py`, a pure function `genes(model)` returning one record
  per gene instance (gene, element ids, value, plan location in the unit frame, note).
- Census: `scripts/genome_census.py` writes `genome.json` (every record) and `genome.md`
  (summary table) for a list of models.
- Tests: `tests/validate/test_genome.py`, on small synthetic models built with
  `tests/pipeline/scenes.py`.

## How the census was run

```
python scripts/genome_census.py --out data/genome \
    --model <site>=<built model.json> ...          # real sites: an existing model.json
    --unit configs/units/<site>.toml               # or a model-only build (run_pipeline, no solids)
    --scenes truth --scenes built                  # synthetic catalogue
```

- **Real sites (11).** Every site in `tests/sites.yaml` with pinned inputs. Ten models were
  reused from earlier `roader build` outputs, built by other lanes between 2026-11-24 18:17
  and 2026-11-25 02:00 (published or held; the native model is the same either way). Dallas
  had no saved model and was built model-only (`run_pipeline`, about 51 min) from `main`
  at e3f8ead. Models built on other lane branches can differ slightly from `main`.
- **Synthetic truth.** The truth model of each of the 13 catalogue scenes, at its defaults,
  with each `PARAM_RANGES` parameter at its low and at its high end, and with all
  parameters low and all high: 94 variants, 91 constructed. Truth models carry square
  supports, no links, no junction areas, no side slopes and no terrain, so genes read from
  those are absent ("not present") or trivial in the truth columns.
- **Synthetic built.** Each scene's points and vectors through `run_pipeline` (D-018 holdout,
  no solids) at its defaults and at the all-low and all-high corners: 39 variants, 37 built.
  Built models are what the pipeline produced from the scene, so they show what the scenes
  actually exercise downstream.
- **Unbuildable fuzz corners.** `directional` at `radius` 200 m (its `PARAM_RANGES` low) and at
  both corners raises in the scene builder itself ("peak 115.0 not reachable in 483 m at grade
  0.075"; "start station -9.7 off its parent"). Part of the fuzz range for that scene never
  reaches the pipeline.

## Gene list

Bounds are the range a value of that gene should take on in-scope roads (spec section 1, US
limited-access highways). Rule rows are from `src/roader/rules/data/*.toml`; rows marked
placeholder there are unverified. "Assumption" means no spec, rule or decision gives the
number.

| # | Gene | Unit | Definition | Read from | Bound | Bound source |
|---|---|---|---|---|---|---|
| 1 | `crossing_skew_deg` | deg | Angle between the two alignments at a crossing, 0 = perpendicular. | Crossing.skew_rad | 0 to 60 | D-106 caps support skew at 60 deg (FR-ST-4); crossings may exceed it, their supports do not |
| 2 | `levels_at_point` | count | Distinct pavement levels (more than 2 m apart in height) with pavement within 10 m in plan of a crossing point. | Crossing.x/y; Road.alignment, cross_section widths, surface_z | 1 to 5 | Spec section 9 class: four- or five-level stack |
| 3 | `crossing_dz_m` | m | Upper minus lower pavement surface at a crossing. | Crossing.dz_m | 5 to 40 | assumption: low = 4.27 m urban Interstate clearance (spec section 8, confirmed) + about 0.7 m superstructure; high = five levels of about 8 m |
| 4 | `vertical_clearance_m` | m | Lower pavement surface to the upper deck soffit at a crossing. | Crossing.clearance_m, else Crossing.dz_m - DeckSpec.depth_m | 4.267 to – | Spec section 8 (confirmed): 14 ft urban Interstate; 16 ft rural (clearance.vertical.*); AC-P1 |
| 5 | `deck_length_m` | m | Structure length along the carried road, s_end - s_start. | Structure.s_start/s_end | 6.1 to 2000 | assumption: NBI bridge length over 20 ft; high: long urban viaduct class (spec section 9), FR-ST-6 review beyond |
| 6 | `deck_min_radius_m` | m | Smallest horizontal radius of the carried road's alignment over the deck (100 km = straight). | Road.alignment curvature over [s_start, s_end] | 40 to 100000 | curve.radius rule, motorway_link low 40 m (placeholder; covers cloverleaf loops) |
| 7 | `deck_taper_rate` | m/m | Largest |d width / ds| of either pavement edge over the deck. | CrossSection.width_left/right over the deck | 0 to 0.0666667 | D-104: design taper rate about 1:15; L3 'widths change only through tapers' |
| 8 | `deck_cross_slope` | m/m | Largest |cross slope| (banking) of the carried pavement over the deck. | CrossSection.slope_left/right over the deck | 0 to 0.08 | Spec section 8: banking up to about 6-8% (superelevation.rate high 0.08, placeholder) |
| 9 | `twin_separation_m` | m | Median centre-line spacing of an unlinked pair of one-way mainlines running alongside (within 40 m and 35 deg). | Road.kind, oneway, alignment; Link | 8 to 40 | D-100 / D-075 twin search reach 40 m; low: assumption, two one-lane carriageways at a barrier |
| 10 | `twin_dz_m` | m | Largest centre-line height difference of a twin mainline pair over their alongside stretch. | Road.profile of the pair | 0 to 10 | assumption (spec section 9 class: twin carriageways at different elevations, FR-XS-4); D-100 joins twins only under 1 m |
| 11 | `parallel_oneway_gap_m` | m | Least pavement-edge gap of an unlinked pair of one-way roads alongside (negative: the pavements overlap). | Road.alignment, CrossSection widths; Link | 0 to – | FR-SV-7 analytic profile: interiors never overlap (overlaps go to D-070 / D-165 splits) |
| 12 | `deck_end_to_road_end_m` | m | Distance along the carried road from a deck end to the nearer road end (note: open = no link continues that end). | Structure.s_start/s_end, Road.length, Link | 0 to – | D-167: under 1 m with no link the unit boundary cut the deck; D-118 squares the skew off inside RAMP_FACTOR |tan skew| umax |
| 13 | `deck_end_to_crossed_pavement_m` | m | Plan distance from a deck end line (at its support skew) to the pavement of a road at least 2 m below it (negative: penetration). | Structure ends, Support.skew_rad, DeckSpec overhangs; lower Road pavement | 0.6 to – | D-166: least lateral support clearance (clearance.lateral.support low 0.6 m, placeholder); FR-ST-3 |
| 14 | `abutment_to_crossed_pavement_m` | m | Plan distance from an abutment block (deck end into the span by its thickness) to a lower road's pavement (negative: penetration). | Support (abutment) thickness_m / cap_width_m, skew; lower Road pavement | 0.6 to – | D-170 (clearance.lateral.support low 0.6 m, placeholder); FR-ST-3 supports never in a travel lane |
| 15 | `side_slope_ratio` | h/v | Side-slope ratio: rendered fills, and measured cut / wall / gentle-fill ratios kept in the flags (D-041). | SideSlope.kind, ratio, prov.flags L4:measured_* | 2 to 6 | Spec section 8 earthwork 1:2 to 1:6 (slope.fill_h_per_v, placeholder); D-156 |
| 16 | `toe_distance_m` | m | Largest lateral run from pavement edge to embankment toe over a side slope: ratio x edge height above terrain. | SideSlope, Road.surface_z at the edge, TerrainPatch | 0 to 36 | assumption: 1:6 at the 6 m slope.max_height typical (placeholder); D-067 drops fills whose toe passes 0.7 R inside a curve |
| 17 | `relief_under_structure_m` | m | Terrain height range (max - min of grid nodes) inside the deck footprint. | TerrainPatch, deck plan outline | 0 to 15 | assumption (mountain class unassigned, spec section 9); slope.max_height high 15 m |
| 18 | `pier_ground_gap_m` | m | Pier cap underside (deck top - deck depth - cap depth) minus terrain at the pier. | Support (pier) station, cap_depth_m; DeckSpec.depth_m; TerrainPatch | 1 to – | D-169: under 1 m a pier is a wall pier on the ground |
| 19 | `junction_spacing_m` | m | Gap along a road between consecutive junction-area intervals on it (negative: the intervals overlap). | JunctionArea.seams/sections road_id, s | 0 to – | FR-SG-3: a planar partition cannot overlap itself; D-172 seam midway when they do |
| 20 | `deck_end_to_junction_m` | m | Plan distance from a deck end line to the nearest junction-area outline (0: touching or inside). | Structure ends; JunctionArea.outline | 0 to – | D-069 / D-073: an area may stand next to a deck, its seam on the skewed end row |
| 21 | `ramp_min_radius_m` | m | Smallest horizontal radius on a ramp or connector. | Road.kind/road_class, AlignElement.k0/k1 | 40 to 100000 | curve.radius rule, motorway_link low 40 m (placeholder) |
| 22 | `ramp_max_grade` | m/m | Largest |grade| on a ramp or connector. | Road.profile.grade | 0 to 0.08 | grade rule, motorway_link high 0.08 (placeholder) |
| 23 | `mainline_max_grade` | m/m | Largest |grade| on a mainline carriageway. | Road.profile.grade | 0 to 0.06 | Spec section 8: freeway grades mostly under 6% (grade rule, motorway) |
| 24 | `self_crossings` | count | Times a road's reference line crosses itself in plan. | Road.alignment | 0 to 0 | D-162: a chained road is split so no centre line crosses itself (a single OSM way is kept as is) |
| 25 | `support_skew_excess` | tan | |tan skew| of a support minus the D-118 road-end bound the sweep holds at its station (positive: more skew than the sweep can draw). | Support.skew_rad, station; Road.length; reach from widths, overhangs and fill toes | – to 0 | D-171: supports carry the skew the sweep can hold (D-118 term only; the D-161 toe limit is not modelled) |

Notes on the definitions:

- Skew is measured from perpendicular (0 = square crossing), as `Crossing.skew_rad`.
- A deck end line is drawn at the skew of its nearest support (D-025), across the pavement
  plus overhang; an abutment block runs from it into the span by `thickness_m`, else
  `cap_width_m` (D-026, D-034). A "lower road" is any other road whose centre-line surface
  near the deck end is at least 2 m below the deck end.
- `support_skew_excess` reproduces only the D-118 road-end bound
  (min(s, L − s) / (RAMP_FACTOR · umax), with umax = 1.25 × the road's widest reach over
  pavement, deck overhangs and fill toes, plus 1 m, as the solids compute it). The D-161 toe
  limit is not modelled, so this is a lower bound on how much skew the sweep would cut.
- `toe_distance_m` uses the measured ratio for slopes the solids do not render (cut, wall,
  gentle fill kept in the flags, D-041), so its tail is dominated by those. Over rendered
  fills only, the real-site range is 0.25–108 m (median 7.4 m, maximum at Bellevue).
- Ramp radii of exactly 20 m (and 15 m for street-class connectors) are the D-064 hard cap,
  2 / (rule least radius), not measured geometry.

## Real-site distribution next to the synthetic ranges

"Real outside bound" counts real-site instances beyond the gene's bound.

| Gene | Unit | Bound | Real n | Real min (site) | Real median | Real max (site) | Truth scenes min – max | Built scenes min – max | Real outside bound |
|---|---|---|---|---|---|---|---|---|---|
| `abutment_to_crossed_pavement_m` | m | 0.60 to – | 736 | -7.95 (Dallas) | 22.0 | 56.5 (Chandler) | 5.10 – 56.6 | 1.38 – 59.5 | 57 |
| `crossing_dz_m` | m | 5.00 to 40.0 | 486 | 0.001 (Dallas) | 8.47 | 35.1 (Dallas) | 4.92 – 23.9 | 0.089 – 23.8 | 29 |
| `crossing_skew_deg` | deg | 0.000 to 60.0 | 486 | 0.006 (New Orleans) | 15.7 | 85.0 (Dallas) | 0.000 – 69.3 | 0.000 – 69.0 | 58 |
| `deck_cross_slope` | m/m | 0.000 to 0.080 | 147 | 0.006 (Henderson) | 0.030 | 0.74 (Bellevue) | 0.020 – 0.020 | 0.019 – 0.21 | 16 |
| `deck_end_to_crossed_pavement_m` | m | 0.60 to – | 768 | -7.95 (Dallas) | 23.0 | 57.9 (Chandler) | 5.10 – 57.0 | 2.17 – 59.5 | 44 |
| `deck_end_to_junction_m` | m | 0.000 to – | 292 | 0.000 (Bellevue) | 32.9 | 1594 (Seattle) | not present | 0.000 – 221 | 0 |
| `deck_end_to_road_end_m` | m | 0.000 to – | 294 | 0.000 (Bellevue) | 221 | 1473 (Dallas) | 0.000 – 406 | 0.39 – 415 | 0 |
| `deck_length_m` | m | 6.10 to 2000 | 147 | 6.33 (Dallas) | 96.8 | 2296 (Dallas) | 11.5 – 693 | 23.1 – 688 | 1 |
| `deck_min_radius_m` | m | 40.0 to 100000 | 147 | 20.1 (Lorain) | 338 | 100000 (Seattle) | 60.0 – 100000 | 40.0 – 100000 | 13 |
| `deck_taper_rate` | m/m | 0.000 to 0.067 | 147 | 0.000 (Bellevue) | 0.031 | 0.98 (Lorain) | 0.000 – 0.23 | 0.000 – 0.20 | 43 |
| `junction_spacing_m` | m | 0.000 to – | 318 | -2.55 (Lorain) | 142 | 2686 (Dallas) | not present | 8.94 – 671 | 1 |
| `levels_at_point` | count | 1.00 to 5.00 | 486 | 1.00 (Dallas) | 2.00 | 4.00 (Dallas) | 2.00 – 4.00 | 1.00 – 4.00 | 0 |
| `mainline_max_grade` | m/m | 0.000 to 0.060 | 33 | 0.011 (Lorain) | 0.028 | 0.25 (Dallas) | 0.000 – 0.094 | 0.000 – 2.58 | 2 |
| `parallel_oneway_gap_m` | m | 0.000 to – | 417 | -16.7 (Dallas) | 5.45 | 35.0 (Dallas) | -9.39 – 27.4 | -11.7 – 27.4 | 123 |
| `pier_ground_gap_m` | m | 1.00 to – | 747 | 0.30 (Dallas) | 6.02 | 24.3 (Dallas) | not present | 0.30 – 19.4 | 91 |
| `ramp_max_grade` | m/m | 0.000 to 0.080 | 134 | 0.005 (Dallas) | 0.041 | 0.35 (Chandler) | 0.000 – 0.075 | 0.000 – 0.096 | 9 |
| `ramp_min_radius_m` | m | 40.0 to 100000 | 134 | 15.0 (Dallas) | 39.5 | 6289 (Bellevue) | 55.0 – 100000 | 30.7 – 100000 | 77 |
| `relief_under_structure_m` | m | 0.000 to 15.0 | 147 | 0.087 (Dallas) | 5.16 | 24.5 (Dallas) | not present | 0.029 – 5.06 | 12 |
| `self_crossings` | count | 0.000 to 0.000 | 241 | 0.000 (Bellevue) | 0.000 | 0.000 (Wright Co) | 0.000 – 0.000 | 0.000 – 0.000 | 0 |
| `side_slope_ratio` | h/v | 2.00 to 6.00 | 759 | 0.000 (Chandler) | 5.43 | 19.9 (Dallas) | not present | 0.000 – 19.9 | 482 |
| `support_skew_excess` | tan | – to 0.000 | 1033 | -43.1 (Dallas) | -4.81 | 5.34 (Dallas) | -26.4 – 0.000 | -7.84 – 0.74 | 58 |
| `toe_distance_m` | m | 0.000 to 36.0 | 754 | 0.058 (Dallas) | 7.24 | 444 (Dallas) | not present | 0.11 – 84.1 | 85 |
| `twin_dz_m` | m | 0.000 to 10.0 | 18 | 0.043 (Henderson) | 1.18 | 6.80 (Dallas) | 0.000 – 3.48 | 0.001 – 6.83 | 0 |
| `twin_separation_m` | m | 8.00 to 40.0 | 18 | 15.1 (New Orleans) | 23.1 | 35.3 (Dallas) | 12.0 – 18.0 | 12.2 – 18.3 | 0 |
| `vertical_clearance_m` | m | 4.27 to – | 470 | -10.4 (Dallas) | 5.91 | 24.9 (Dallas) | 3.62 – 22.6 | -1.41 – 19.3 | 118 |

## Coverage gaps

### Values reached by real sites but not by the synthetic scenes

Ordered by how far the real range lies outside what the scenes reach.

1. **Deck ends and abutments inside a lower pavement.** Real sites go down to −7.95 m
   (Dallas), with 44 deck ends and 57 abutments under the 0.6 m clearance at Dallas,
   Bellevue, Chandler, New Orleans, Columbus, Henderson and Lorain. No synthetic scene, truth
   or built, comes closer than 1.38 m.
2. **Support skew beyond what the sweep holds near a road end.** 58 real supports at 7 sites
   exceed the D-118 bound, by up to +5.34 in tan (Dallas), and by +1.45 at New Orleans and +1.08
   at Bellevue. Built scenes reach +0.74 only at the viaduct, twin-elevation and
   simple-overpass all-high corners (13 supports).
3. **Terrain relief under structures.** Real sites reach 24.5 m (Dallas) and 16.3 m (Bellevue),
   with 12 decks over 15 m and a median of 5.2 m. Built scenes stop at 5.06 m. Every scene has
   flat terrain, so the decks there never stand over sloping ground.
4. **Deck taper.** 43 real decks taper faster than 1:15, up to 0.98 m/m (Lorain), 0.88
   (Bellevue) and 0.55 (Woburn, I-93 NB where its median cap steps 2.8 m over 5 m). Synthetic
   scenes reach 0.23 (SPUI `deck_half` high), always on a square deck.
5. **Crossing skew above 60°.** 58 real crossings, up to 85° (Dallas 34, Chandler 15, New
   Orleans 7, Bellevue 2). Built scenes reach 69° only in `directional` and `stack`. Fuzz skew
   stops at 60° for three types (simple overpass, viaduct, twin elevations) and at 17–25° for the other six types that have a skew.
6. **Deck length.** Real decks reach 2296 m (Dallas) and 1996 m (New Orleans). The scenes stop
   at 693 m.
7. **Twin separation.** Real twins are 15–35 m apart (median 23 m); every scene uses
   `MEDIAN_HALF` = 9 m, so its twins are 12–18 m apart. The D-100 search reaches 40 m.
8. **Junction areas close together on one road.** Real sites have 25 junction pairs under 10 m
   apart along a shared road, one overlapping (−2.55 m at Lorain, the D-172 case). Built scenes
   have one such pair (8.94 m).
9. **Tight decks.** 13 real decks have a radius under 40 m, down to the 20 m cap (Lorain).
   Synthetic decks stop at 40 m.
10. **Banking on decks.** 16 real decks exceed 8% cross slope; the largest values (0.74 and
    0.11 at Bellevue, 0.35 ramp grade at Chandler) look like fit artefacts rather than design
    banking. Truth decks are all at a 2% crown; built ones reach 0.21.
11. **Ramps on the curvature cap.** 23 ramps at 8 sites sit on the D-064 cap (20 m, or 15 m at
    Dallas). No synthetic ramp does; the tightest synthetic loop is 55 m (truth) or 30.7 m
    (built).
12. **Vertical clearance and dz near zero.** 118 real crossings have clearance under 4.27 m
    and 29 have dz under 5 m, down to dz 0.001 m and clearance −10.4 m (Dallas), −6.4 m
    (Bellevue) and −2.0 m (New Orleans). These are recorded crossings between roads that are
    nearly level with each other. Built scenes reach −1.41 m.
13. **Open deck ends at a road end.** Real decks end 0 m from an unlinked road end (Bellevue,
    the D-167 case). The built scenes come no closer than 0.39 m.
14. **Low piers.** 91 real piers stand under 1 m above ground (Bellevue, New Orleans, Seattle,
    Chandler, Dallas); only 2 synthetic ones do (trumpet all-high).

Genes where the synthetic scenes cover the real range: `levels_at_point` (4 levels in the
stack all-high corner and at Dallas), `twin_dz_m` (6.8 m in both), `parallel_oneway_gap_m`
(overlaps to −11.7 m built against −16.7 m real), `deck_end_to_road_end_m`, and
`self_crossings` (zero everywhere). No synthetic input has a self-crossing ramp chain, so the
D-162 split is covered only by Lorain.

### Values allowed by the bounds but reached by neither

- Five levels at one point (the bound from the section 9 stack class). The maximum is 4.
- Twin separation 8–12 m and 36–40 m, and twin height difference 7–10 m.
- Crossing dz 36–40 m.
- Skewed decks (30° or more) on grades between 6.6% and the 8% ramp limit. The steepest
  real skewed decks are at 6.1–6.6% (Bellevue, Dallas); synthetic skewed decks sit on crest
  curves of the scene profiles.
- A self-crossing chain that survives the D-162 split (a single OSM way that crosses itself),
  which D-162 leaves as it is.
- A support at 50–60° skew whose deck ends at a *linked* road end (continued by a link, so
  D-167 does not apply) within the D-118 reach. Real near-end skewed decks are all on open
  (unit-boundary) ends.

## Gene pairs behind past failures

Each row pairs the genes whose co-occurrence triggered a DECISIONS row. Combinations C1–C18
are counted in the census (next section).

| Decision | Site | Genes that co-occurred | Census combination |
|---|---|---|---|
| D-161, D-156 | Chandler (×2), Wright Co, Bellevue | `crossing_skew_deg` 55–59° × `side_slope_ratio` gentler than 1:6 (toe nearly parallel to the skewed station lines) | C12 |
| D-171 | Wright Co | `support_skew_excess` > 0 × `deck_end_to_road_end_m` small at an open end × `abutment_to_crossed_pavement_m` < 0 (pier and abutment on Broadway Street) | C1, C2, C3 |
| D-166, D-170 | Columbus | `deck_end_to_crossed_pavement_m` < 0 and then `abutment_to_crossed_pavement_m` < 0 after the end moved (data end 19 m short) | C3 |
| D-162 | Lorain | `self_crossings` > 0 on a chained trumpet road, with `deck_end_to_road_end_m` reaching the extent clip | — |
| D-164 | Lorain | Continuation seam after the D-162 split × cross-slope change (`deck_cross_slope` / banking at the seam) | — |
| D-165 | Lorain | `parallel_oneway_gap_m` < 0 on an unlinked ramp pair 7–8 m apart (centre to centre) | C9 |
| D-172, D-173 | Lorain | `junction_spacing_m` < 0 × `deck_end_to_junction_m` ≈ 0 at a full-skew deck end squared off near a road end | C7, C8 |
| D-167 | Bellevue | `deck_end_to_road_end_m` ≈ 0 at an open end × support 6.5 m above a lower pavement | C2 |
| D-168 | Henderson | short decks (`deck_length_m` 14–36 m) crossing one lower road side by side, abutments under neighbouring decks (`abutment_to_crossed_pavement_m`) | C3 |
| D-169 | Seattle | `pier_ground_gap_m` 0.6–1.3 m (decks about 2 m above ground) | C11 |
| D-106, D-108, D-131 | Dallas | `crossing_skew_deg` 71–79° × `levels_at_point` 3–4 × long spans | C13, C15 |
| D-105, D-134 | Dallas, Bellevue | `parallel_oneway_gap_m` below −4 m (converging ramp and mainline decks) | C9 |
| D-141, D-098 | New Orleans, Woburn | twin `parallel_oneway_gap_m` < 0 on decks (twin overlap) | C9 |
| D-148 | Woburn | skew 55° × `deck_min_radius_m` 40 m (UV stretch on a curved skewed deck) | C5 |
| D-122 | Woburn | `deck_taper_rate` (D-100 taper) × skew 33° at a deck end | C4 |
| D-118 | trumpet, stack, directional, parclo scenes | skew > 0 × `deck_end_to_road_end_m` ≈ 0 (deck end on a ramp start) | C2 |

## Combinations: real against synthetic

Instances (models) per combination. Skew thresholds use the largest |tan| of a structure's
supports (30° = 0.577, 45° = 1.0). Truth models have square supports, so skew combinations
read 0 there by construction. Truth also has no links, so C9 counts overlapping legs that
the built model links (use the built column).

| Combination | Real | Truth | Built | Real instances by site |
|---|---|---|---|---|
| C1 support skew beyond the D-118 held bound (D-171) | 58 (7) | 0 (0) | 13 (3) | Dallas 25, Henderson 9, Chandler 8, Bellevue 7, Wright Co 5, New Orleans 3, Lorain 1 |
| C2 skew>=45 deck end within 30 m of an open road end (D-167/D-171) | 2 (2) | 0 (0) | 0 (0) | Bellevue 1, New Orleans 1 |
| C3 skew>=30 deck end or abutment within 0.6 m of a lower pavement (D-166/D-170) | 21 (4) | 0 (0) | 0 (0) | Dallas 10, Bellevue 4, Chandler 4, New Orleans 3 |
| C4 skew>=30 deck with taper > 1:15 | 10 (4) | 0 (0) | 0 (0) | Dallas 5, Chandler 2, Woburn 2, Bellevue 1 |
| C5 skew>=30 deck with radius < 100 m | 10 (4) | 0 (0) | 1 (1) | Bellevue 3, Dallas 3, Chandler 2, New Orleans 2 |
| C6 skew>=30 deck with cross slope > 6% | 12 (4) | 0 (0) | 0 (0) | Chandler 6, Bellevue 3, Dallas 2, New Orleans 1 |
| C7 skew>=30 deck end within 5 m of a junction area (D-073/D-173) | 9 (4) | 0 (0) | 0 (0) | Bellevue 5, Dallas 2, New Orleans 1, Woburn 1 |
| C8 junction intervals on one road under 10 m apart or overlapping (D-172) | 25 (5) | 0 (0) | 1 (1) | New Orleans 10, Bellevue 9, Dallas 3, Chandler 2, Lorain 1 |
| C9 unlinked one-way pavements overlapping (gap < 0, D-165) | 123 (8) | 213 (51) | 20 (8) | Dallas 71, Chandler 22, Bellevue 11, New Orleans 11, Lorain 3, Woburn 3, Henderson 1, Wright Co 1 |
| C10 twins > 1 m apart in height and < 20 m apart | 4 (2) | 7 (7) | 4 (4) | Dallas 3, Bellevue 1 |
| C11 skew>=30 structure with a pier under 1 m above ground (D-169) | 20 (4) | 0 (0) | 0 (0) | Bellevue 11, New Orleans 6, Chandler 2, Dallas 1 |
| C12 fill gentler than 1:6 on a road carrying a skew>=30 deck (D-156) | 80 (7) | 0 (0) | 1 (1) | Bellevue 34, Chandler 16, Dallas 16, Wright Co 11, New Orleans 1, West Boylston 1, Woburn 1 |
| C13 crossing skew > 45 deg at a point with 3+ levels | 27 (2) | 4 (2) | 2 (1) | Dallas 21, Chandler 6 |
| C14 deck over 300 m with radius < 200 m | 14 (3) | 3 (3) | 4 (3) | Dallas 9, Bellevue 3, Chandler 2 |
| C15 crossing skew > 60 deg (D-106 cap) | 58 (4) | 22 (7) | 15 (6) | Dallas 34, Chandler 15, New Orleans 7, Bellevue 2 |
| C16 ramp on the 20 m curvature cap (D-064) | 23 (8) | 0 (0) | 0 (0) | Bellevue 7, Dallas 7, Chandler 2, Henderson 2, Lorain 2, Columbus 1, New Orleans 1, Wright Co 1 |
| C17 skew>=30 deck with relief > 5 m under it | 24 (6) | 0 (0) | 0 (0) | Bellevue 10, Chandler 7, Dallas 3, New Orleans 2, Woburn 1, Wright Co 1 |
| C18 vertical clearance below 4.27 m | 118 (7) | 11 (9) | 18 (12) | Dallas 80, Bellevue 14, Woburn 8, Chandler 7, Columbus 4, New Orleans 3, Seattle 2 |

## Untested combinations most likely to break next

Ranked by real-site instances that no synthetic scene reproduces, weighted toward pairs that
match the pattern of past failures: a skewed station field meeting a second constraint near
the same rows (D-118, D-156, D-161, D-171, D-173), or two bodies claiming the same plan area
(D-165, D-166, D-170, D-172). These are risks, not observed failures, except item 1.

1. **Layer capture under a 60° deck (observed in a fuzz corner).** At the `simple_overpass`
   all-high corner (skew 60°, rise 9.5 m), the built model lifts I-99 westbound 6.9 m onto
   the street deck over 26 m (grade 3.27 for 2 m, giving `mainline_max_grade` 2.58). The
   fuzz range already reaches this corner. At 60° the deck covers about twice the freeway
   length that a square deck covers, so the freeway is tracked onto the deck surface. Dallas
   (85°) and Chandler (73°) have the skews and long under-deck stretches where the same
   capture could occur on a real site. Dallas' one mainline at 0.248 grade is worth checking
   for it.
2. **Skewed deck end or abutment inside a lower pavement (C3).** 21 real instances at 4 sites
   (Dallas 10), none synthetic. D-166 and D-170 move ends clear along the support lines;
   D-171 then caps the skew, which moves the end line again. No scene tests the two
   together.
3. **Support skew beyond the held bound (C1).** 58 real supports at 7 sites; synthetic only up
   to +0.74 at three all-high corners. Where the excess is large (Dallas +5.3, New Orleans
   +1.45, Bellevue +1.08), the supports and the sweep disagree by tens of degrees. This is
   the Wright Co D-171 pattern.
4. **Gentle fills on roads carrying skewed decks (C12).** 80 real instances at 7 sites (Bellevue
   34), 1 built. This is the D-156 / D-161 retry chain; every scene has flat terrain, so
   fills there are low and the toe rarely runs parallel to the skewed lines.
5. **Skewed decks over relief (C17) and low piers on skewed structures (C11).** 24 and 20 real
   instances, none synthetic. Terrain cutting (D-132, FR-OC-3) and wall piers (D-169) have
   only been exercised on square or near-square decks, and on flat synthetic ground.
6. **Junction areas close together on one road (C8) and next to skewed deck ends (C7).** 25 and
   9 real instances (New Orleans, Bellevue), 1 and 0 synthetic. D-172 and D-173 were each
   fixed on a single Lorain case.
7. **Fast width tapers on skewed decks (C4).** 10 real (Dallas 5), none synthetic; real deck
   tapers reach 0.98 m/m against the 1:15 bound. D-122 refined skewed lines at width kinks
   for one Woburn case.
8. **Banked (C6) or tight (C5) skewed decks.** 12 and 10 real, 0 and 1 synthetic. Real deck
   cross slopes reach 0.74, which suggests fitted, not designed, banking on some decks.
9. **Crossing skew above 60° at 3 or more levels (C13, C15).** 27 and 58 real (Dallas,
   Chandler). Synthetic coverage is 2 crossings in one built stack corner. The D-106 cap
   decides these supports.
10. **Long curved viaducts and wide twins.** Decks over 700 m (real 2.3 km) and twins 18–35 m
    apart have no synthetic counterpart. Instancing, chained-structure merging (FR-CR-3,
    D-060) and the D-100 median search to 40 m are tested only on the real sites.

## Requests to the integrator

None of the shared files (`DECISIONS.md`, `pyproject.toml`, `docs/THIRD_PARTY.md`,
`src/roader/cli.py`) were changed and no dependency was added. The census uses numpy,
scipy and shapely, which are already dependencies.
