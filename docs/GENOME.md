# Road genome census

A census of the measurable geometric features ("genes") of built Roadway Infrastructure
Models, so that problems can be predicted from what the pipeline has and has not been
run on, instead of being found site by site. It is read-only analysis: nothing here
changes pipeline behaviour or proposes rule changes.

- Code: `roader.validate.genome.genes(model)` returns one record per gene instance
  (gene, element ids, value, plan location in the unit frame, note). `GENES` in the
  same module holds each gene's definition, unit, model fields read and bound.
- Runner: `scripts/genome_census.py` runs it over real-site models (`--model`, or
  `--unit` for a model-only build), and over the synthetic catalogue (`--scenes truth`,
  `--scenes built`), and writes `genome.json` and `genome.md`.
- Tests: `tests/validate/test_genome.py`, on scene truth models from
  `tests/pipeline/scenes.py`.

## How the census was run (2026-11-25)

- **Real sites: all 11 in `tests/sites.yaml`.** Ten models came from recent local
  builds by other lanes (saved `model.json`, from 2026-11-24 and 25, branches near main
  `e3f8ead`). Dallas had no saved model, so it was built model-only from `e3f8ead`
  (`run_pipeline` with the D-018 holdout, no solids or gates; 51 min).
  `run_pipeline` returns the complete model (structures, side slopes, junction areas,
  terrain), so a model-only run is enough for the census; the CLI only writes
  `model.json` as part of `export_model`, after solids. The site models are therefore
  not all from one commit: decisions implemented after a model was built (for example
  D-171) are not reflected in it.
- **Synthetic truth: 94 variants.** These are the truth models of all 13 scene types
  at their defaults, at each `PARAM_RANGES` parameter's low and high (with the others
  at their defaults), and at the all-low and all-high corners. Truth models have no
  links, side slopes, junction areas or terrain, and their supports are square, so
  only the plan, profile, cross-section and deck genes are meaningful on them.
- **Synthetic built: 37 variants.** Each scene's lidar and vectors were run through
  `run_pipeline` at the default, all-low and all-high corners (spacing 0.6, seed 7).
  These models carry every gene.
- **Three variants inside `PARAM_RANGES` cannot be constructed** by the scene builder:
  `directional` at `radius=200` and at the all-low corner ("peak 115.0 not reachable in
  483 m at grade 0.075"), and at the all-high corner ("start station -9.7 off its
  parent"). Fuzz seeds that draw a radius near 200 m fail before the pipeline runs.

## Genes and bounds

"Assumption" marks a bound with no spec, decision or rule-library source. Rule-library
rows marked placeholder in `src/roader/rules/data` are cited as such.

| gene | unit | definition | reads | bound | bound source |
|---|---|---|---|---|---|
| `crossing_skew_deg` | deg | Angle between the two alignments at a crossing, 0 = perpendicular | `Crossing.skew_rad` | 0–60 | D-106 caps support skew at 60° (FR-ST-4); crossings may exceed it, their supports do not |
| `levels_at_point` | count | Distinct pavement levels (over 2 m apart in height) with pavement within 10 m in plan of a crossing point | `Crossing.x/y`; road widths, `surface_z` | 1–5 | §9 class "four- or five-level stack" |
| `crossing_dz_m` | m | Upper minus lower pavement surface at a crossing | `Crossing.dz_m` | 5–40 | Assumption: low is the 4.27 m urban clearance (§8, confirmed) plus about 0.7 m of superstructure; high is five levels of about 8 m |
| `vertical_clearance_m` | m | Lower pavement to upper soffit at a crossing | `Crossing.clearance_m`, else `dz_m − DeckSpec.depth_m` | ≥ 4.267 | §8 confirmed Interstate minimum (14 ft urban, 16 ft rural); AC-P1 |
| `deck_length_m` | m | `s_end − s_start` | `Structure` | 6.1–2000 | Assumption: NBI bridge length over 20 ft; long-viaduct class (§9), FR-ST-6 review beyond |
| `deck_min_radius_m` | m | Smallest horizontal radius over the deck (100 km = straight) | alignment curvature on the deck | ≥ 40 | `curve.radius` motorway_link low (placeholder) |
| `deck_taper_rate` | m/m | Largest \|d width/ds\| of either edge over the deck | `width_left/right` | ≤ 1/15 | D-104 design taper about 1:15; L3 "widths change only through tapers" |
| `deck_cross_slope` | m/m | Largest \|cross slope\| over the deck | `slope_left/right` | ≤ 0.08 | §8 banking up to about 6–8% (`superelevation.rate`, placeholder) |
| `twin_separation_m` | m | Median centre spacing of an unlinked pair of one-way mainlines alongside (within 40 m and 35°) | `Road.kind`, `oneway`, alignment; `Link` | 8–40 | D-100 / D-075 twin reach 40 m; low: assumption |
| `twin_dz_m` | m | Largest centre height difference of that pair | profiles | 0–10 | Assumption (§9 class "twin carriageways at different elevations", FR-XS-4); D-100 joins twins only under 1 m |
| `parallel_oneway_gap_m` | m | Least pavement-edge gap of any unlinked one-way pair alongside (negative: overlap) | alignments, widths, `Link` | ≥ 0 | FR-SV-7 analytic profile; overlaps go to D-070 / D-165 splits |
| `deck_end_to_road_end_m` | m | Deck end to the nearer road end, noted open (no link) or continued | `Structure`, `Road.length`, `Link` | ≥ 0 | D-167 (under 1 m and open: cut by the unit boundary); D-118 squares skew off inside RAMP_FACTOR·\|tan skew\|·umax |
| `deck_end_to_crossed_pavement_m` | m | Deck end line, at its support skew, to the pavement of a road at least 2 m below it (negative: penetration) | ends, `Support.skew_rad`, overhangs; lower road | ≥ 0.6 | D-166 least lateral clearance (`clearance.lateral.support` low, placeholder); FR-ST-3 |
| `abutment_to_crossed_pavement_m` | m | Abutment block (from the deck end into the span by its thickness) to that pavement | `Support` thickness / cap width, skew | ≥ 0.6 | D-170; FR-ST-3 |
| `side_slope_ratio` | h/v | Rendered fill ratios, plus measured cut, wall and gentle-fill ratios kept in `L4:measured_*` flags | `SideSlope` | 2–6 | §8 earthwork 1:2 to 1:6 (`slope.fill_h_per_v`, placeholder); D-041, D-156 |
| `toe_distance_m` | m | Largest pavement-edge-to-toe run: ratio × edge height over terrain | `SideSlope`, `surface_z`, `TerrainPatch` | ≤ 36 | Assumption: 1:6 at the 6 m `slope.max_height` typical (placeholder); D-067 |
| `relief_under_structure_m` | m | Terrain range of grid nodes inside the deck footprint | `TerrainPatch`, deck outline | ≤ 15 | Assumption (mountain class unassigned); `slope.max_height` high |
| `pier_ground_gap_m` | m | Pier cap underside (deck top − deck depth − cap depth) minus terrain | pier `Support`, `DeckSpec`, terrain | ≥ 1 | D-169 (under 1 m: wall pier) |
| `junction_spacing_m` | m | Gap along a road between consecutive junction-area intervals on it (negative: overlap) | `JunctionArea.seams/sections` | ≥ 0 | FR-SG-3 (a planar partition cannot overlap); D-172 |
| `deck_end_to_junction_m` | m | Deck end line to the nearest junction-area outline | `JunctionArea.outline` | ≥ 0 | D-069 / D-073 (an area may stand next to a deck) |
| `ramp_min_radius_m` | m | Smallest radius on a ramp or connector | `AlignElement.k0/k1` | ≥ 40 | `curve.radius` motorway_link low (placeholder) |
| `ramp_max_grade` | m/m | Largest \|grade\| on a ramp or connector | `Profile.grade` | ≤ 0.08 | `grade` motorway_link high (placeholder) |
| `mainline_max_grade` | m/m | Largest \|grade\| on a mainline | `Profile.grade` | ≤ 0.06 | §8 "freeway grades mostly under 6%" (`grade` motorway) |
| `self_crossings` | count | Times a reference line crosses itself | alignment | 0 | D-162 |
| `support_skew_excess` | tan | \|tan skew\| of a support minus the D-118 road-end bound at its station: dist-to-end / (RAMP_FACTOR · (1.25 · reach + 1)), where reach covers pavement, deck overhang and fill toes. Positive: more skew than the sweep can draw | `Support`, `Road.length`, widths, overhangs, toes | ≤ 0 | D-171. Only the D-118 term is computed; the D-161 toe limit is not modelled |

## Distributions: real sites against synthetic ranges

Real columns pool all 11 sites; the site holding each extreme is named. "Truth" is the
94 truth variants, "built" the 37 pipeline-built corners. "Out" counts real records
outside the bound.

| gene | bound | real n | real min (site) | median | real max (site) | truth range | built range | out |
|---|---|---|---|---|---|---|---|---|
| crossing_skew_deg | 0–60 | 486 | 0.006 (New Orleans) | 15.7 | 85.0 (Dallas) | 0–69.3 | 0–69.0 | 58 |
| levels_at_point | 1–5 | 486 | 1 (Dallas) | 2 | 4 (Dallas) | 2–4 | 1–4 | 0 |
| crossing_dz_m | 5–40 | 486 | 0.001 (Dallas) | 8.47 | 35.1 (Dallas) | 4.92–23.9 | 0.089–23.8 | 29 |
| vertical_clearance_m | ≥ 4.27 | 470 | −10.4 (Dallas) | 5.91 | 24.9 (Dallas) | 3.62–22.6 | −1.41–19.3 | 118 |
| deck_length_m | 6.1–2000 | 147 | 6.33 (Dallas) | 96.8 | 2296 (Dallas) | 11.5–693 | 23.1–688 | 1 |
| deck_min_radius_m | ≥ 40 | 147 | 20.1 (Lorain) | 338 | straight (Seattle) | 60–straight | 40.0–straight | 13 |
| deck_taper_rate | ≤ 0.067 | 147 | 0 (Bellevue) | 0.031 | 0.982 (Lorain) | 0–0.225 | 0–0.198 | 43 |
| deck_cross_slope | ≤ 0.08 | 147 | 0.006 (Henderson) | 0.030 | 0.744 (Bellevue) | 0.02 only | 0.019–0.206 | 16 |
| twin_separation_m | 8–40 | 18 | 15.1 (New Orleans) | 23.1 | 35.3 (Dallas) | 12–18 | 12.2–18.3 | 0 |
| twin_dz_m | 0–10 | 18 | 0.04 (Henderson) | 1.18 | 6.80 (Dallas) | 0–3.48 | 0–6.83 | 0 |
| parallel_oneway_gap_m | ≥ 0 | 417 | −16.7 (Dallas) | 5.45 | 35.0 (Dallas) | −9.39–27.5 | −11.7–27.4 | 123 |
| deck_end_to_road_end_m | ≥ 0 | 294 | 0 (Bellevue) | 221 | 1473 (Dallas) | 0–406 | 0.39–415 | 0 |
| deck_end_to_crossed_pavement_m | ≥ 0.6 | 768 | −7.95 (Dallas) | 23.0 | 57.9 (Chandler) | 5.10–57.0 | 2.17–59.5 | 44 |
| abutment_to_crossed_pavement_m | ≥ 0.6 | 736 | −7.95 (Dallas) | 22.0 | 56.5 (Chandler) | 5.10–56.6 | 1.38–59.5 | 57 |
| side_slope_ratio | 2–6 | 759 | 0 (Chandler) | 5.43 | 19.9 (Dallas) | none | 0–19.9 | 482 |
| toe_distance_m | ≤ 36 | 754 | 0.06 (Dallas) | 7.24 | 444 (Dallas) | none | 0.11–84.1 | 85 |
| relief_under_structure_m | ≤ 15 | 147 | 0.09 (Dallas) | 5.16 | 24.5 (Dallas) | none | 0.03–5.06 | 12 |
| pier_ground_gap_m | ≥ 1 | 747 | 0.30 (Dallas) | 6.02 | 24.3 (Dallas) | none | 0.30–19.4 | 91 |
| junction_spacing_m | ≥ 0 | 318 | −2.55 (Lorain) | 142 | 2686 (Dallas) | none | 8.94–671 | 1 |
| deck_end_to_junction_m | ≥ 0 | 292 | 0 (Bellevue) | 32.9 | 1594 (Seattle) | none | 0–221 | 0 |
| ramp_min_radius_m | ≥ 40 | 134 | 15.0 (Dallas) | 39.5 | 6289 (Bellevue) | 55–straight | 30.7–straight | 77 |
| ramp_max_grade | ≤ 0.08 | 134 | 0.005 (Dallas) | 0.041 | 0.352 (Chandler) | 0–0.075 | 0–0.096 | 9 |
| mainline_max_grade | ≤ 0.06 | 33 | 0.011 (Lorain) | 0.028 | 0.248 (Dallas) | 0–0.094 | 0–2.58 | 2 |
| self_crossings | 0 | 241 | 0 | 0 | 0 | 0 | 0 | 0 |
| support_skew_excess | ≤ 0 | 1033 | −43.1 (Dallas) | −4.81 | 5.34 (Dallas) | −26.4–0 | −7.84–0.742 | 58 |

The values reflect the models as built, including their fitting errors. Examples are
`ramp_max_grade` 0.35 at Chandler, `mainline_max_grade` 0.25 at Dallas and
`vertical_clearance_m` of −10.4 m at Dallas. They are census values, not verified
geometry. The same applies to one synthetic corner: `simple_overpass` all-high
(skew 60°, rise 9.5 m) built a mainline with a 2.58 grade and a crossing with 0.09 m
height difference.

Real records outside a bound, by site (sites with none omitted):

| gene | Dallas | Bellevue | Chandler | New Orleans | Henderson | Lorain | Wright Co | Woburn | Columbus | Seattle | W. Boylston |
|---|---|---|---|---|---|---|---|---|---|---|---|
| crossing_skew_deg > 60 | 34 | 2 | 15 | 7 | | | | | | | |
| vertical_clearance_m < 4.27 | 80 | 14 | 7 | 3 | | | | 8 | 4 | 2 | |
| deck_taper_rate > 1/15 | 19 | 9 | 4 | 2 | 3 | 2 | 2 | 2 | | | |
| deck_cross_slope > 0.08 | 11 | 5 | | | | | | | | | |
| abutment_to_crossed_pavement_m < 0.6 | 39 | 2 | 3 | 6 | 4 | 2 | | | 1 | | |
| parallel_oneway_gap_m < 0 | 71 | 11 | 22 | 11 | 1 | 3 | 1 | 3 | | | |
| pier_ground_gap_m < 1 | 56 | 24 | 2 | 6 | | | | | | 3 | |
| support_skew_excess > 0 | 25 | 7 | 8 | 3 | 9 | 1 | 5 | | | | |
| side_slope_ratio outside 2–6 | 165 | 102 | 41 | 64 | 17 | 20 | 23 | 18 | 8 | 18 | 6 |
| ramp_min_radius_m < 40 | 26 | 21 | 5 | 6 | 5 | 3 | 2 | 5 | 3 | 1 | |

## Coverage gaps

### Reached by real sites, not by synthetic scenes

1. **Banking on decks.** Every truth road has a constant 2% crown. Built scenes reach
   0.206 only through a fit artefact (`trumpet` all-high). Real decks reach 0.744
   (Bellevue), and 16 are over 8%. No scene has superelevation or banking transitions.
2. **Terrain relief and low piers.** The built scenes' terrain is nearly flat: relief
   under structures is at most 5.1 m, against 24.5 m real (20 real structures over
   10 m). One built scene has a pier gap under 1 m; 33 real structures do (D-169).
3. **Crossing skew 69–85°.** The scenes stop at 69°, and the fuzz ranges stop at 20–25°
   for diamond, SPUI, parclo, cloverleaf and directional. 58 real crossings are over
   60°, 34 of them at Dallas.
4. **Curved decks.** Truth deck radii are at least 60 m, and every scene with a skewed
   deck has it on a straight road. 51 real structures have R < 150 m; one built scene
   combines R < 150 m with skew over 45° (`cd_braided` all-high).
5. **Wide and unequal twins.** Scene twins are 12–18 m apart; real twins are
   15–35 m. A twin height difference over 3.5 m exists only in the built
   `twin_different_elevations` corner.
6. **Long decks.** Scenes reach 693 m; New Orleans reaches 1996 m and Dallas 2296 m.
7. **Overlapping junction areas along a road (D-172).** No synthetic model has
   `junction_spacing_m` under 8.9 m. Lorain has −2.55 m.
8. **Tight ramps.** Truth ramps are at least 55 m in radius (the fuzz low for loops).
   Real ramp minima go down to 15 m (Dallas), and 77 real ramps are under 40 m.
9. **Gentle fills and long toes.** Truth models have no side slopes. Built scenes reach
   ratio 19.9 and an 84 m toe, while real toes reach 444 m (Dallas) and 85 toes are
   over 36 m.
10. **Deck taper above 1/15.** Real tapers reach 0.98 m/m (Lorain); scenes reach 0.22
    (`spui` widening). On the real sites the steep tapers come from twin median caps and
    taper boundaries (D-100, D-104), for example I-93 NB at Woburn, whose left width
    drops 2.8 m over 5 m on deck `st_0edf7b361de2`. No scene has a twin or taper
    boundary on a deck.

### Allowed by the bounds, reached by neither

- `levels_at_point` = 5. The bound comes from the §9 stack class; both real and
  synthetic stop at 4.
- `twin_dz_m` from 7 to 10 m, `twin_separation_m` from 35 to 40 m and under 12 m.
- `self_crossings` over 0. None remain on any model, so D-162's single self-crossing
  way, which is kept whole, is untested.
- `mainline_max_grade` from 6% up to the rule high.

## Gene pairs at past failures

From the DECISIONS rows that record a real or synthetic failure:

| genes combined | where | decision |
|---|---|---|
| crossing skew 55–59° × gentle fill / long toe | Chandler ×2, Wright Co, Bellevue | D-156, D-161 |
| support skew × deck end near a cut road end | Wright Co (I-94 EB) | D-171, D-118 |
| skewed deck end × road end (ramp start) | trumpet, stack, directional, parclo scenes | D-118 |
| self-crossing chain × unit-boundary clip | Lorain | D-162 |
| unlinked one-way gap 7–8 m × fitted width | Lorain | D-165 |
| deck end × crossed pavement × abutment thickness | Columbus (I-71 NB) | D-166, D-170 |
| open deck end (road end, no link) × lower pavement | Bellevue | D-167 |
| junction area × several decks over one road (SPUI) | Henderson | D-168 |
| low deck (pier gap under 1 m) | Seattle | D-169 |
| junction areas overlapping along a shared road × skewed deck end near a road end | Lorain | D-172, D-173 |
| twin overlap × deck (negative overhang, taper on deck) | Woburn, New Orleans | D-098, D-100, D-104, D-141 |
| parallel overlap over 4 m × decks (converging ramps) | Dallas, Bellevue | D-105, D-134 |
| crossing skew 71–79° | Dallas | D-106 |
| skew 55° × deck radius 40 m | ramp deck (UV stretch) | D-148 |
| clearance × deep rule deck over a stack | Dallas | D-131 |

## Co-occurrence on structures: real against built scenes

Each structure gets a risk condition when its genes cross the thresholds below. The
table counts structures with both conditions of a pair: 147 real structures, 49 in
built scenes. Truth models are left out because they have no supports, links or
terrain.

Conditions: skew ≥ 45° (largest support skew); open deck end within 30 m of its road
end; abutment under 0.6 m from a lower pavement; deck taper over 1/15; deck banking
over 8%; deck radius under 150 m; relief over 10 m; pier gap under 1 m; deck end
within 2 m of a junction area; support skew excess over 0.

| pair | real structures | real sites | built scenes |
|---|---|---|---|
| R < 150 × abutment < 0.6 | 19 | Bellevue, Chandler, Dallas, Henderson, New Orleans | 0 |
| R < 150 × skew excess > 0 | 18 | Bellevue, Chandler, Dallas, Henderson, Lorain, New Orleans | 0 |
| abutment < 0.6 × skew excess > 0 | 17 | Dallas, Henderson, New Orleans | 0 |
| R < 150 × pier gap < 1 | 16 | Bellevue, Chandler, Dallas, New Orleans | 1 (trumpet all-high) |
| abutment < 0.6 × open end ≤ 30 m | 16 | Dallas, New Orleans | 0 |
| R < 150 × taper > 1/15 | 15 | Bellevue, Chandler, Dallas, Henderson, Lorain | 2 (spui) |
| abutment < 0.6 × taper > 1/15 | 13 | Bellevue, Chandler, Dallas, New Orleans | 0 |
| skew ≥ 45 × skew excess > 0 | 13 | Bellevue, Chandler, Dallas, New Orleans, Wright Co | 4 (simple_overpass, twin, viaduct all-high) |
| R < 150 × open end ≤ 30 m | 13 | Bellevue, Dallas, New Orleans | 0 |
| R < 150 × banking > 8% | 12 | Bellevue, Dallas | 1 (trumpet all-high) |
| open end ≤ 30 m × skew excess > 0 | 12 | Bellevue, Dallas, New Orleans | 0 |
| relief > 10 × taper > 1/15 | 11 | Bellevue, Chandler, Dallas | 0 |
| junction ≤ 2 m × taper > 1/15 | 9 | Bellevue, Chandler, Dallas, Lorain, Woburn | 0 |
| pier gap < 1 × skew ≥ 45 | 8 | Bellevue, Chandler, Dallas, New Orleans | 0 |
| abutment < 0.6 × junction ≤ 2 m | 7 | Bellevue, Chandler, Dallas | 0 |
| banking > 8% × abutment < 0.6 | 8 | Bellevue, Dallas | 0 |

## Untested combinations most likely to break next

Ranked by how often the combination occurs on real structures, how many sites have
it, and whether its parts already appear in a past failure. None of these
combinations is in the synthetic catalogue.

1. **Curved deck with an abutment near a crossed pavement** (19 structures, 5 sites).
   D-166 and D-170 move the deck end along support lines. Every synthetic deck where
   they act is straight, so the moved end on a curve with R < 150 m is untested.
2. **Curved deck whose supports carry more skew than the road-end sweep holds**
   (18 structures, 6 sites). D-171 caps support skew from the sweep's lines, and those
   lines have been checked only on straight synthetic decks. The skew-excess numbers
   on older site models predate the D-171 implementation.
3. **Abutment near a lower pavement and an open deck end within 30 m of a cut road
   end** (16 structures, Dallas and New Orleans). This joins the D-167 and D-170
   cases. No scene has a deck cut by the unit boundary over another road.
4. **Steep deck tapers (twin median caps, taper boundaries) on curved, high-relief or
   junction-adjacent decks** (9–15 structures, up to 5 sites). The scenes have no
   tapers on decks except the SPUI widening.
5. **Banking over 8% on curved decks near crossed pavements** (8–12 structures,
   Bellevue and Dallas). No scene has superelevation, so banked deck ends, the soffit
   clearance at a banked edge and banked junction seams are untested.
6. **Crossing skew over 60° with a low pier gap or a curved deck** (8 structures,
   4 sites). The support cap at 60° (D-106) has been run only on straight scene
   roads.
7. **Junction areas overlapping along a shared road** (Lorain only). D-172 is
   exercised on one real site; no scene produces it.
8. **High relief (over 10 m) under decks with low piers** (9 structures, Bellevue and
   Dallas). D-169 wall piers on sloping ground are untested synthetically.
9. **`directional` at small radii and the `simple_overpass` 60° corner.** The first
   cannot be built inside its own fuzz range; the second builds a model with a 2.58
   mainline grade.
