# Clothes: issues found and their fixes

This file tracks the problems found in how downloaded garments are fitted and rigged. Each problem is fixed one at a time, and the result is checked with a build after each fix.

**Goal:** the avatar is a Unity game character that moves, fights and sits. Outfits are mixed and matched in the game. Any garment added later must pass through one automatic intake with no hand fixes. A garment that fails the checks is turned away with a reason.

## How the problems were found (2026-11-25)

**What was measured:** all 10 downloaded garments, refitted with `fit_garment.py` using their recorded settings. Every stage was saved and measured:
- **stretch:** each edge's length against the download, as the p95 of the change;
- **folds:** the share of edges whose bend changed by more than 30° from the download;
- **poke-through:** our body showing through the cloth;
- **cloth with thickness:** an inner shell facing the other way within 6 mm;
- **a motion test:** the shipped asset skinned the way the app does it (`mhclo_weights`) and posed arms up, punching, arms forward, sitting, kicking and twisting.

**What it showed:** the downloads are clean. The damage comes from our fitting and rigging steps. The binding (MHCLO) rebuilds the fit exactly, so it is not a cause.

## Issues

Status values: **open**, **fixing**, **fixed** (with the build that checked it).

| # | Issue | Evidence | Fix step | Status |
|---|---|---|---|---|
| 1 | Our body pokes through every download once it is placed. Uniform scale by height and a fit that tolerates cloth inside the body. | 12–28% of each garment's cloth inside our body; p90 depth 17–40 mm (all 10) | 3 | open |
| 2 | The off-skin push moves each point on its own, along its nearest skin normal. Nothing keeps the cloth's size. | Worst stage on 8 of 10. Hooded jacket armhole stretch p95 62% → 386%; points moved 45 mm (median), up to 10 cm | 3 | open |
| 3 | The armhole pull lays the armhole onto the skin and squashes its folds. | Folds over 30° go from 11–27% to 34–50% of the armhole on every sleeved top | 3 | open |
| 4 | Sleeve widening, ring by ring, tears sleeves. | Rock jacket sleeves stretch 673% (p95); overcoat armhole +39% stretch | 3 | open |
| 5 | Unposing from a far-off arm angle stretches the armpits. | Suit (arms 81°): armhole stretch +324% at the unposing step; leather jacket torso stretch 21% there | 3 | open |
| 6 | Downloads with cloth thickness (an inner shell) fight their outer layer. | Inner shell likely on overcoat 85%, rock jacket 50%, lace-up 50%, leather 30%, crop top 31%, hooded jacket 20%. The skirt's 54% is partly pleats | 2 | **fixed at intake** (2026-11-25): only the overcoat has a real lining (41%); the rest were trim or a lapel's underside. The fit uses the outer surface from step 3 |
| 7 | Mesh size is not controlled. | Rock jacket subdivided to 75k triangles at 2 mm edges; suit edges 27 mm | 3 (the spacing needs the fitted scale) | open |
| 8 | Cleanup scripts and per-garment settings hide damage instead of fixing it. | `tighten.py`, `drop_spikes.py`, `drop_inner_hem.py`, hand edits; recipe flags `FIT_UP`, `--arms`, `--scale`, `FIT_NOSEG`, `FIT_TORSO_BIND`, `relax_underarms: false` | 9 | open |
| 9 | The Blender cloth drape used the broken fit as its rest shape, so it kept the damage. | `drape.py` sets no rest shape; drapes were rejected or no better on 8 of 13 runs | 3 | open |
| 10 | Clothes take the skin weights of the nearest body triangle. Coat and skirt hems follow one leg, and cloth stretches far more than the skin under it. | Arms up: suit 21% vs skin 4%, overcoat 54% vs 22%, leather 57% vs 27%. Sitting: skirt 56%, with 10% of the skin through the cloth. Coat and skirt shred when kicking or sitting | 4 | open |
| 11 | The body's own rig: plain linear skinning collapses the shoulders and stretches the skin. | Skin stretch p95 with arms up: 20–48% | 5 | open |
| 12 | Skin shows through the cloth in motion. | Skirt sitting 10%, kimono sitting 4%, leather jacket kicking or sitting 2.5% | 6 | open |
| 13 | Layers are fitted alone, so a shirt and a jacket never see each other. | The undershirt under the hooded jacket showed through and was removed | 7 | open |
| 14 | Garment folders hold stale bindings (an old drape, a high-waist jeans variant). | `two_piece_suit_draped.mhclo`, `hoodie_and_jeans_m_jeans_high.mhclo` | 2 | **fixed** (2026-11-25): moved to `_unused/`; intake writes a fresh folder per garment |

## Fix steps, in order

Each step ends with a build and the checks below. Its issues move to **fixed** only if the numbers pass.

1. **Garment check tool** (`garment_check.py`). Repeats the measurements above for any garment and any build, and gives a pass or fail. Every later step is judged by it. Its thresholds are set in the next section.
2. **Download cleanup at intake:**
   - weld the texture seams;
   - find and remove inner shells;
   - remesh the simulation mesh to an even spacing of about 1 cm, while the render mesh keeps its own detail;
   - reject broken meshes;
   - one garment folder holds only what is used.
3. **Simulation fit in the A-pose:**
   - pose our body to the garment's own arm angle;
   - shrink the body until nothing pokes through;
   - grow it back over the frames while Blender cloth runs with the download as its rest shape;
   - move the body to the A-pose, still simulating;
   - bind the settled garment.

   This replaces the push, the pull, the widening and the unposing. It runs for each person at build time too (1–3 minutes).
4. **Weights:** skin weights carried from the body and smoothed across the cloth, so a hem between the legs takes both legs and the hips. Loose parts (coat tails, skirts, hoods, strings) are found automatically and marked for Unity cloth or spring bones.
5. **Body rig for motion:** better shoulder, elbow and hip deformation (twist bones or corrective shapes), checked by the skin's own stretch in the motion test.
6. **Skin removed under cloth:** each garment carries a mask of the skin it covers, and the game combines the masks of what is worn.
7. **Layer slots:** base, mid and outer. Outer layers are fitted over an envelope of the thickest inner layer, so any top works with any jacket, and covered inner cloth is masked.
8. **Unity export:** one shared skeleton mapped to Humanoid, swappable garment meshes, physics marks on loose parts.
9. **Retire the patches:** remove the cleanup scripts, recipe flags and per-item opt-outs that the steps above make unneeded.

## The checks (thresholds, set in step 1)

| Check | Pass |
|---|---|
| Stretch against the download, after fitting (p95) | under 10% |
| Folds bent over 30° more than the download | under 3% of edges |
| Our body through the cloth at rest (over 2 mm) | under 0.5% of the cloth |
| Motion: cloth stretch p95 against the skin under it | no more than skin + 10 points, in every pose |
| Motion: skin through cloth, before skin removal | under 1% |
| Motion: skin visible through cloth, after skin removal (step 6) | 0 |
| Body shapes tested | thin, heavy, tall, male, female |
| Regression set | the 10 current garments; a pipeline change must not make any of them worse |

## Log

| Date | Step | Build | Result |
|---|---|---|---|
| 2026-11-25 | Diagnosis | refit of all 10 garments | Issues 1–14 found; renders in `reports/clothes-all-issues.png` (local) |
| 2026-11-25 | 2: `garment_intake.py` | intake of all 10 downloads, with a render of each class (`reports/clothes-fix2-intake.png`, local) | **Done.**
- All 10 accepted; under 0.2% of edges shared by three or more triangles.
- The texture seams are joined: 94–6,936 split points per garment.
- **Inner shell:** a real full lining only on the overcoat (41%). Under 7% elsewhere: lapel undersides, drawstrings, the skirt chain.
- **Trim:** small and short or thin pieces (studs, buttons, rings, buckles) are carried along, not simulated: 60% of the rock jacket's points (177 pieces), 43% of the skirt's. Pleat panels stay cloth.
- An open underskirt under the skirt's pleats was checked: it is cloth, not a mannequin.
- The build does not use the intake yet (step 3 wires it in), so no rebuild was needed. |
| 2026-11-25 | 1: `garment_check.py` | baseline check of all 12 pieces; male build (p08) | **Done.** All 12 pieces fail, as expected (`reports/clothes-baseline.json`, local). Rest stretch p95: 26–86%. Motion: cloth stretch up to 34 points over the skin; skin through cloth up to 17% (skirt sitting). The build still runs (368 s, run alongside another job). Stretch against the download is skipped for subdivided or hem-cut fits (rock jacket, crop tops, skirt); step 2's rest mesh covers them. |
