"""Pass or fail one garment (its MHCLO pieces) against the clothes checks in CLOTHES-ISSUES.md.

    python garment_check.py PIECE.mhclo [PIECE.mhclo ...] [--gender male|female] [--rest REST.(obj|glb)]
                            [--bodies average,thin,heavy,tall] [--json OUT.json]
    python garment_check.py --set SET.json [--json OUT.json]      # [{"name", "mhclo": [...], "gender", "rest"?}, ...]

What it measures, on each body shape (rebuilt from the binding as the app does):
  rest     stretch (p95 of each edge's length change) and folds (share of edges bent > 30 degrees more)
           against the garment's rest shape: `--rest`, or `<piece>.rest.obj` beside the binding. A download
           (.glb) is matched to a piece by material vertex count. Without a rest shape these are skipped.
  through  our body through the cloth at rest, more than 2 mm, as a share of the cloth within 5 cm of it.
  layers   cloth with thickness: points with a point facing the other way within 6 mm.
  motion   the garment skinned the way the app exports it (mhclo_weights) in game poses: the cloth's
           stretch p95 against the skin's under it, and the share of cloth the skin pokes through.
Exit status 1 if any check fails.
"""
import argparse, json, pathlib, sys
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import catalogue, compose, garments, morph, rig

LIMITS = {"rest_stretch_p95": 10.0, "rest_folds_pct": 3.0, "through_pct": 0.5, "motion_excess": 10.0, "motion_through_pct": 1.0}
BODIES = {"average": {}, "thin": {"weight": 0.15}, "heavy": {"weight": 0.9}, "tall": {"height": morph.HEIGHTS["tall"]}}
POSES = {"arms_up": [("upperarm01.L", "z", 70), ("upperarm01.R", "z", -70)],
         "punch": [("upperarm01.R", "y", 90), ("upperarm01.L", "z", -60)],
         "arms_forward": [("upperarm01.L", "y", -90), ("upperarm01.R", "y", 90)],
         "sit": [("upperleg01.L", "x", -90), ("upperleg01.R", "x", -90), ("upperarm01.L", "z", -60), ("upperarm01.R", "z", 60)],
         "kick": [("upperleg01.R", "x", -75), ("upperarm01.L", "z", -60), ("upperarm01.R", "z", 60)],
         "twist": [("spine03", "y", 35), ("upperarm01.L", "z", -60), ("upperarm01.R", "z", 60)]}


def welded(V, F):
    """Faces over points joined by position (texture seams split a point into copies), and each point's copy."""
    _, wid = np.unique(np.round(V / 1e-4).astype(np.int64), axis=0, return_inverse=True); wid = wid.ravel()
    Fw = wid[F]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    first = np.zeros(wid.max() + 1, int); first[wid[::-1]] = np.arange(len(wid))[::-1]
    return Fw, first


def shape_change(rest, now, F):
    """Stretch p95 (%) and share of edges folded > 30 degrees more (%), `now` against `rest` (scale-free)."""
    Fw, first = welded(rest, F); R, N = rest[first], now[first]
    m = trimesh.Trimesh(R, Fw, process=False); E, fa = m.edges_unique, m.face_adjacency
    L0 = np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1); L = np.linalg.norm(N[E[:, 0]] - N[E[:, 1]], axis=1); ok = L0 > 1e-9
    s = np.median(L[ok] / L0[ok])
    def bend(Y):
        n = trimesh.Trimesh(Y, Fw, process=False).face_normals
        return np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1)))
    return float(np.percentile(np.abs(L[ok] / (s * L0[ok]) - 1), 95) * 100), float(np.mean(np.abs(bend(N) - bend(R)) > 30) * 100)


def double_layer(V, F):
    Fw, first = welded(V, F); m = trimesh.Trimesh(V[first], Fw, process=False); n = m.vertex_normals
    pairs = cKDTree(m.vertices).query_pairs(0.06, output_type="ndarray")
    return float(100 * len(np.unique(pairs[(n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1) < -0.5])) / len(m.vertices))


def rest_shape(path, count):
    """A rest mesh's vertices with `count` points: an OBJ as is, or a download's material of that size."""
    path = pathlib.Path(path)
    if path.suffix == ".obj":
        V = np.array([[float(t) for t in l.split()[1:4]] for l in open(path) if l.startswith("v ")])
        return V if len(V) == count else None
    scene = trimesh.load(path, force="scene", process=False); groups = {}
    for node in scene.graph.nodes_geometry:
        tf, g = scene.graph[node]; g = scene.geometry[g].copy(); g.apply_transform(tf)
        mat = getattr(g.visual, "material", None); groups.setdefault(getattr(mat, "name", "") or "", []).append(np.asarray(g.vertices))
    for parts in groups.values():
        V = np.vstack(parts)
        if len(V) == count: return V
    return None


def body(gender, shape):
    base, G = catalogue.load_base(); bf = G["body"]
    T, back = morph.t_pose_body(base, gender, **BODIES[shape])
    skel = rig.load_skeleton(T); joints, weights = rig.weight_table(skel, len(T))
    stand = compose.standing(T, bf, skel, joints, weights, back)
    return T, bf, skel, joints, weights, stand


def through(Y, B, bf, bi):
    """Share (%) of the cloth within 5 cm of the skin that the skin pokes through by more than 2 mm."""
    bn = np.asarray(trimesh.Trimesh(B, bf, process=False).vertex_normals)
    d, k = cKDTree(B[bi]).query(Y); k = bi[k]; over = ((Y - B[k]) * bn[k]).sum(1)
    near = d < 0.5
    return float(100 * np.mean(over[near] < -0.02)) if near.any() else 0.0


def check(pieces, gender, rest=None, shapes=("average", "thin", "heavy", "tall")):
    out = {"pieces": [str(p) for p in pieces], "gender": gender, "bodies": {}}
    for shape in shapes:
        T, bf, skel, joints, weights, stand = body(gender, shape); bi = np.unique(bf)
        M0 = garments.skinning_matrices(skel, stand); Bs = garments.deform(T, joints, weights, M0)
        GT, GJ, GW, GF, off = [], [], [], [], 0
        for p in pieces:
            m = garments.load_mhclo(pathlib.Path(p), T)
            if m.metadata.get("pose") == "relaxed": m = garments.carry_back(m, T, Bs, joints, weights, M0)
            j, w = garments.mhclo_weights(m.metadata["mhclo_idx"], m.metadata["mhclo_blend"], joints, weights, len(skel.names))
            GT.append(np.asarray(m.vertices)); GJ.append(j.astype(int)); GW.append(w); GF.append(np.asarray(m.faces) + off); off += len(m.vertices)
        GT, GJ, GW, GF = np.vstack(GT), np.vstack(GJ), np.vstack(GW), np.vstack(GF)
        Ys = garments.deform(GT, GJ, GW, M0)
        res = {"through_pct": through(Ys, Bs, bf, bi)}
        if shape == "average":
            res["layers_pct"] = double_layer(Ys, GF)
            refs = [pathlib.Path(p).with_suffix(".rest.obj") for p in pieces]
            R = None
            if rest and len(pieces) == 1: R = rest_shape(rest, len(GT))
            elif all(r.exists() for r in refs):
                R = np.vstack([np.array([[float(t) for t in l.split()[1:4]] for l in open(r) if l.startswith("v ")]) for r in refs])
            if R is not None and len(R) == len(GT):
                res["rest_stretch_p95"], res["rest_folds_pct"] = shape_change(R, Ys, GF)
        # motion: cloth edges against skin edges under the garment, from standing to each pose
        gm = trimesh.Trimesh(GT, GF, process=False); GE = gm.edges_unique
        RL = np.linalg.norm(Ys[GE[:, 0]] - Ys[GE[:, 1]], axis=1); gok = RL > 1e-9
        near = np.unique(bi[cKDTree(T[bi]).query(GT)[1]]); BE = trimesh.Trimesh(T, bf, process=False).edges_unique
        BE = BE[np.isin(BE, near).all(1)]; BL = np.linalg.norm(Bs[BE[:, 0]] - Bs[BE[:, 1]], axis=1)
        res["motion"] = {}
        for name, spec in POSES.items():
            pose = dict(stand)
            for bone, ax, deg in spec: pose[bone] = Rotation.from_euler(ax, deg, degrees=True).as_quat().tolist()
            M = garments.skinning_matrices(skel, pose); Y = garments.deform(GT, GJ, GW, M); B = garments.deform(T, joints, weights, M)
            cs = np.percentile(np.abs(np.linalg.norm(Y[GE[:, 0]] - Y[GE[:, 1]], axis=1)[gok] / RL[gok] - 1), 95) * 100
            ss = np.percentile(np.abs(np.linalg.norm(B[BE[:, 0]] - B[BE[:, 1]], axis=1) / BL - 1), 95) * 100
            res["motion"][name] = {"cloth": round(float(cs), 1), "skin": round(float(ss), 1), "through_pct": round(through(Y, B, bf, bi), 1)}
        out["bodies"][shape] = res
    fails = []
    for shape, r in out["bodies"].items():
        for k in ("rest_stretch_p95", "rest_folds_pct"):
            if k in r and r[k] > LIMITS[k]: fails.append(f"{shape}: {k} {r[k]:.1f} > {LIMITS[k]}")
        if r["through_pct"] > LIMITS["through_pct"]: fails.append(f"{shape}: body through cloth at rest {r['through_pct']:.1f}%")
        for name, mo in r["motion"].items():
            if mo["cloth"] > mo["skin"] + LIMITS["motion_excess"]: fails.append(f"{shape} {name}: cloth stretch {mo['cloth']:.0f}% vs skin {mo['skin']:.0f}%")
            if mo["through_pct"] > LIMITS["motion_through_pct"]: fails.append(f"{shape} {name}: skin through cloth {mo['through_pct']:.1f}%")
    if "rest_stretch_p95" not in out["bodies"].get("average", {}): out["note"] = "no rest shape: stretch and folds against the download not checked"
    out["fails"] = fails; out["pass"] = not fails
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pieces", nargs="*"); ap.add_argument("--gender", default="male")
    ap.add_argument("--rest"); ap.add_argument("--set"); ap.add_argument("--json"); ap.add_argument("--bodies", default="average,thin,heavy,tall")
    a = ap.parse_args(); shapes = a.bodies.split(",")
    jobs = json.loads(pathlib.Path(a.set).read_text()) if a.set else [{"name": "garment", "mhclo": a.pieces, "gender": a.gender, "rest": a.rest}]
    results = []
    for job in jobs:
        r = check(job["mhclo"], job.get("gender", "male"), job.get("rest"), shapes); r["name"] = job["name"]; results.append(r)
        av = r["bodies"].get("average", {})
        print(f"{'PASS' if r['pass'] else 'FAIL'} {r['name']}: rest stretch {av.get('rest_stretch_p95', float('nan')):.0f}%, folds {av.get('rest_folds_pct', float('nan')):.1f}%, "
              f"through {av.get('through_pct', 0):.1f}%, layers {av.get('layers_pct', 0):.0f}%, {len(r['fails'])} failed checks", flush=True)
        for f in r["fails"][:8]: print("    " + f)
    if a.json: pathlib.Path(a.json).write_text(json.dumps(results, indent=1))
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
