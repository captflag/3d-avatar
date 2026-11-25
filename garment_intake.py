"""Step one for any downloaded garment: read it, clean it and say whether it can be used. Nothing is fitted here.

    python garment_intake.py IN.(glb|gltf|obj) OUT_DIR [--material SUBSTRING]

Writes OUT_DIR/intake.npz and OUT_DIR/intake.json (the report):
  V, F, UV, part   the download as one mesh (render mesh, untouched), each vertex's material index
  weld             each render vertex's point once texture seams are joined (they split a point in two)
  outer            per welded point: True on the cloth's outer side, False on an inner shell (cloth
                   modelled with thickness, or a lining facing the body) and on trim
  trim             per welded point: on a small separate piece (drawstring, chain, ring, stud, buckle)
  sim_F            the simulation surface: welded triangles on the outer side only; the inner shell, the
                   rim joining it and the trim are carried along by the simulation, not simulated
Rejected (exit 1, reason in the report): nothing left to simulate, or a surface too broken to simulate
(most edges shared by more than two triangles).
"""
import argparse, json, pathlib, sys
import numpy as np, trimesh
from scipy.spatial import cKDTree
from garments import _ray_hits

CONE = 8                 # rays per point, in a cone round its normal
CONE_DEG = 35
REACH = 0.3             # how far a ray looks for cloth, a share of the garment's height (a body's depth and more)
TRIM = 0.02              # a separate piece with under this share of the points is trim
THICK = 0.008          # inner-shell search: a share of the garment's height (~1.4 cm on a full-length coat)


def load(src, material=None):
    scene = trimesh.load(src, force="scene", process=False)
    pieces = []
    for node in scene.graph.nodes_geometry:
        tf, gname = scene.graph[node]
        g = scene.geometry[gname].copy(); g.apply_transform(tf)
        mat = getattr(g.visual, "material", None); mname = getattr(mat, "name", "") or gname
        if material and material.lower() not in (mname + gname).lower():
            continue
        uv = getattr(g.visual, "uv", None)
        pieces.append((mname, np.asarray(g.vertices, float), np.asarray(g.faces), np.zeros((len(g.vertices), 2)) if uv is None else np.asarray(uv, float)))
    if not pieces: raise SystemExit("no mesh found")
    names = sorted({p[0] for p in pieces}); counts = np.cumsum([0] + [len(p[1]) for p in pieces])
    V = np.vstack([p[1] for p in pieces]); UV = np.vstack([p[3] for p in pieces])
    F = np.vstack([p[2] + counts[k] for k, p in enumerate(pieces)])
    part = np.concatenate([np.full(len(p[1]), names.index(p[0])) for p in pieces])
    return V, F, UV, part, names


def openness(P, N, tris, reach):
    """Share of a cone of rays round each normal that leave the garment: ~1 outside, low on a lining."""
    a = np.cross(N, [0.0, 1.0, 0.0]); a[np.linalg.norm(a, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
    a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(N, a); c = np.radians(CONE_DEG)
    free = np.zeros(len(P))
    for k in range(CONE):
        t = 2 * np.pi * k / CONE
        d = np.cos(c) * N + np.sin(c) * (np.cos(t) * a + np.sin(t) * b)
        free += np.isinf(_ray_hits(P + 1e-4 * reach * N, d, tris, reach))
    return free / CONE


def intake(src, material=None):
    V, F, UV, part, names = load(src, material)
    H = float(np.ptp(V[:, 1])); report = {"source": str(src), "materials": names, "vertices": len(V), "triangles": len(F)}
    # texture seams joined
    _, weld = np.unique(np.round(V / (1e-5 * H)).astype(np.int64), axis=0, return_inverse=True); weld = weld.ravel()
    W = np.zeros((weld.max() + 1, 3)); W[weld] = V
    Fw = weld[F]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    m = trimesh.Trimesh(W, Fw, process=False)
    _, per_edge = np.unique(np.sort(m.edges, axis=1), axis=0, return_counts=True)
    report["seams_joined"] = int(len(V) - len(W)); report["edges_shared_by_3plus_pct"] = round(float(np.mean(per_edge > 2)) * 100, 2)
    # each piece's normals turned the way most of it opens out (downloads are wound either way)
    tris = W[Fw]; n = np.asarray(m.vertex_normals).copy(); reach = REACH * H
    comp = np.zeros(len(W), int); labels = trimesh.graph.connected_component_labels(m.face_adjacency, len(Fw))
    comp[Fw.ravel()] = np.repeat(labels, 3)
    rng = np.random.default_rng(0)
    for c in np.unique(comp):                                         # judged on a sample of each piece
        sel = np.flatnonzero(comp == c); s = rng.choice(sel, min(len(sel), 300), replace=False)
        if openness(W[s], -n[s], tris, reach).mean() > openness(W[s], n[s], tris, reach).mean(): n[sel] = -n[sel]
    # inner shell: a point with cloth facing the other way within THICK behind it, and less open than that cloth
    pairs = cKDTree(W).query_pairs(THICK * H, output_type="ndarray")
    pairs = pairs[(n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1) < -0.5]
    up = np.ones(len(W)); cand = np.unique(pairs)
    if len(cand): up[cand] = openness(W[cand], n[cand], tris, reach)
    outer = np.ones(len(W), bool)
    lo = np.where(up[pairs[:, 0]] < up[pairs[:, 1]], pairs[:, 0], pairs[:, 1])
    outer[lo] = False
    outer[np.isin(np.arange(len(W)), lo) & (up > 0.9)] = True          # wide open: two layers both outside (a collar, a pleat)
    # a point goes with most of the cloth round it (single points mislabelled left holes in the outside)
    E = m.edges_unique; deg = np.bincount(E.ravel(), minlength=len(W)) + 1.0
    for _ in range(6):
        s = outer.astype(float); tot = s.copy(); np.add.at(tot, E[:, 0], s[E[:, 1]]); np.add.at(tot, E[:, 1], s[E[:, 0]])
        outer = tot / deg >= 0.5
    # trim: small separate pieces (drawstrings, chains, rings, studs, buckles) ride on the cloth, not simulated
    # A piece is trim if it is small in points and either short or thin (a stud, a string); a pleat panel
    # is as small in points but long and wide, and is cloth.
    sizes = np.bincount(comp, minlength=labels.max() + 1); is_trim = np.zeros(len(sizes), bool)
    for c in np.flatnonzero((sizes > 0) & (sizes < TRIM * len(W))):
        P = W[comp == c]
        e = np.sort(np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((P - P.mean(0)).T)), 0)))[::-1] * 4 / H if len(P) > 3 else np.zeros(3)
        is_trim[c] = e[0] < 0.15 or e[1] < 0.03
    trim = is_trim[comp]
    outer &= ~trim
    sim_F = Fw[outer[Fw].all(1)]
    report["inner_shell_pct"] = round(float(np.mean(~outer & ~trim)) * 100, 1)
    report["trim_pct"] = round(float(np.mean(trim)) * 100, 1); report["trim_pieces"] = int(is_trim.sum())
    report["sim_triangles"] = int(len(sim_F))
    report["pieces"] = int(labels.max() + 1)
    reasons = []
    if len(sim_F) < 100: reasons.append("nothing left to simulate")
    if report["edges_shared_by_3plus_pct"] > 5: reasons.append("surface too broken to simulate")
    report["accepted"] = not reasons; report["reasons"] = reasons
    return dict(V=V, F=F, UV=UV, part=part, weld=weld, outer=outer, trim=trim, sim_F=sim_F, normals=n, open=up), report


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--material")
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data, report = intake(a.src, a.material)
    np.savez_compressed(out / "intake.npz", **data); (out / "intake.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    sys.exit(0 if report["accepted"] else 1)


if __name__ == "__main__":
    main()
