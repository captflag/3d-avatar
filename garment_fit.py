"""A downloaded garment fitted to our body while keeping the cloth the download made.

    python garment_fit.py IN.glb OUT_DIR NAME --kind top|bottom|skirt|full --gender male|female

Steps:
1. Intake (garment_intake.py): texture seams joined, inner shells and trim found.
2. Placement: fit_garment.py places the download on our body, posed to the garment's own arm angle,
   with one uniform scale. It also writes the asset's files (OBJ, MHCLO, MHMAT, textures); the
   positions and the binding are replaced here.
3. Fitting, a quasi-static cloth solve (position-based, in numpy). Every step keeps:
   - each edge of the cloth at its length in the download;
   - a cross-edge over each fold, which keeps its bend;
   - the cloth out of the body, at its nearest triangle.
   The body starts shrunk towards its bones until no cloth is inside it, and grows back in steps,
   pushing the cloth out as cloth. It is then posed from the garment's pose to the app's standing
   pose in steps, the cloth carried with the skin under it and relaxed after each.
   Only the big pieces of the outer surface are solved. Linings, rims, trim and sewn-on pieces
   (pockets) ride on the nearest solved triangle, keeping their offset in its frame.
4. Binding: each point bound to the nearest standing-body triangle (`pose relaxed`).

GF_STAGES=path saves the solve's stages (rest, grown, standing) for checking a fit by eye.

This replaces fit_garment's push, armhole pull, sleeve widening and unposing (CLOTHES-ISSUES.md, issues
1-5) and drape.py's simulation from an already-fitted shape (issue 9). Units: decimetres, Y up.
"""
import argparse, os, pathlib, subprocess, sys
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import catalogue, compose, garments, morph, rig
from drape import nearest_triangle
from garment_intake import intake

SHRINK = (0.55, 0.7, 0.85)   # the body's starting size towards its bones; the largest with no cloth inside
CLEAR = 0.06                 # cloth kept this far off the skin (dm)
GROW_STEPS, POSE_STEPS = 8, 10
ITERS = 200                  # solver rounds per step
GRADES = (1.0, 1.025, 1.05)   # sizes tried, smallest first (1.1 read as baggy in the app)
FITS = 0.30                  # a size fits when less than this share of the cloth is inside the body
STITCH = 0.15                # separate pieces closer than this (dm) are sewn together where they touch
ARM_R, LEG_R = 1.5, 2.0      # cloth this near an arm's or a leg's bone (dm) goes with that limb


def bone_point(P, skel, joints, weights, M):
    """Each body vertex's nearest point on its main bone (head to tail, posed by M)."""
    b = joints[np.arange(len(P)), weights.argmax(1)]
    one = np.ones((len(skel.names), 1)); ids = np.arange(len(skel.names))[:, None]
    h = garments.deform(skel.heads, ids, one, M); t = garments.deform(skel.tails, ids, one, M)
    a_, ab = h[b], t[b] - h[b]
    u = np.clip(((P - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return a_ + u[:, None] * ab


def depth(Y, P, faces):
    """Each point's signed distance off the body surface at its nearest triangle (+ outside), and that
    triangle's normal and nearest point."""
    corners, bary = nearest_triangle(Y, P, faces, k=8)
    tri = P[corners]; q = np.einsum("nk,nkd->nd", bary, tri)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return ((Y - q) * n).sum(1), n, q


def limb_of(Y, skel, M, arm_r, leg_r):
    """Each point's limb ("armL", "legR", ...) when it wraps that limb's bone (within arm_r / leg_r), else "core";
    and each bone's part."""
    def part_of(n):
        if n.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal")): return "arm" + n[-1]
        if n.startswith(("upperleg", "lowerleg", "foot", "toe")): return "leg" + n[-1]
        return "core"
    bone_part = np.array([part_of(n) for n in skel.names])
    ids = np.arange(len(skel.names))[:, None]; ones = np.ones((len(skel.names), 1))
    h_ = garments.deform(skel.heads, ids, ones, M); t_ = garments.deform(skel.tails, ids, ones, M); ab = t_ - h_
    u = np.clip(np.einsum("nbd,bd->nb", Y[:, None] - h_[None], ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    dist = np.linalg.norm(Y[:, None] - (h_[None] + u[..., None] * ab[None]), axis=2)
    want = bone_part[dist.argmin(1)]; nd = dist.min(1)
    near = (np.char.startswith(want, "arm") & (nd < arm_r)) | (np.char.startswith(want, "leg") & (nd < leg_r))
    return np.where(near, want, "core"), bone_part


def grade_limbs(R, limb, P, vpart, skel, M, clear, most=1.25, bins=16):
    """Sleeves and trouser legs widened ring by ring about the limb's bones until they clear its skin, as a
    tailor cuts a wider sleeve: the pattern (rest shape) changes, so the cloth is not stretched. Our base
    body's arms and thighs are thicker than many downloads' (the suit's sleeves lay inside its arms)."""
    R = R.copy(); one = np.ones((1, 1))
    head = lambda b: garments.deform(skel.heads[[skel.names.index(b)]], np.array([[skel.names.index(b)]]), one, M)[0]
    chains = {"arm": ("upperarm01", "lowerarm01", "wrist"), "leg": ("upperleg01", "lowerleg01", "foot")}
    def along(Q, pts):
        best = np.full(len(Q), np.inf); tt = np.zeros(len(Q)); ax = np.zeros_like(Q)
        for s_, (p0, p1) in enumerate(zip(pts[:-1], pts[1:])):
            ab = p1 - p0; u = np.clip(((Q - p0) @ ab) / (ab @ ab), 0, 1); q_ = p0 + u[:, None] * ab
            d_ = np.linalg.norm(Q - q_, axis=1); c_ = d_ < best
            best[c_], tt[c_], ax[c_] = d_[c_], (s_ + u)[c_], q_[c_]
        return tt, ax, best
    widened = {}
    for part in np.unique(limb):
        if part == "core": continue
        pts = [head(f"{b}.{part[-1]}") for b in chains[part[:3]]]
        cl = np.flatnonzero(limb == part); sk = np.flatnonzero(vpart == part)
        tc, axc, dc = along(R[cl], pts); ts, _, ds = along(P[sk], pts)
        edges = np.linspace(0, 2, bins + 1); mids = 0.5 * (edges[:-1] + edges[1:])
        # First each ring centred on the bone (broader shoulders than the download's left the suit's sleeves
        # inside its arms), fading out over the first share of the limb so the armhole is not torn.
        shift = np.zeros((bins, 3)); has = np.zeros(bins, bool)
        for b_ in range(bins):
            c_ = (tc >= edges[b_]) & (tc < edges[b_ + 1])
            if c_.sum() >= 6: shift[b_] = (axc[c_] - R[cl][c_]).mean(0); has[b_] = True
        if has.any():
            sh = np.stack([np.interp(tc, mids[has], shift[has, i]) for i in range(3)], 1)
            R[cl] = R[cl] + sh * np.clip(tc / 0.3, 0, 1)[:, None]
            tc, axc, dc = along(R[cl], pts)
        f = np.ones(bins)
        for b_ in range(bins):
            c_ = (tc >= edges[b_]) & (tc < edges[b_ + 1]); s_ = (ts >= edges[b_]) & (ts < edges[b_ + 1])
            if c_.sum() >= 6 and s_.sum() >= 6:
                f[b_] = np.clip((np.median(ds[s_]) + clear) / max(np.median(dc[c_]), 1e-6), 1.0, most)
        f = np.maximum(f, 0.5 * (np.r_[f[:1], f[:-1]] + np.r_[f[1:], f[-1:]]))          # no sharp steps between rings
        fc = np.interp(tc, mids, f)
        R[cl] = axc + (R[cl] - axc) * fc[:, None]; widened[part] = round(float(f.max()), 2)
    return R, widened


def blend_matrices(A, B, t):
    """Per bone, rotation slerped and translation mixed from A to B (a pose between two poses)."""
    out = np.tile(np.eye(4), (len(A), 1, 1))
    for i in range(len(A)):
        r = Slerp([0, 1], Rotation.from_matrix([A[i, :3, :3], B[i, :3, :3]]))([t])[0]
        out[i, :3, :3] = r.as_matrix(); out[i, :3, 3] = (1 - t) * A[i, :3, 3] + t * B[i, :3, 3]
    return out


def frame_of(tri_pts):
    """An orthonormal frame per triangle: edge, in-plane normal to it, face normal."""
    e1 = tri_pts[:, 1] - tri_pts[:, 0]; n = np.cross(e1, tri_pts[:, 2] - tri_pts[:, 0])
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.stack([e1, np.cross(n, e1), n], 1)


def constraints(R, F):
    """Edges of the mesh plus a cross-edge over each interior edge (the two opposite corners), with their
    lengths in the rest shape R."""
    m = trimesh.Trimesh(R, F, process=False)
    E = m.edges_unique
    fa, ea = m.face_adjacency, m.face_adjacency_edges
    opp = np.array([np.setdiff1d(F[a_], e_)[:1].tolist() + np.setdiff1d(F[b_], e_)[:1].tolist() for (a_, b_), e_ in zip(fa, ea)])
    opp = opp[(opp[:, 0] != opp[:, 1])] if len(opp) else np.zeros((0, 2), int)
    C = np.vstack([E, opp]); L = np.linalg.norm(R[C[:, 0]] - R[C[:, 1]], axis=1)
    return C, L, np.r_[np.ones(len(E)), np.full(len(opp), 0.5)]


def relax(Y, C, L, k, P, faces, iters, clear=CLEAR):
    """Rounds of: each constraint's length restored (Jacobi, averaged per point, stiffness k), then any
    point closer to the skin than `clear` put out to it along the triangle's normal."""
    deg = np.bincount(C.ravel(), weights=np.repeat(k, 2), minlength=len(Y))[:, None] + 1e-9
    for it in range(iters):
        d = Y[C[:, 1]] - Y[C[:, 0]]; l = np.linalg.norm(d, axis=1)
        corr = (k * (l - L) / np.maximum(l, 1e-12))[:, None] * d * 0.5
        acc = np.zeros_like(Y); np.add.at(acc, C[:, 0], corr); np.add.at(acc, C[:, 1], -corr)
        Y = Y + acc / deg
        if it % 4 == 3 or it == iters - 1:
            s, n, q = depth(Y, P, faces)
            near = (s < clear) & (np.linalg.norm(Y - q, axis=1) < 1.0)
            Y[near] += (clear - s[near])[:, None] * n[near]
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("name")
    ap.add_argument("--kind", required=True); ap.add_argument("--gender", required=True)
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # 1-2. intake, placement and the asset's files
    data, report = intake(a.src)
    if not report["accepted"]: sys.exit(f"rejected at intake: {report['reasons']}")
    # Placed as the download faces (glTF: +z forward).
    import shutil
    runs = {}
    for turn in (0,):                    # glTF faces +z; a turned try picked open jackets back to front
        d_ = out / f"_turn{turn}"; d_.mkdir(exist_ok=True)
        env = dict(os.environ, FIT_PLACE=str(d_ / "_place.npz"), FIT_TEAR="999")
        runs[turn] = (d_, subprocess.Popen([sys.executable, "fit_garment.py", a.src, str(d_), a.name, "--kind", a.kind, "--gender", a.gender,
                                            "--clear", "0.05", "--pose", "relaxed", "--turn", str(turn)] + (["--legs"] if a.kind in ("full", "bottom") else []),
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    scores, logs = {}, {}
    for turn, (d_, pr) in runs.items():
        logs[turn] = pr.communicate()[0]
        m_ = [l_ for l_ in logs[turn].splitlines() if "torso score" in l_]
        if pr.returncode == 0 and m_ and (d_ / "_place.npz").exists(): scores[turn] = float(m_[-1].split("torso score")[1])
    if not scores: sys.exit("placement failed:\n" + logs[0][-3000:])
    turn = min(scores, key=scores.get); print(f"placement scores by facing {scores}; kept {turn}", flush=True)
    for f_ in runs[turn][0].iterdir(): shutil.move(str(f_), str(out / f_.name))
    for d_, _ in runs.values(): shutil.rmtree(d_, ignore_errors=True)
    place = out / "_place.npz"
    with np.load(place) as pl: X, P0, M0 = pl["X"], pl["P"], pl["M"]
    place.unlink()
    sl_file = out / "_place.npz.sleeve.npy"
    sleeve_v = np.load(sl_file) if sl_file.exists() else np.zeros(len(X))
    if sl_file.exists(): sl_file.unlink()
    assert len(X) == len(data["V"]), "intake and placement read the download differently"
    weld = data["weld"]
    sleeve_w = np.zeros(weld.max() + 1); np.maximum.at(sleeve_w, weld, sleeve_v)
    segmented = bool((sleeve_w > 0.5).any())
    def limbs(Y_, M_):
        """Each point's limb. Sleeves as fit_garment walked them from the cuff when it could (arms hanging
        down): by distance to the bone, a jacket's sides by its arms counted as sleeve and its hem by the thighs
        as trouser leg. Arms held out are told apart by distance alone."""
        lab, bp = limb_of(Y_, skel, M_, ARM_R, LEG_R)
        if segmented:
            sl = sleeve_w[used] > 0.5
            lab = np.where(sl, np.where(Y_[:, 0] > 0, "armL", "armR"), np.where(np.char.startswith(lab, "arm"), "core", lab))
        return lab, bp
    W = np.zeros((weld.max() + 1, 3)); W[weld] = X                       # welded points, placed
    # Both layers of a lined garment are solved, sewn together where they lie close: solving the outside
    # alone left holes where the intake took outside for lining, and the overcoat's arms slipped out of them.
    Fw = weld[data["F"]]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    simF = Fw[~data["trim"][Fw].any(1)]
    used = np.unique(simF); remap = -np.ones(len(W), int); remap[used] = np.arange(len(used)); Fs = remap[simF]
    lab = trimesh.graph.connected_component_labels(trimesh.Trimesh(W[used], Fs, process=False).face_adjacency, len(Fs))
    piece = np.zeros(len(used), int); piece[Fs.ravel()] = np.repeat(lab, 3)

    base, G = catalogue.load_base(); bf = G["body"]
    T, back = morph.t_pose_body(base, a.gender); skel = rig.load_skeleton(T); joints, weights = rig.weight_table(skel, len(T))
    Ms = garments.skinning_matrices(skel, compose.standing(T, bf, skel, joints, weights, back)); Bs = garments.deform(T, joints, weights, Ms)
    ends = [i for i, n in enumerate(skel.names) if any(k in n for k in ("wrist", "finger", "metacarpal", "foot", "toe"))]
    collider = bf[(np.where(np.isin(joints, ends), weights, 0.0).sum(1)[bf] < 0.5).all(1)]

    # 3. the solve: the body grown back from shrunk, then posed to standing
    # Sized up like a garment size (uniformly, about its centre) until our body fits in it: too small, the
    # cloth can only stretch round the body (the hooded jacket: 33% of it inside, 16% stretch).
    # Judged on the torso's skin only: sleeves start at the garment's own arm angle and read as inside
    # whatever the size.
    dom = np.array(skel.names)[joints[np.arange(len(T)), weights.argmax(1)]]
    limb = np.array([n.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "shoulder", "upperleg", "lowerleg", "foot", "toe")) for n in dom])
    one = np.ones((1, 1)); head = lambda b: garments.deform(skel.heads[[skel.names.index(b)]], np.array([[skel.names.index(b)]]), one, M0)[0]
    band = (P0[:, 1] < head("upperarm01.L")[1] - 1.0) & (P0[:, 1] > head("pelvis.L")[1] - 0.5)    # chest to hips, below the armpits
    torso_f = collider[(~limb[collider] & band[collider]).all(1)]
    c0 = W[used].mean(0); g = GRADES[-1]
    for g in GRADES:
        s_, _, q_ = depth(c0 + (W[used] - c0) * g, P0, torso_f)
        near = np.linalg.norm(c0 + (W[used] - c0) * g - q_, axis=1) < 1.0
        if np.mean(s_[near] < 0) < FITS: break
    W = c0 + (W - c0) * g; X = c0 + (X - c0) * g
    dom_part, _ = limbs(W[used], M0)
    _, bp_ = limb_of(W[used][:1], skel, M0, ARM_R, LEG_R); vpart0 = bp_[joints[np.arange(len(T)), weights.argmax(1)]]
    # Sleeves graded (centred on the arm, widened to clear it) only where fit_garment walked them from the cuff:
    # labelled by distance to the bone, the suit's jacket body was pulled onto its arms and legs.
    widened = {}
    if segmented:                                     # sleeves only, and only where they were walked from the cuff
        arms_only = np.where(np.char.startswith(dom_part, "arm"), dom_part, "core")
        Rg, widened = grade_limbs(W[used], arms_only, P0, vpart0, skel, M0, 2 * CLEAR)
        W[used] = Rg; X = np.where(np.isin(weld, used)[:, None], W[weld], X)
    print(f"limbs widened (most per limb): {widened}", flush=True)
    R = W[used]; C, L, k = constraints(R, Fs); Y = R.copy()
    # Cloth sewn wherever two points lie within STITCH without sharing an edge: separate pieces (a pleat, a
    # pocket, a collar; carried, pleats shredded) and the layers of lined cloth stay together.
    pairs = cKDTree(R).query_pairs(STITCH, output_type="ndarray")
    # Never a sleeve sewn to anything but its own arm's cloth: a sleeve hanging by the body lies within STITCH
    # of the jacket's side, and sewn to it the arm left the sleeve (the suit, the hoodie).
    limb0, _ = limbs(R, M0)
    arm_pair = np.char.startswith(limb0[pairs[:, 0]], "arm") | np.char.startswith(limb0[pairs[:, 1]], "arm")
    pairs = pairs[~arm_pair | (limb0[pairs[:, 0]] == limb0[pairs[:, 1]])]
    # Within one piece, only lining to outside: a sleeve modelled hanging down has its own walls within STITCH
    # at the cuff, and sewn together they flattened it and the arm came out.
    lining = ~data["outer"][used]
    pairs = pairs[(piece[pairs[:, 0]] != piece[pairs[:, 1]]) | (lining[pairs[:, 0]] != lining[pairs[:, 1]])]
    known = set(map(tuple, np.sort(C[:, :2], axis=1).tolist()))
    pairs = np.array([p_ for p_ in np.sort(pairs, axis=1).tolist() if tuple(p_) not in known], int).reshape(-1, 2)
    C = np.vstack([C, pairs]); L = np.r_[L, np.linalg.norm(R[pairs[:, 0]] - R[pairs[:, 1]], axis=1)]; k = np.r_[k, np.ones(len(pairs))]
    print(f"{lab.max() + 1} pieces, {len(pairs)} stitches", flush=True)
    q = bone_point(P0, skel, joints, weights, M0)
    inside0 = float(np.mean(depth(Y, P0, collider)[0] < 0))
    print(f"size {g:.2f} of the placed download", flush=True)
    f0 = next((f for f in sorted(SHRINK, reverse=True) if np.mean(depth(Y, q + (P0 - q) * f, collider)[0] < CLEAR) < 0.002), min(SHRINK))
    print(f"placed: {inside0 * 100:.1f}% of the cloth inside the body; the body starts at {f0:.2f} of its size", flush=True)
    for t in np.linspace(0, 1, GROW_STEPS + 1)[1:]:
        Y = relax(Y, C, L, k, q + (P0 - q) * (f0 + (1 - f0) * t), collider, ITERS)
    Y_grown = Y.copy()
    # Carried by the bones, each point with the skin weights under it (a sleeve goes with its arm), from
    # the garment's pose, and relaxed after each step.
    # Each point's weights from the skin of the limb whose bone it wraps (a sleeve by the thigh still goes
    # with its arm: from the nearest skin, the suit's and the hoodie's sleeves stayed while the arms left),
    # else from the torso's.
    want, bone_part = limbs(Y, M0); vpart = bone_part[joints[np.arange(len(T)), weights.argmax(1)]]
    corners = np.zeros((len(Y), 3), int); bary = np.zeros((len(Y), 3))
    for p_ in np.unique(want):
        sel = want == p_; faces_p = collider[(vpart[collider] == p_).all(1)]
        if not len(faces_p): faces_p = collider
        corners[sel], bary[sel] = nearest_triangle(Y[sel], P0, faces_p, k=8)
    print("weights from: " + ", ".join(f"{p_} {np.mean(want == p_) * 100:.0f}%" for p_ in np.unique(want)), flush=True)
    gj, gw = garments.mhclo_weights(corners, bary, joints, weights, len(skel.names)); gj = gj.astype(int)
    Yg = Y.copy(); inv0 = np.linalg.inv(M0); before = Yg
    for t in np.linspace(0, 1, POSE_STEPS + 1)[1:]:
        Mt = blend_matrices(M0, Ms, t); Pk = garments.deform(T, joints, weights, Mt)
        carried = garments.deform(Yg, gj, gw, np.einsum("bij,bjk->bik", Mt, inv0))   # where the bones take it by now
        Y = relax(Y + carried - before, C, L, k, Pk, collider, ITERS); before = carried
    Y = relax(Y, C, L, k, Bs, collider, 3 * ITERS)
    if os.environ.get('GF_STAGES'): np.savez(os.environ['GF_STAGES'], R=R, Y_grown=Y_grown, Y=Y, P0=P0, Bs=Bs, Fs=Fs, want=want, shrunk=q + (P0 - q) * f0)
    S = W.copy(); S[used] = Y
    # linings, rims, trim and sewn-on pieces carried on the nearest solved triangle, in its frame
    rest = np.setdiff1d(np.arange(len(W)), used)
    if len(rest):
        corners, bary = nearest_triangle(W[rest], W, simF)
        Fa = frame_of(W[corners]); Fb = frame_of(S[corners])
        local = np.einsum("nij,nj->ni", Fa, W[rest] - np.einsum("nk,nkd->nd", bary, W[corners]))
        S[rest] = np.einsum("nk,nkd->nd", bary, S[corners]) + np.einsum("nji,nj->ni", Fb, local)
    l = np.linalg.norm(Y[C[:, 1]] - Y[C[:, 0]], axis=1)[k == 1]; L1 = L[k == 1]
    print(f"solved {len(used)} points; edge stretch p95 {np.percentile(np.abs(l / L1 - 1), 95) * 100:.1f}%; "
          f"{np.mean(depth(Y, Bs, collider)[0] < 0) * 100:.2f}% inside the standing body", flush=True)

    # 4. each material's OBJ positions and MHCLO binding replaced; the rest shape kept beside them
    Xf = S[weld]
    for mh in sorted(out.glob("*.mhclo")):
        tag = mh.stem; objp = out / f"{tag}.obj"
        lines = mh.read_text(encoding="utf-8").splitlines(); start = lines.index("verts 0") + 1
        idx = np.load(out / f"{tag}.idx.npy"); (out / f"{tag}.idx.npy").unlink(); nv = len(idx)
        Yv = Xf[idx]; corners, bary = nearest_triangle(Yv, Bs, bf); off = Yv - np.einsum("nk,nkd->nd", bary, Bs[corners])
        rows = [" " + " ".join([str(int(i)) for i in corners[n]] + [f"{x:.5f}" for x in bary[n]] + [f"{x:.5f}" for x in off[n]]) for n in range(nv)]
        mh.write_text("\n".join(lines[:start] + rows + lines[start + nv:]) + "\n", encoding="utf-8")
        vs = iter(Yv); body = objp.read_text(encoding="utf-8").splitlines()
        objp.write_text("\n".join(("v %.5f %.5f %.5f" % tuple(next(vs))) if l_.startswith("v ") else l_ for l_ in body) + "\n", encoding="utf-8")
        (out / f"{tag}.rest.obj").write_text("".join(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n" for p in X[idx]), encoding="utf-8")
        print("wrote", mh)


if __name__ == "__main__":
    main()
