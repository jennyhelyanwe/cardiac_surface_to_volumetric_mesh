"""
UVC-style ventricular coordinate fields for a biventricular tet mesh.

ab          -> Laplace, apex=0, base=1
tm_ep       -> Laplace, epi+RV septum=0, endo=1  (for EP heterogeneity)
rvlv        -> Laplace, LV endo=0, RV free wall=1, epi+sept=Neumann
tm_cobiveco -> Laplace, epi+mid-septum=0, both endo=1  (for rt computation)
aprt        -> geometric projection, posterior=0, anterior=1
rt          -> Cobiveco rotational coordinate, posterior=0, septum=1

All fields are cached as .npy files in tag_dir. Delete a file to force
recomputation of that field only.

IMPORTANT: each _compute_X function creates its own FunctionSpace V and
DirichletBC objects in the same scope. Never pass DirichletBC objects
between functions — they are bound to the V instance they were created with.
"""

import os
import numpy as np
import dolfin
import pyvista as pv
import meshio
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def field_path(tag_dir, case_id, ds_frame, name):
    return os.path.join(tag_dir, f"{case_id}_frame{ds_frame:03d}_{name}.npy")


def load_or_compute(path, compute_fn, *args, **kwargs):
    """Load field from .npy if it exists, otherwise compute and save.
    path may be a single string or a list of strings (for multi-output functions).
    compute_fn must return a single array or tuple matching path length."""
    if isinstance(path, (list, tuple)):
        if all(os.path.exists(p) for p in path):
            print(f"Loading cached: {[os.path.basename(p) for p in path]}")
            return tuple(np.load(p) for p in path)
        result = compute_fn(*args, **kwargs)
        for p, r in zip(path, result):
            np.save(p, r)
            print(f"Saved: {os.path.basename(p)}")
        return result
    else:
        if os.path.exists(path):
            print(f"Loading cached: {os.path.basename(path)}")
            return np.load(path)
        result = compute_fn(*args, **kwargs)
        np.save(path, result)
        print(f"Saved: {os.path.basename(path)}")
        return result


# ---------------------------------------------------------------------------
# Mesh loading
# ---------------------------------------------------------------------------

def load_dolfin_mesh(xdmf_path):
    mesh_fenics = dolfin.Mesh()
    with dolfin.XDMFFile(xdmf_path) as f:
        f.read(mesh_fenics)
    mesh_fenics.init()
    print(f"Loaded dolfin mesh: {mesh_fenics.num_vertices()} vertices, "
          f"{mesh_fenics.num_cells()} cells")
    return mesh_fenics


def check_vertex_consistency(mesh_fenics, meshio_points, tol=1e-6):
    dolfin_coords = mesh_fenics.coordinates()
    if dolfin_coords.shape != meshio_points.shape:
        raise ValueError(
            f"Vertex count mismatch: dolfin={dolfin_coords.shape[0]}, "
            f"meshio={meshio_points.shape[0]}"
        )
    max_diff = np.abs(dolfin_coords - meshio_points).max()
    if max_diff > tol:
        raise ValueError(
            f"Vertex ordering mismatch: max diff {max_diff:.6f} > tol {tol}"
        )
    print(f"Vertex consistency check passed: max coordinate diff = {max_diff:.2e}")


# ---------------------------------------------------------------------------
# RV septal patch extraction
# ---------------------------------------------------------------------------

def extract_rv_septal_patch(rv, ordered_septal_loop):
    """Split RV surface into septal and free-wall patches via flood fill
    bounded by the septal loop boundary curve."""
    tree = cKDTree(rv.points)
    _, loop_node_idx = tree.query(ordered_septal_loop, k=1)
    loop_set = set(loop_node_idx.tolist())

    faces = rv.faces.reshape(-1, 4)[:, 1:]
    adjacency = {i: set() for i in range(rv.n_points)}
    for tri in faces:
        for i in range(3):
            for j in range(3):
                if i != j:
                    adjacency[tri[i]].add(tri[j])

    loop_centroid = ordered_septal_loop.mean(axis=0)
    non_loop_idx = np.array([i for i in range(rv.n_points) if i not in loop_set])
    dists = np.linalg.norm(rv.points[non_loop_idx] - loop_centroid, axis=1)
    septal_seed = non_loop_idx[np.argmin(dists)]
    freewall_seed = non_loop_idx[np.argmax(dists)]

    def flood_fill(seed):
        visited = set()
        queue = [seed]
        while queue:
            node = queue.pop()
            if node in visited or node in loop_set:
                continue
            visited.add(node)
            queue.extend(adjacency[node])
        return visited

    septal_nodes = flood_fill(septal_seed)
    freewall_nodes = flood_fill(freewall_seed)

    def build_patch(target_nodes):
        keep = [tri for tri in faces
                if sum(1 for v in tri if v in target_nodes) >= 2]
        if not keep:
            raise ValueError("No faces found for patch.")
        keep = np.array(keep)
        used_idx = np.unique(keep)
        reindex = {old: new for new, old in enumerate(used_idx)}
        new_faces = np.array([[reindex[v] for v in tri] for tri in keep])
        cells = np.hstack([np.full((len(new_faces), 1), 3), new_faces]).ravel()
        return pv.PolyData(rv.points[used_idx], cells)

    septal_patch = build_patch(septal_nodes)
    freewall_patch = build_patch(freewall_nodes)
    print(f"RV split: septal={septal_patch.area:.1f}mm², "
          f"freewall={freewall_patch.area:.1f}mm²")
    return septal_patch, freewall_patch


# ---------------------------------------------------------------------------
# Apex / base geometry
# ---------------------------------------------------------------------------

def dilate_basal_ring(points, base_points, epi_idx, lvendo_idx, rvendo_idx,
                       patch_radius=4.0):
    boundary_idx = np.unique(np.concatenate([epi_idx, lvendo_idx, rvendo_idx]))
    tree = cKDTree(points[boundary_idx])
    nearby = tree.query_ball_point(base_points, r=patch_radius)
    patch_idx = boundary_idx[np.unique(np.concatenate(nearby))]
    print(f"Basal patch: {len(base_points)} ring pts -> "
          f"{len(patch_idx)} boundary nodes within {patch_radius}mm")
    return patch_idx


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def clip_field(field, field_name, lo=0.0, hi=1.0):
    n_below = (field < lo).sum()
    n_above = (field > hi).sum()
    if n_below > 0 or n_above > 0:
        print(f"[{field_name}] clipping: {n_below} < {lo}, {n_above} > {hi}")
    return np.clip(field, lo, hi)


def classify_by_surface_distance(mesh_fenics, surfaces):
    """Classify every exterior facet by nearest surface (find_closest_cell).
    surfaces: dict of name -> (pyvista_surface, marker_int)
    Facets closest to surfaces with marker=0 are left unmarked (Neumann).
    Returns MeshFunction and count dict."""
    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    counts = {k: 0 for k in surfaces}

    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)

        best_label, best_dist, best_name = 0, np.inf, None
        for name, (surf, label) in surfaces.items():
            cell_id, closest_pt = surf.find_closest_cell(
                centroid, return_closest_point=True
            )
            d = np.linalg.norm(centroid - closest_pt)
            if d < best_dist:
                best_dist, best_label, best_name = d, label, name

        mf[facet] = best_label
        counts[best_name] += 1

    return mf, counts


def compute_gradient_field(mesh_fenics, scalar_field):
    """Normalised DG0 gradient of a nodal scalar field. Returns (n_cells, 3)."""
    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    v2d = dolfin.vertex_to_dof_map(V)
    fn = dolfin.Function(V)
    fn.vector()[v2d] = scalar_field
    W = dolfin.VectorFunctionSpace(mesh_fenics, "DG", 0)
    grad_fn = dolfin.project(dolfin.grad(fn), W)
    grad_arr = grad_fn.vector()[:].reshape(-1, 3)
    norms = np.linalg.norm(grad_arr, axis=1, keepdims=True)
    return grad_arr / np.maximum(norms, 1e-12)


def solve_traject_dist_fenics(mesh_fenics, T_field, bc_zero_idx,
                               field_name="d", flux_sign=1.0):
    """Trajectory distance via normal equations: ∫(T·∇d)(T·∇v)dx = ∫(T·∇v)dx.
    BC facets found by distance to bc_zero_idx node positions,
    not subset matching — handles Steiner points correctly."""
    W = dolfin.VectorFunctionSpace(mesh_fenics, "DG", 0)
    T_fn = dolfin.Function(W)
    T_fn.vector()[:] = (flux_sign * T_field).ravel()

    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)

    # use centroid distance to bc node positions rather than subset matching
    bc_pts = mesh_fenics.coordinates()[bc_zero_idx]
    bc_tree = cKDTree(bc_pts)
    # estimate a reasonable radius: mean edge length at bc nodes
    radius = 3.0  # mm — generous enough to catch nearby facets

    n_marked = 0
    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)
        dist, _ = bc_tree.query(centroid)
        if dist < radius:
            mf[facet] = 1
            n_marked += 1

    print(f"[{field_name}] BC facets marked: {n_marked}")
    if n_marked == 0:
        raise ValueError(
            f"[{field_name}] No BC facets found within {radius}mm of "
            f"{len(bc_zero_idx)} BC nodes. Check ridge node indices."
        )

    bc = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    d, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a = (dolfin.dot(T_fn, dolfin.grad(d)) *
         dolfin.dot(T_fn, dolfin.grad(v)) * dolfin.dx)
    L = dolfin.dot(T_fn, dolfin.grad(v)) * dolfin.dx
    d_sol = dolfin.Function(V)
    dolfin.solve(a == L, d_sol, bc)
    v2d = dolfin.vertex_to_dof_map(V)
    field = np.asarray(d_sol.vector()[v2d])
    print(f"[{field_name}] range=({np.nanmin(field):.4f}, {np.nanmax(field):.4f})")
    return field


# ---------------------------------------------------------------------------
# ab — apex to base
# ---------------------------------------------------------------------------

def _compute_ab(mesh_fenics, apex_xyz, base_points,
                patch_radius=5.0, base_radius=4.0):
    base_tree = cKDTree(base_points)
    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    n_apex, n_base = 0, 0
    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)
        if np.linalg.norm(centroid - apex_xyz) < patch_radius:
            mf[facet] = 1
            n_apex += 1
        elif base_tree.query(centroid)[0] < base_radius:
            mf[facet] = 2
            n_base += 1
    print(f"ab facets: apex={n_apex}, base={n_base}")
    if n_apex == 0 or n_base == 0:
        raise ValueError(f"[ab] No facets matched (apex={n_apex}, base={n_base}). "
                         "Try increasing patch_radius/base_radius.")

    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    bc0 = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    bc1 = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 2)
    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L = dolfin.Constant(0.0) * v * dolfin.dx
    u_sol = dolfin.Function(V)
    dolfin.solve(a == L, u_sol, [bc0, bc1])
    v2d = dolfin.vertex_to_dof_map(V)
    field = clip_field(np.asarray(u_sol.vector()[v2d]), "ab")
    print(f"[ab] range=({field.min():.4f}, {field.max():.4f})")
    return field


def compute_ab(mesh_fenics, apex_xyz, base_points,
               tag_dir, case_id, ds_frame,
               patch_radius=5.0, base_radius=4.0):
    path = field_path(tag_dir, case_id, ds_frame, "ab")
    return load_or_compute(path, _compute_ab, mesh_fenics, apex_xyz,
                           base_points, patch_radius, base_radius)


# ---------------------------------------------------------------------------
# tm_ep — transmural for EP heterogeneity
# ---------------------------------------------------------------------------

def _compute_tm_ep(mesh_fenics, epi_surface, lvendo_surface,
                   rvendo_freewall_surface, septal_patch_surface):
    """epi + RV septum = 0, LV endo = 1, RV free wall = 1."""
    surfaces = {
        "epi":    (epi_surface,              1),
        "septal": (septal_patch_surface,     1),  # RV septum -> epi (tm=0)
        "lvendo": (lvendo_surface,           2),
        "rvendo": (rvendo_freewall_surface,  3),
    }
    mf, counts = classify_by_surface_distance(mesh_fenics, surfaces)
    print(f"tm_ep facets: epi={counts['epi']}, septal={counts['septal']} (->0), "
          f"lvendo={counts['lvendo']}, rvendo={counts['rvendo']}")

    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    bc_epi = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    bc_lv  = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 2)
    bc_rv  = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 3)
    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L = dolfin.Constant(0.0) * v * dolfin.dx
    u_sol = dolfin.Function(V)
    dolfin.solve(a == L, u_sol, [bc_epi, bc_lv, bc_rv])
    v2d = dolfin.vertex_to_dof_map(V)
    field = clip_field(np.asarray(u_sol.vector()[v2d]), "tm_ep")
    print(f"[tm_ep] range=({field.min():.4f}, {field.max():.4f})")
    return field


def compute_tm_ep(mesh_fenics, epi_surface, lvendo_surface,
                  rvendo_freewall_surface, septal_patch_surface,
                  tag_dir, case_id, ds_frame):
    path = field_path(tag_dir, case_id, ds_frame, "tm_ep")
    return load_or_compute(path, _compute_tm_ep, mesh_fenics, epi_surface,
                           lvendo_surface, rvendo_freewall_surface,
                           septal_patch_surface)


# ---------------------------------------------------------------------------
# rvlv — transventricular (Cobiveco Laplace)
# ---------------------------------------------------------------------------

def _compute_rvlv(mesh_fenics, lvendo_surface, rvendo_freewall_surface,
                   septal_patch_surface, epi_surface):
    """LV endo=0, RV endo (free wall + septal surface)=1, epi=Neumann.
    0.5 isosurface falls naturally at mid-septum."""
    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    counts = {"lvendo": 0, "rvendo": 0, "septal": 0, "epi": 0}

    surfaces = {
        "lvendo": (lvendo_surface,           1),  # LV=0
        "rvendo": (rvendo_freewall_surface,  2),  # RV=1
        "septal": (septal_patch_surface,     2),  # RV=1
        "epi":    (epi_surface,              0),  # Neumann
    }

    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)

        best_name, best_dist = None, np.inf
        for name, (surf, _) in surfaces.items():
            cell_id, closest_pt = surf.find_closest_cell(
                centroid, return_closest_point=True
            )
            d = np.linalg.norm(centroid - closest_pt)
            if d < best_dist:
                best_dist, best_name = d, name

        mf[facet] = surfaces[best_name][1]
        counts[best_name] += 1

    print(f"rvlv facets: lvendo={counts['lvendo']} (->0), "
          f"rvendo={counts['rvendo']} (->1), septal={counts['septal']} (->1), "
          f"epi={counts['epi']} (Neumann)")

    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    bc_lv = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    bc_rv = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 2)

    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L = dolfin.Constant(0.0) * v * dolfin.dx
    u_sol = dolfin.Function(V)
    dolfin.solve(a == L, u_sol, [bc_lv, bc_rv])
    v2d = dolfin.vertex_to_dof_map(V)
    field = clip_field(np.asarray(u_sol.vector()[v2d]), "rvlv")
    print(f"[rvlv] range=({field.min():.4f}, {field.max():.4f})")
    return field


def compute_rvlv(mesh_fenics, lvendo_surface, rvendo_freewall_surface,
                  septal_patch_surface, epi_surface,
                  tag_dir, case_id, ds_frame):
    path = field_path(tag_dir, case_id, ds_frame, "rvlv")
    return load_or_compute(path, _compute_rvlv, mesh_fenics,
                           lvendo_surface, rvendo_freewall_surface,
                           septal_patch_surface, epi_surface)

def compute_rvlv_ep(points, ordered_septal_loop, lv_surface, rv_surface):
    """LV-to-RV coordinate via projection onto the septal normal direction.
    Geometric approximation — used for visualisation/EP purposes only.
    The Cobiveco Laplace rvlv (compute_rvlv) should be used for rt and
    mid-septum identification."""
    # fit plane to septal loop via PCA — normal = smallest eigenvector
    loop_centred = ordered_septal_loop - ordered_septal_loop.mean(axis=0)
    _, _, vt = np.linalg.svd(loop_centred, full_matrices=False)
    septal_normal = vt[-1]

    # orient so normal points from LV toward RV
    lv_centroid = lv_surface.points.mean(axis=0)
    rv_centroid = rv_surface.points.mean(axis=0)
    lv_to_rv = rv_centroid - lv_centroid
    if np.dot(septal_normal, lv_to_rv) < 0:
        septal_normal = -septal_normal

    sep_pt = ordered_septal_loop.mean(axis=0)
    proj = np.dot(points - sep_pt, septal_normal)
    rvlv_ep = (proj - proj.min()) / (proj.max() - proj.min())
    rvlv_ep = np.clip(rvlv_ep, 0.0, 1.0)

    print(f"[rvlv_ep] septal normal={septal_normal}, "
          f"range=({rvlv_ep.min():.4f}, {rvlv_ep.max():.4f})")
    return rvlv_ep, septal_normal

# ---------------------------------------------------------------------------
# Mid-septum node identification (Cobiveco method)
# ---------------------------------------------------------------------------

def find_mid_septum_nodes(rvlv_field, tets, n_points):
    """Mid-septum = nodes shared between LV cells (rvlv<0.5) and RV cells
    (rvlv>=0.5). Equivalent to Cobiveco's intersect(cells(LV), cells(RV))."""
    # tighter thresholds to get a cleaner septal boundary
    rvlv_per_cell = rvlv_field[tets].mean(axis=1)
    lv_cells = set(np.where(rvlv_per_cell < 0.45)[0])
    rv_cells = set(np.where(rvlv_per_cell > 0.55)[0])
    # rvlv_per_cell = rvlv_field[tets].mean(axis=1)
    # lv_cells = set(np.where(rvlv_per_cell < 0.5)[0])
    # rv_cells = set(np.where(rvlv_per_cell >= 0.5)[0])

    node_to_cells = {i: [] for i in range(n_points)}
    for c_idx, tet in enumerate(tets):
        for node in tet:
            node_to_cells[node].append(c_idx)

    mid_sept_idx = np.array([
        node for node, cs in node_to_cells.items()
        if any(c in lv_cells for c in cs) and
           any(c in rv_cells for c in cs)
    ])
    print(f"Mid-septum nodes: {len(mid_sept_idx)}")
    return mid_sept_idx


# ---------------------------------------------------------------------------
# tm_cobiveco — transmural for rt computation
# ---------------------------------------------------------------------------

def classify_tm_cobiveco_boundary_facets(mesh_fenics, epi_surface, lvendo_surface,
                                          rvendo_freewall_surface, septal_patch_surface):
    """epi=marker1(->0), septal+lvendo+rvendo=marker2(->1).
    Septal surface is endo-like here (opposite to tm_ep) so the Laplace
    produces ~0 at mid-septum, grading to 1 on both endo faces."""
    surfaces = {
        "epi":    (epi_surface,              1),
        "septal": (septal_patch_surface,     2),
        "lvendo": (lvendo_surface,           2),
        "rvendo": (rvendo_freewall_surface,  2),
    }
    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    counts = {k: 0 for k in surfaces}

    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)

        best_label, best_dist, best_name = 0, np.inf, None
        for name, (surf, label) in surfaces.items():
            cell_id, closest_pt = surf.find_closest_cell(
                centroid, return_closest_point=True
            )
            d = np.linalg.norm(centroid - closest_pt)
            if d < best_dist:
                best_dist, best_label, best_name = d, label, name

        mf[facet] = best_label
        counts[best_name] += 1

    print(f"tm_cobiveco facets: epi={counts['epi']} (->0), "
          f"septal={counts['septal']} (->1), lvendo={counts['lvendo']}, "
          f"rvendo={counts['rvendo']}")
    return mf


def _compute_tm_cobiveco(mesh_fenics, epi_surface, lvendo_surface,
                          rvendo_freewall_surface, septal_patch_surface,
                          mid_sept_idx):
    print("Computing tm_cobiveco...")
    mf = classify_tm_cobiveco_boundary_facets(
        mesh_fenics, epi_surface, lvendo_surface,
        rvendo_freewall_surface, septal_patch_surface
    )

    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    v2d = dolfin.vertex_to_dof_map(V)
    bc_epi  = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    bc_endo = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 2)

    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a_form = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L_form = dolfin.Constant(0.0) * v * dolfin.dx

    # assemble_system applies BCs symmetrically (rows AND columns)
    A, b = dolfin.assemble_system(a_form, L_form, [bc_epi, bc_endo])

    # mid-septum interior nodes -> 0 via DOF surgery on top
    mid_sept_dofs = np.array(v2d[mid_sept_idx], dtype=np.intc)
    A.ident(mid_sept_dofs)
    for dof in mid_sept_dofs:
        b[dof] = 0.0

    u_sol = dolfin.Function(V)
    dolfin.solve(A, u_sol.vector(), b)
    field = clip_field(np.asarray(u_sol.vector()[v2d]), "tm_cobiveco")
    print(f"[tm_cobiveco] range=({field.min():.4f}, {field.max():.4f})")
    return field


def compute_tm_cobiveco(mesh_fenics, epi_surface, lvendo_surface,
                         rvendo_freewall_surface, septal_patch_surface,
                         mid_sept_idx, tag_dir, case_id, ds_frame):
    path = field_path(tag_dir, case_id, ds_frame, "tm_cobiveco")
    return load_or_compute(path, _compute_tm_cobiveco, mesh_fenics,
                           epi_surface, lvendo_surface, rvendo_freewall_surface,
                           septal_patch_surface, mid_sept_idx)


# ---------------------------------------------------------------------------
# aprt — posterior to anterior
# ---------------------------------------------------------------------------

def compute_aprt(points, ab_axis, ordered_septal_loop):
    loop_centred = ordered_septal_loop - ordered_septal_loop.mean(axis=0)
    _, _, vt = np.linalg.svd(loop_centred, full_matrices=False)
    septal_normal = vt[-1]
    lv_to_rv_hint = np.array([1.0, 0.0, 0.0])
    if np.dot(septal_normal, lv_to_rv_hint) < 0:
        septal_normal = -septal_normal

    pa_direction = np.cross(ab_axis, septal_normal)
    pa_direction = pa_direction / np.linalg.norm(pa_direction)
    pa_direction = -pa_direction

    proj = np.dot(points, pa_direction)
    aprt = (proj - proj.min()) / (proj.max() - proj.min())
    aprt = np.clip(aprt, 0.0, 1.0)
    print(f"[aprt] range=({aprt.min():.4f}, {aprt.max():.4f})")
    return aprt, pa_direction, septal_normal


# ---------------------------------------------------------------------------
# rt — rotational (Cobiveco)
# ---------------------------------------------------------------------------

def find_ridge_nodes_from_septal_loop(ordered_septal_loop, points, epi_idx,
                                       pa_direction, junction_radius=5.0):
    """Split septal loop into posterior (aprt<=0.5) and anterior (aprt>0.5)
    halves, then find epi nodes within junction_radius of each half."""
    proj = np.dot(ordered_septal_loop, pa_direction)
    proj_norm = (proj - proj.min()) / (proj.max() - proj.min())
    post_loop_half = ordered_septal_loop[proj_norm <= 0.5]
    ant_loop_half = ordered_septal_loop[proj_norm > 0.5]

    epi_pts = points[epi_idx]

    def half_to_nodes(loop_half):
        tree = cKDTree(loop_half)
        dist, _ = tree.query(epi_pts)
        return epi_idx[np.where(dist < junction_radius)[0]]

    post_ridge_idx = half_to_nodes(post_loop_half)
    ant_ridge_idx  = half_to_nodes(ant_loop_half)
    print(f"Posterior ridge: {len(post_loop_half)} loop pts, "
          f"{len(post_ridge_idx)} mesh nodes")
    print(f"Anterior ridge:  {len(ant_loop_half)} loop pts, "
          f"{len(ant_ridge_idx)} mesh nodes")
    return post_ridge_idx, ant_ridge_idx

def compute_ridge_laplace(mesh_fenics, points, epi_idx, mid_sept_idx,
                           epi_surface):
    """Solve Laplace with:
      - septal ridge nodes (mid_sept_idx) = 1
      - all other epicardial nodes = 0
    V_Sept = nodes where this field > 0.5
    V_Free = nodes where this field <= 0.5
    """
    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    v2d = dolfin.vertex_to_dof_map(V)

    # classify boundary facets
    # epi = 0, except where close to mid-septum nodes = 1
    sept_pts = points[mid_sept_idx]
    sept_tree = cKDTree(sept_pts)

    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    n_epi, n_sept = 0, 0
    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        coords = np.array([mesh_fenics.coordinates()[v]
                           for v in facet.entities(0)])
        centroid = coords.mean(axis=0)
        # classify by nearest surface
        cell_id, closest_epi = epi_surface.find_closest_cell(
            centroid, return_closest_point=True
        )
        d_epi = np.linalg.norm(centroid - closest_epi)
        d_sept, _ = sept_tree.query(centroid)
        if d_sept < d_epi and d_sept < 3.0:
            mf[facet] = 2  # septal ridge = 1
            n_sept += 1
        elif d_epi < 3.0:
            mf[facet] = 1  # epi = 0
            n_epi += 1

    print(f"ridge Laplace facets: epi={n_epi} (->0), sept={n_sept} (->1)")

    bc_epi  = dolfin.DirichletBC(V, dolfin.Constant(0.0), mf, 1)
    bc_sept = dolfin.DirichletBC(V, dolfin.Constant(1.0), mf, 2)

    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L = dolfin.Constant(0.0) * v * dolfin.dx
    u_sol = dolfin.Function(V)
    dolfin.solve(a == L, u_sol, [bc_epi, bc_sept])

    ridge_field = np.asarray(u_sol.vector()[v2d])
    sept_mask = ridge_field > 0.5

    print(f"ridge Laplace range=({ridge_field.min():.4f}, {ridge_field.max():.4f})")
    print(f"V_Sept={sept_mask.sum()} nodes, V_Free={(~sept_mask).sum()} nodes")
    return ridge_field, sept_mask

def _compute_rt(mesh_fenics, points, tets, epi_idx, lvendo_idx, rvendo_idx,
                rvlv_field, ordered_septal_loop, pa_direction,
                mid_sept_idx, epi_surface, verbose=True):

    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)
    surface = grid.extract_surface()

    # ridge nodes
    proj = np.dot(ordered_septal_loop, pa_direction)
    proj_norm = (proj - proj.min()) / (proj.max() - proj.min())
    post_loop_half = ordered_septal_loop[proj_norm <= 0.5]
    ant_loop_half  = ordered_septal_loop[proj_norm >  0.5]

    all_boundary_idx = np.unique(np.concatenate([epi_idx, lvendo_idx, rvendo_idx]))
    all_boundary_pts = points[all_boundary_idx]

    dist_post, _ = cKDTree(post_loop_half).query(all_boundary_pts)
    dist_ant,  _ = cKDTree(ant_loop_half).query(all_boundary_pts)

    post_ridge_idx = all_boundary_idx[dist_post < 5.0]
    ant_ridge_idx  = all_boundary_idx[dist_ant  < 5.0]
    print(f"Posterior ridge: {len(post_ridge_idx)} nodes, "
          f"Anterior ridge: {len(ant_ridge_idx)} nodes")

    if verbose:
        p = pv.Plotter()
        p.add_mesh(surface, color='lightgray', opacity=0.3)
        p.add_mesh(pv.PolyData(ordered_septal_loop), color='white',
                    point_size=5, render_points_as_spheres=True, label='Septal loop')
        p.add_mesh(pv.PolyData(points[post_ridge_idx]), color='blue',
                    point_size=8, render_points_as_spheres=True, label='Posterior ridge')
        p.add_mesh(pv.PolyData(points[ant_ridge_idx]), color='red',
                    point_size=8, render_points_as_spheres=True, label='Anterior ridge')
        p.add_legend()
        p.add_text("CHECK 1: posterior (blue) and anterior (red) ridges", font_size=11)
        p.show()

    # ridge Laplace -> V_Sept mask
    ridge_field, sept_mask = compute_ridge_laplace(
        mesh_fenics, points, epi_idx, mid_sept_idx, epi_surface
    )

    if verbose:
        g = grid.copy()
        g['ridge_laplace'] = ridge_field
        g['sept_mask'] = sept_mask.astype(float)
        p = pv.Plotter(shape=(1, 2))
        p.subplot(0, 0)
        p.add_mesh(g.clip(normal='x'), scalars='ridge_laplace',
                    cmap='viridis', show_edges=False)
        p.add_text("ridge Laplace\nsept ridge=1, epi=0", font_size=10)
        p.subplot(0, 1)
        p.add_mesh(g, scalars='sept_mask', cmap='RdBu_r', show_edges=False)
        p.add_text("V_Sept (red) vs V_Free (blue)", font_size=10)
        p.link_views()
        p.show()

    # Laplace: posterior=0, anterior=1
    V = dolfin.FunctionSpace(mesh_fenics, "CG", 1)
    v2d = dolfin.vertex_to_dof_map(V)
    u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
    a_form = dolfin.dot(dolfin.grad(u), dolfin.grad(v)) * dolfin.dx
    L_form = dolfin.Constant(0.0) * v * dolfin.dx
    A, b = dolfin.assemble_system(a_form, L_form)

    post_dofs = np.array(v2d[post_ridge_idx], dtype=np.intc)
    ant_dofs  = np.array(v2d[ant_ridge_idx],  dtype=np.intc)
    A.ident(post_dofs)
    for dof in post_dofs:
        b[dof] = 0.0
    A.ident(ant_dofs)
    for dof in ant_dofs:
        b[dof] = 1.0

    u_sol = dolfin.Function(V)
    dolfin.solve(A, u_sol.vector(), b)
    d_r = np.asarray(u_sol.vector()[v2d])
    print(f"[rt] d_r range=({d_r.min():.4f}, {d_r.max():.4f})")

    if verbose:
        g = grid.copy()
        g['d_r'] = d_r
        origin = points.mean(axis=0)
        p = pv.Plotter(shape=(1, 2))
        p.subplot(0, 0)
        p.add_mesh(g, scalars='d_r', cmap='RdBu_r', show_edges=False, clim=[0, 1])
        p.add_text("d_r — post=0, ant=1", font_size=10)
        p.subplot(0, 1)
        p.add_mesh(g.clip(normal=[0, 0, 1], origin=origin.tolist()),
                    scalars='d_r', cmap='RdBu_r', show_edges=False, clim=[0, 1])
        p.add_text("d_r cross section", font_size=10)
        p.link_views()
        p.show()

    # eqs 41-42
    rt = np.where(sept_mask,
                  2/3 + (1/3) * (1 - d_r),
                  (2/3) * d_r)
    rt = np.clip(rt, 0.0, 1.0)

    if verbose:
        g = grid.copy()
        g['rt'] = rt
        origin = points.mean(axis=0)
        p = pv.Plotter(shape=(1, 2))
        p.subplot(0, 0)
        p.add_mesh(g, scalars='rt', cmap='RdBu_r', show_edges=False, clim=[0, 1])
        p.add_text("rt — posterior(0) septum(1)", font_size=10)
        p.subplot(0, 1)
        p.add_mesh(g.clip(normal=[0, 0, 1], origin=origin.tolist()),
                    scalars='rt', cmap='RdBu_r', show_edges=False, clim=[0, 1])
        p.add_text("rt cross section", font_size=10)
        p.link_views()
        p.show()

    print(f"[rt] final range=({rt.min():.4f}, {rt.max():.4f})")
    return rt


def compute_rt(mesh_fenics, points, tets, epi_idx, lvendo_idx, rvendo_idx,
               rvlv_field, ordered_septal_loop, pa_direction,
               mid_sept_idx, epi_surface,
               tag_dir, case_id, ds_frame, verbose=True):
    path = field_path(tag_dir, case_id, ds_frame, "rt")
    if os.path.exists(path) and not verbose:
        print(f"Loading cached: {os.path.basename(path)}")
        return np.load(path)
    result = _compute_rt(mesh_fenics, points, tets, epi_idx, lvendo_idx,
                          rvendo_idx, rvlv_field, ordered_septal_loop,
                          pa_direction, mid_sept_idx, epi_surface, verbose)
    np.save(path, result)
    print(f"Saved: {os.path.basename(path)}")
    return result

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def visualise_coordinate_fields(grid, ab_axis, ab_field, tm_ep_field,
                                  tm_cobiveco_field, rvlv_ep_field, rvlv_field,
                                  aprt_field, rt_field, clip_normal='x'):
    grid = grid.copy()
    grid["ab"] = ab_field
    grid["tm_ep"] = tm_ep_field
    grid["tm_cobiveco"] = tm_cobiveco_field
    grid["rvlv_ep"] = rvlv_ep_field
    grid["rvlv"] = rvlv_field
    grid["aprt"] = aprt_field
    grid["rt"] = rt_field

    clipped = grid.clip(normal=clip_normal)
    origin = np.array(grid.points).mean(axis=0)
    clipped_ab = grid.clip(normal=ab_axis.tolist(), origin=origin.tolist())

    plotter = pv.Plotter(shape=(1, 7))

    plotter.subplot(0, 0)
    plotter.add_mesh(grid, scalars='ab', cmap='viridis', show_edges=False)
    plotter.add_text("ab\napex(0) base(1)", font_size=10)

    plotter.subplot(0, 1)
    plotter.add_mesh(clipped, scalars='tm_ep', cmap='viridis', show_edges=False)
    plotter.add_text("tm_ep\nepi(0) endo(1)\nseptum->epi", font_size=10)

    plotter.subplot(0, 2)
    plotter.add_mesh(clipped, scalars='tm_cobiveco', cmap='viridis', show_edges=False)
    plotter.add_text("tm_cobiveco\nepi+midsept(0)\nendo(1)", font_size=10)

    plotter.subplot(0, 3)
    plotter.add_mesh(grid, scalars='rvlv_ep', cmap='RdBu_r', show_edges=False)
    plotter.add_text("rvlv_ep\nLV(0) RV(1)\n(projection)", font_size=10)

    plotter.subplot(0, 4)
    plotter.add_mesh(grid, scalars='rvlv', cmap='RdBu_r', show_edges=False)
    plotter.add_text("rvlv\nLV(0) RV(1)\n(Cobiveco Laplace)", font_size=10)

    plotter.subplot(0, 5)
    plotter.add_mesh(grid, scalars='aprt', cmap='RdBu_r', show_edges=False)
    plotter.add_text("aprt\nposterior(0)\nanterior(1)", font_size=10)

    plotter.subplot(0, 6)
    plotter.add_mesh(clipped_ab, scalars='rt', cmap='RdBu_r',
                      show_edges=False, clim=[0, 1])
    plotter.add_text("rt\nposterior(0)\nseptum(1)", font_size=10)

    plotter.link_views()
    plotter.show()

# ---------------------------------------------------------------------------
# Save all coordinate fields back into the mesh XDMF/H5
# ---------------------------------------------------------------------------

def save_fields_to_xdmf(xdmf_path, points, tets, field_dict):
    """Write points/cells plus all UVC point_data fields to a new XDMF+H5 pair.

    Args:
        xdmf_path (str): path to the *original* mesh xdmf (used to derive the
                          output filename).
        points (array): (n_points, 3) mesh vertex coordinates.
        tets (array): (n_cells, 4) tetrahedral connectivity.
        field_dict (dict): name -> (n_points,) array, e.g.
                           {"ab": ab_field, "tm_ep": tm_ep_field, ...}
    """
    out_path = xdmf_path.replace(".xdmf", "_with_fields.xdmf")

    for name, field in field_dict.items():
        if len(field) != len(points):
            raise ValueError(
                f"Field '{name}' has {len(field)} values, expected {len(points)} "
                f"(one per mesh vertex)"
            )

    mesh_out = meshio.Mesh(
        points=points,
        cells=[("tetra", tets)],
        point_data=field_dict,
    )
    meshio.write(out_path, mesh_out)
    print(f"Saved mesh + fields to {out_path} "
          f"(+ {out_path.replace('.xdmf', '.h5')})")
    return out_path

# ---------------------------------------------------------------------------
# Build a combined boundary marker array for voxelise.py (LV/RV endo labels)
# ---------------------------------------------------------------------------

def build_boundary_markers(n_points, lvendo_idx, rvendo_idx, septal_patch,
                            points, lv_endo_marker=1, rv_endo_marker=2):
    """Per-vertex integer array: 1 = LV endo, 2 = RV endo (free wall + septal
    RV-facing surface), 0 = everything else (epicardium, interior)."""
    markers = np.zeros(n_points, dtype=int)
    markers[lvendo_idx] = lv_endo_marker
    markers[rvendo_idx] = rv_endo_marker

    # rvendo_idx from tag_boundary_nodes may already include septal RV-facing
    # nodes; if septal_patch nodes aren't captured there, map them in too via
    # nearest-neighbour onto the mesh vertices
    tree = cKDTree(points)
    _, septal_node_idx = tree.query(septal_patch.points, k=1)
    markers[septal_node_idx] = rv_endo_marker

    print(f"boundary_markers: LV endo={ (markers == lv_endo_marker).sum() }, "
          f"RV endo={ (markers == rv_endo_marker).sum() }, "
          f"unmarked={ (markers == 0).sum() }")
    return markers


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from boundary_tagging import get_ds_frame, tag_boundary_nodes, extract_septal_loop
    from find_valve_rings import identify_valve_rings
    from apex_base_detection import find_basal_ring, find_apex_patch

    case_id = "POP-HT_01-08"
    diastasis_csv = "diastasis_results_popht.csv"
    ds_frame = get_ds_frame(diastasis_csv, case_id)
    print(f"{case_id}: DS frame {ds_frame}")

    xdmf_path = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        f"{case_id}/{case_id}_DS_frame{ds_frame:03d}.xdmf"
    )
    vtk_dir = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
        f"{case_id}/{case_id}/vtk-meshes"
    )
    tag_dir = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        f"{case_id}/boundary_tags"
    )
    os.makedirs(tag_dir, exist_ok=True)

    # load mesh
    meshio_mesh = meshio.read(xdmf_path)
    mesh_fenics = load_dolfin_mesh(xdmf_path)
    check_vertex_consistency(mesh_fenics, meshio_mesh.points)
    tets = meshio_mesh.cells_dict["tetra"]
    points = meshio_mesh.points

    # load biv-me surfaces
    epi = pv.read(f"{vtk_dir}/{case_id}_EPICARDIAL_{ds_frame:03d}.vtk")
    lv  = pv.read(f"{vtk_dir}/{case_id}_LV_ENDOCARDIAL_{ds_frame:03d}.vtk")
    rv  = pv.read(f"{vtk_dir}/{case_id}_RV_ENDOCARDIAL_{ds_frame:03d}.vtk")

    # RV septal split
    ordered_septal_loop, _ = extract_septal_loop(rv.points)
    septal_patch, freewall_patch = extract_rv_septal_patch(rv, ordered_septal_loop)

    # boundary tags (recomputed fresh — node indices are mesh-specific)
    tags = tag_boundary_nodes(points, epi, lv, rv)
    epi_idx, lvendo_idx, rvendo_idx = tags["epi"], tags["lvendo"], tags["rvendo"]

    # apex / base
    septal_loop_centroid = ordered_septal_loop.mean(axis=0)
    lv_labelled, rv_labelled = identify_valve_rings(epi, lv, rv, septal_loop_centroid)
    base_points, basal_centroid = find_basal_ring(points, lv_labelled, rv_labelled)
    apex_idx, apex_node, ab_axis = find_apex_patch(
        points, lvendo_idx, epi_idx, basal_centroid
    )
    apex_xyz = points[apex_node]

    # coordinate solves — all cached
    ab_field = compute_ab(
        mesh_fenics, apex_xyz, base_points, tag_dir, case_id, ds_frame
    )

    tm_ep_field = compute_tm_ep(
        mesh_fenics, epi, lv, freewall_patch, septal_patch,
        tag_dir, case_id, ds_frame
    )

    # old geometric projection rvlv -> save as rvlv_ep
    rvlv_ep_field, septal_normal = compute_rvlv_ep(
        points, ordered_septal_loop, lv, rv
    )
    np.save(field_path(tag_dir, case_id, ds_frame, "rvlv_ep"), rvlv_ep_field)

    # Cobiveco Laplace rvlv -> save as rvlv (used for rt and mid-septum)
    rvlv_field = compute_rvlv(
        mesh_fenics, lv, freewall_patch, septal_patch, epi,
        tag_dir, case_id, ds_frame
    )
    mid_sept_idx = find_mid_septum_nodes(rvlv_field, tets, len(points))

    tm_cobiveco_field = compute_tm_cobiveco(
        mesh_fenics, epi, lv, freewall_patch, septal_patch, mid_sept_idx,
        tag_dir, case_id, ds_frame
    )

    aprt_field, pa_direction, septal_normal = compute_aprt(
        points, ab_axis, ordered_septal_loop
    )
    np.save(field_path(tag_dir, case_id, ds_frame, "aprt"), aprt_field)

    rt_field = compute_rt(
        mesh_fenics, points, tets, epi_idx, lvendo_idx, rvendo_idx,
        rvlv_field, ordered_septal_loop, pa_direction,
        mid_sept_idx, epi,
        tag_dir, case_id, ds_frame, verbose=False
    )

    boundary_markers = build_boundary_markers(
        len(points), lvendo_idx, rvendo_idx, septal_patch, points
    )

    all_fields = {
        "ab": ab_field,
        "tm_ep": tm_ep_field,
        "tm_cobiveco": tm_cobiveco_field,
        "rvlv_ep": rvlv_ep_field,
        "rvlv": rvlv_field,
        "aprt": aprt_field,
        "rt": rt_field,
        "boundary_markers": boundary_markers,
    }
    save_fields_to_xdmf(xdmf_path, points, tets, all_fields)

    np.save(field_path(tag_dir, case_id, ds_frame, "cardiac_axes"), {
        "ab_axis": ab_axis,
        "septal_normal": septal_normal,
        "pa_direction": pa_direction,
        "apex_xyz": apex_xyz,
        "basal_centroid": basal_centroid,
    })

    # visualise all fields
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)
    visualise_coordinate_fields(grid, ab_axis, ab_field, tm_ep_field,
                                tm_cobiveco_field, rvlv_ep_field, rvlv_field,
                                aprt_field, rt_field)
