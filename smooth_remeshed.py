"""
Post-Remesh Boundary Smoothing for Blender
==========================================

Workflow
--------
1. Read ``cut_plane.json`` (written by bisect_head_torso.py) to obtain the
   cut-plane's world-space geometry and the margin factor.
2. Import the remeshed PLY into a fresh Blender scene.
3. Re-select the boundary band by **vertex position** (distance from the cut
   plane), not by vertex index — so it works correctly even though remeshing
   changes the vertex count and indices.
4. Apply iterative Laplacian smoothing to only those vertices.
5. Check for self-intersections using the 3D Print Toolbox addon.
   If intersections are found, repeat smoothing (up to MAX_SMOOTH_ROUNDS
   times) until the mesh is clean or the limit is reached.
6. Export the smoothed mesh as PLY.

Usage
-----
    blender --background --python smooth_remeshed.py
    blender --background file.blend --python smooth_remeshed.py
"""

import json
import math
import os

import bmesh
import bpy
import mathutils

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

WORK_DIR: str = "/Users/antonhoyer/Documents/git-repositories/head_bisection"

# Path to the JSON written by bisect_head_torso.py.
CUT_PLANE_JSON: str = os.path.join(WORK_DIR, "cut_plane.json")

# Remeshed mesh to import (used when the JSON entry has no "remeshed_ply" key).
DEFAULT_REMESHED_PLY: str = os.path.join(WORK_DIR, "mesh_in_remeshed.ply")

# Output path for the smoothed mesh (used when the JSON entry has no "smoothed_ply" key).
DEFAULT_SMOOTHED_PLY: str = os.path.join(WORK_DIR, "mesh_smoothed.ply")

# Smooth iterations passed to bpy.ops.mesh.vertices_smooth (the repeat count).
# Equivalent to pressing Smooth N times in Blender. Higher = smoother seam.
SMOOTH_ITERATIONS: int = 10

# Smooth factor passed to bpy.ops.mesh.vertices_smooth (0.0–1.0).
# Identical to the factor slider in Blender's Smooth operator. 0.5 is standard.
SMOOTH_FACTOR: float = 0.5

# Maximum number of smoothing rounds before giving up on intersection removal.
# Each round applies SMOOTH_ITERATIONS smooth passes.
MAX_SMOOTH_ROUNDS: int = 20


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def clear_scene() -> None:
    """Delete all objects in the current scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_ply(filepath: str) -> bpy.types.Object:
    """Import a PLY file and return the newly created mesh object."""
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "ply_import"):
        bpy.ops.wm.ply_import(filepath=filepath)
    else:
        bpy.ops.import_mesh.ply(filepath=filepath)
    after = set(bpy.data.objects)
    new_objs = after - before
    if not new_objs:
        raise RuntimeError(f"No object was created when importing '{filepath}'")
    return new_objs.pop()


def select_boundary_vertices(
    mesh_obj: bpy.types.Object,
    center_world: list,
    normal_world: list,
    margin_factor: float,
) -> int:
    """
    Select vertices that lie within the boundary band around the cut plane.

    Uses the same distance-from-plane logic as bisect_head_torso.py:
    the signed distance along the cut normal must be in [-tol, margin],
    where margin = margin_factor * bbox_diagonal (recomputed from the
    remeshed mesh so it is valid regardless of vertex count changes).

    Returns the number of vertices selected.
    """
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh = mesh_obj.data
    center_ws = mathutils.Vector(center_world)
    normal_ws = mathutils.Vector(normal_world).normalized()

    # Transform plane geometry to mesh local space
    inv = mesh_obj.matrix_world.inverted()
    center_ls = inv @ center_ws
    normal_ls = (inv.to_3x3().transposed() @ normal_ws).normalized()

    # Recompute bbox diagonal in local space (same as bisect_head_torso.py)
    bbox_min = mathutils.Vector((math.inf,) * 3)
    bbox_max = mathutils.Vector((-math.inf,) * 3)
    for v in mesh.vertices:
        for i in range(3):
            if v.co[i] < bbox_min[i]:
                bbox_min[i] = v.co[i]
            if v.co[i] > bbox_max[i]:
                bbox_max[i] = v.co[i]
    bbox_diag_ls = (bbox_max - bbox_min).length
    margin_ls = bbox_diag_ls * margin_factor

    # Deselect all, then select the boundary band
    for v in mesh.vertices:
        v.select = False

    count = 0
    for v in mesh.vertices:
        dist = (v.co - center_ls).dot(normal_ls)
        # [−tol, margin]: same tolerances as bisect_head_torso.select_boundary_vertices
        if -margin_ls * 0.01 <= dist <= margin_ls:
            v.select = True
            count += 1

    mesh.update()
    return count


def smooth_selected(
    mesh_obj: bpy.types.Object,
    iterations: int,
    factor: float,
    center_world: list | None = None,
    normal_world: list | None = None,
) -> None:
    """
    Smooth selected vertices using bpy.ops.mesh.vertices_smooth — identical
    to pressing Smooth in Blender's Mesh > Vertices menu.  Runs in C, proven,
    no custom loop needed.  The center_world / normal_world arguments are
    accepted for API compatibility but not used here.
    """
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.vertices_smooth(factor=factor, repeat=iterations)
    bpy.ops.object.mode_set(mode="OBJECT")


def repair_intersections(mesh_obj: bpy.types.Object) -> None:
    """
    Resolve geometric self-intersections using Blender's Intersect (Self) operator.

    This is the scripting equivalent of:
      Edit Mode → Select All → Mesh → Faces → Intersect (Self)

    It computes the actual intersection lines between overlapping faces and
    splits them there, then dissolves any degenerate geometry left over.
    Smoothing alone cannot fix these — they require topology changes.
    """
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")

    # Select all faces so the intersect operator covers the whole mesh
    bpy.ops.mesh.select_all(action="SELECT")

    # Resolve self-intersections by cutting at intersection lines
    bpy.ops.mesh.intersect(mode="SELECT", use_self=True, use_separate=False)

    # Clean up: remove any zero-area / zero-length geometry created by the cut
    bpy.ops.mesh.dissolve_degenerate(threshold=1e-6)
    bpy.ops.mesh.remove_doubles(threshold=1e-6)

    bpy.ops.object.mode_set(mode="OBJECT")


# ─────────────────────────────────────────────────────────────────────────────
# Self-intersection check
# ─────────────────────────────────────────────────────────────────────────────


def _load_print3d_lib():
    """
    Return the ``bmesh_check_self_intersect_object`` callable from the
    3D Print Toolbox library, or None if unavailable.

    Blender 4.2+ ships the toolbox as an extension under
    <blender_user>/extensions/blender_org/print3d_toolbox/.
    Earlier versions install it as a legacy addon at
    <blender_user>/scripts/addons/object_print3d_utils/.
    """
    import sys
    import os

    candidates = [
        # Blender 4.2+ extension path
        os.path.join(
            os.path.expanduser("~"),
            "Library", "Application Support", "Blender", "4.4",
            "extensions", "blender_org",
        ),
        # Legacy addon path
        os.path.join(
            os.path.expanduser("~"),
            "Library", "Application Support", "Blender", "4.4",
            "scripts", "addons",
        ),
    ]

    for path in candidates:
        if path not in sys.path and os.path.isdir(path):
            sys.path.append(path)

    # Try extension package name first, then legacy addon name
    for module_name, func_name in [
        ("print3d_toolbox.lib", "bmesh_check_self_intersect_object"),
        ("object_print3d_utils.lib", "bmesh_check_self_intersect_object"),
    ]:
        try:
            import importlib
            mod = importlib.import_module(module_name)
            fn = getattr(mod, func_name, None)
            if callable(fn):
                return fn
        except ImportError:
            continue

    return None


def _count_intersections_bvh(mesh_obj: bpy.types.Object) -> int:
    """
    BVHTree-based fallback: count pairs of non-adjacent intersecting faces.
    Adjacent faces (sharing at least one vertex) are excluded to avoid
    false positives from normal mesh topology.
    """
    from mathutils.bvhtree import BVHTree

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    bvh = BVHTree.FromObject(eval_obj, depsgraph, epsilon=0.0)
    overlaps = bvh.overlap(bvh)

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.faces.ensure_lookup_table()

    count = 0
    for fi, fj in overlaps:
        if fi >= fj:
            continue
        verts_i = {v.index for v in bm.faces[fi].verts}
        verts_j = {v.index for v in bm.faces[fj].verts}
        if verts_i.isdisjoint(verts_j):
            count += 1

    bm.free()
    return count


def count_self_intersections(mesh_obj: bpy.types.Object) -> int:
    """
    Return the number of self-intersecting faces in *mesh_obj*.

    Calls ``bmesh_check_self_intersect_object`` from the 3D Print Toolbox
    library directly (no operator, no scene property parsing).
    Falls back to a BVHTree overlap check when the library is unavailable.

    Returns 0 when no intersections are found.
    """
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="OBJECT")

    check_fn = _load_print3d_lib()
    if check_fn is not None:
        try:
            intersecting_faces = check_fn(mesh_obj)
            return len(intersecting_faces)
        except Exception as exc:
            print(f"  bmesh_check_self_intersect_object failed ({exc}); using BVH fallback.")

    # ── BVH fallback ─────────────────────────────────────────────────────────
    return _count_intersections_bvh(mesh_obj)


def export_ply(mesh_obj: bpy.types.Object, filepath: str) -> str:
    """Export mesh_obj as PLY to filepath. Returns the path."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="OBJECT")

    if hasattr(bpy.ops.wm, "ply_export"):
        bpy.ops.wm.ply_export(
            filepath=filepath,
            export_selected_objects=True,
            apply_modifiers=True,
        )
    else:
        bpy.ops.export_mesh.ply(
            filepath=filepath,
            use_selection=True,
            use_mesh_modifiers=True,
        )
    return filepath


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    clear_scene()

    # ── Load cut-plane data ──────────────────────────────────────────────────
    if not os.path.isfile(CUT_PLANE_JSON):
        print(f"ERROR: cut_plane.json not found at '{CUT_PLANE_JSON}'")
        print("Run bisect_head_torso.py first to generate it.")
        return

    with open(CUT_PLANE_JSON, "r") as fh:
        planes = json.load(fh)
    if not isinstance(planes, list):
        planes = [planes]

    print(f"\n{'=' * 60}")
    print(f"Post-Remesh Boundary Smoothing  –  {len(planes)} entry/entries")
    print(f"{'=' * 60}")

    for entry in planes:
        mesh_name    = entry["mesh_name"]
        center       = entry["center_world"]
        normal       = entry["normal_world"]
        margin_f     = entry.get("margin_factor", 0.05)
        remeshed_ply = entry.get("remeshed_ply", DEFAULT_REMESHED_PLY)
        smoothed_ply = entry.get("smoothed_ply", DEFAULT_SMOOTHED_PLY)

        print(f"\n{'─' * 60}")
        print(f"  Mesh        : {mesh_name}")
        print(f"  Remeshed PLY: {remeshed_ply}")
        print(f"  Margin factor: {margin_f}")

        if not os.path.isfile(remeshed_ply):
            print(f"  [SKIP] Remeshed PLY not found: '{remeshed_ply}'")
            continue

        # ── Import remeshed mesh ─────────────────────────────────────────────
        mesh_obj = import_ply(remeshed_ply)
        mesh_obj.name = mesh_name + "_remeshed"
        bpy.context.view_layer.objects.active = mesh_obj
        print(f"  Imported {len(mesh_obj.data.vertices)} vertices, "
              f"{len(mesh_obj.data.polygons)} faces.")

        # ── Select boundary band by plane geometry ───────────────────────────
        n_sel = select_boundary_vertices(mesh_obj, center, normal, margin_f)
        print(f"  Boundary vertices selected: {n_sel}")

        if n_sel == 0:
            print("  WARNING: No vertices selected.")
            print("  Check that cut_plane.json center/normal are correct and")
            print("  that margin_factor is large enough for this mesh.")
            continue

        # ── Smooth until no intersections remain ─────────────────────────────
        round_num = 0
        while True:
            round_num += 1
            smooth_selected(mesh_obj, SMOOTH_ITERATIONS, SMOOTH_FACTOR, center, normal)
            print(f"  Round {round_num}: smoothed "
                  f"({SMOOTH_ITERATIONS} passes, factor={SMOOTH_FACTOR:.2f})", flush=True)

            # Re-select boundary after leaving edit mode
            select_boundary_vertices(mesh_obj, center, normal, margin_f)

            n_intersections = count_self_intersections(mesh_obj)
            if n_intersections == 0:
                print(f"  Self-intersection check: PASS (round {round_num})")
                break

            print(f"  Self-intersection check: {n_intersections} face(s) — "
                  f"re-smoothing...", flush=True)

            if round_num >= MAX_SMOOTH_ROUNDS:
                print(f"  Smoothing did not clear intersections after {round_num} round(s). "
                      f"Trying geometric intersection repair...", flush=True)
                repair_intersections(mesh_obj)
                select_boundary_vertices(mesh_obj, center, normal, margin_f)
                n_intersections = count_self_intersections(mesh_obj)
                if n_intersections == 0:
                    print(f"  Intersection repair: PASS")
                else:
                    print(f"  WARNING: {n_intersections} self-intersection(s) remain "
                          f"after repair. Exporting anyway.")
                break

        # ── Export ───────────────────────────────────────────────────────────
        out = export_ply(mesh_obj, smoothed_ply)
        print(f"  Exported: {out}")

    print(f"\n{'=' * 60}")
    print("Done.")
    print(f"{'=' * 60}\n")


main()
