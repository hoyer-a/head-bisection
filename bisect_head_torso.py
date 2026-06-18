"""
Head / Torso Bisection Script for Blender
==========================================

Workflow
--------
1. For every mesh object whose name ends with PLANE_SUFFIX ('_plane'), the
   corresponding mesh is found by stripping that suffix.
2. A solid cutter box is created from the plane's position/orientation and
   placed on the HEAD side of the plane.
3. A Boolean DIFFERENCE modifier removes the head geometry from the mesh.
4. Boundary vertices near the cut are selected for downstream processing
   (e.g. export via save_indices.py → remesh via RemeshVertices.py).

Plane convention
----------------
The plane's *local Z axis* defines the cut normal direction.
The normal must point **away from the head** (i.e. toward the torso / body).
→ The head is in the **-normal** direction.

Scale handling
--------------
The cutter size and vertex-selection margin are derived from the mesh's own
bounding-box diagonal, so the script works for any unit system
(meters, millimetres, etc.) without manual adjustment.

Vertex selection
----------------
After the cut, vertices within MARGIN_FACTOR * bbox_diagonal of the cut
plane are selected (on the torso/boundary side, positive-normal direction).
Because the head geometry has been removed, this captures the cut boundary
ring plus a configurable band of adjacent vertices.

Usage
-----
Paste into the Blender Scripting workspace and press Run, or run via:
    blender --background file.blend --python bisect_head_torso.py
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

# Suffix that identifies a cutting-plane object.
# Each plane's mesh-partner name is: plane_name[: -len(PLANE_SUFFIX)]
PLANE_SUFFIX: str = "_plane"

# Relative selection margin: fraction of the mesh bounding-box diagonal.
# E.g. 0.05 = 5 %.  Increase to widen the selected band around the cut.
MARGIN_FACTOR: float = 0.05

# Cut method:
#   False → Boolean DIFFERENCE modifier  (robust for closed/manifold meshes)
#   True  → bmesh bisect_plane           (fast, works on any mesh topology)
USE_BISECT: bool = False

# Boolean solver used when USE_BISECT is False.
# 'EXACT'  – highest quality, slower.
# 'FAST'   – lower quality but works on more meshes.
BOOLEAN_SOLVER: str = "EXACT"

# How much extra the cutter box extends *beyond* the mesh bounding box on each
# side perpendicular to the cut plane (multiplier of bbox diagonal).
# Increase if cuts are incomplete near mesh edges.
CUTTER_LATERAL_PADDING: float = 1.5

# Output directory for exported files.
# Set to an absolute path string, e.g. "/Users/you/exports".
# Use "" or None to fall back to the directory of the saved .blend file,
# or the current working directory if the file has not been saved yet.
OUTPUT_DIR: str = "/Users/antonhoyer/Documents/git-repositories/head_bisection"


# ──────────────────────────────────────────────────────────────────────────────
# Output helpers
# ──────────────────────────────────────────────────────────────────────────────


def resolve_output_dir() -> str:
    """Return the effective output directory, creating it if necessary."""
    if OUTPUT_DIR:
        out = os.path.abspath(OUTPUT_DIR)
    else:
        blend_path = bpy.data.filepath
        out = os.path.dirname(blend_path) if blend_path else os.getcwd()
    os.makedirs(out, exist_ok=True)
    return out


def export_mesh_ply(mesh_obj: bpy.types.Object, out_dir: str) -> str:
    """Export *mesh_obj* as <mesh_name>_cut.ply into *out_dir*. Returns the path."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="OBJECT")

    filepath = os.path.join(out_dir, mesh_obj.name + "_cut.ply")

    # bpy.ops.wm.ply_export is available in Blender 3.7+.
    # For older versions fall back to export_mesh.ply.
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


def export_selected_vertices_txt(mesh_obj: bpy.types.Object, out_dir: str) -> str:
    """Write indices of selected vertices to <mesh_name>_vertices.txt. Returns the path."""
    bpy.ops.object.mode_set(mode="OBJECT")

    filepath = os.path.join(out_dir, mesh_obj.name + "_vertices.txt")
    with open(filepath, "w") as fh:
        for v in mesh_obj.data.vertices:
            if v.select:
                fh.write(f"{v.index}\n")
    return filepath


def export_selected_faces_txt(mesh_obj: bpy.types.Object, out_dir: str) -> str:
    """
    Write indices of faces whose vertices are (at least partially) selected
    to selected_faces.txt.

    A face is included when *any* of its vertices is selected, which matches
    the inclusive transfer used by RemeshVertices.py
    (compute_selection_transfer_vertex_to_face with inclusive=True).

    The file is always named 'selected_faces.txt' so RemeshVertices.py can
    load it without any path configuration.
    """
    bpy.ops.object.mode_set(mode="OBJECT")

    # Build a set of selected vertex indices for fast lookup
    sel_verts = {v.index for v in mesh_obj.data.vertices if v.select}

    filepath = os.path.join(out_dir, "selected_faces.txt")
    with open(filepath, "w") as fh:
        for face in mesh_obj.data.polygons:
            if any(vi in sel_verts for vi in face.vertices):
                fh.write(f"{face.index}\n")
    return filepath


def export_cut_plane_json(
    plane_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    margin_factor: float,
    cut_ply_path: str,
    out_dir: str,
) -> str:
    """
    Write cut-plane geometry to cut_plane.json so that a post-remesh script
    can re-select the boundary band by world-space position rather than by
    vertex index (which changes after remeshing).

    Saved fields
    ------------
    mesh_name      : name of the mesh object
    plane_name     : name of the cutting-plane object
    center_world   : world-space origin of the cutting plane [x, y, z]
    normal_world   : world-space cut normal (points away from head) [nx, ny, nz]
    margin_factor  : fraction of bbox diagonal used as selection margin
    cut_ply        : absolute path to the exported cut PLY
    """
    normal_ws = plane_normal_world(plane_obj)
    center_ws = plane_center_world(plane_obj)

    entry = {
        "mesh_name": mesh_obj.name,
        "plane_name": plane_obj.name,
        "center_world": list(center_ws),
        "normal_world": list(normal_ws),
        "margin_factor": margin_factor,
        "cut_ply": cut_ply_path,
    }

    json_path = os.path.join(out_dir, "cut_plane.json")

    # Merge with any existing entries from a previous run (multi-plane support)
    existing: list = []
    if os.path.isfile(json_path):
        with open(json_path, "r") as fh:
            try:
                data = json.load(fh)
                existing = data if isinstance(data, list) else [data]
            except json.JSONDecodeError:
                pass

    # Replace entry for this mesh if it already exists, else append
    existing = [e for e in existing if e.get("mesh_name") != mesh_obj.name]
    existing.append(entry)

    with open(json_path, "w") as fh:
        json.dump(existing, fh, indent=2)

    return json_path


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────


def plane_normal_world(plane_obj: bpy.types.Object) -> mathutils.Vector:
    """World-space cut normal (local +Z of the plane object)."""
    normal = plane_obj.matrix_world.to_3x3() @ mathutils.Vector((0.0, 0.0, 1.0))
    return normal.normalized()


def plane_center_world(plane_obj: bpy.types.Object) -> mathutils.Vector:
    """World-space position of the plane object's origin."""
    return plane_obj.matrix_world.translation.copy()


def mesh_bbox_diagonal_world(mesh_obj: bpy.types.Object) -> float:
    """Bounding-box diagonal of *mesh_obj* in world space."""
    corners = [mesh_obj.matrix_world @ mathutils.Vector(c) for c in mesh_obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return math.sqrt(
        (max(xs) - min(xs)) ** 2
        + (max(ys) - min(ys)) ** 2
        + (max(zs) - min(zs)) ** 2
    )


def align_z_to_vector(target: mathutils.Vector) -> mathutils.Matrix:
    """Return a 4×4 rotation matrix whose +Z axis points toward *target*."""
    z = mathutils.Vector((0.0, 0.0, 1.0))
    target = target.normalized()
    dot = z.dot(target)
    if dot > 0.9999:
        return mathutils.Matrix.Identity(4)
    if dot < -0.9999:
        return mathutils.Matrix.Rotation(math.pi, 4, "X")
    return z.rotation_difference(target).to_matrix().to_4x4()


# ──────────────────────────────────────────────────────────────────────────────
# Boolean cut (primary method)
# ──────────────────────────────────────────────────────────────────────────────


def create_cutter(mesh_obj: bpy.types.Object, plane_obj: bpy.types.Object) -> bpy.types.Object:
    """
    Create a solid box placed on the HEAD side of the cutting plane.

    The plane normal points away from the head (toward the body).  The head is
    therefore in the *-normal* direction.  The cutter box covers that region
    so that Boolean DIFFERENCE removes the head.

    Size is proportional to the mesh bounding box so it works at any scale.
    """
    normal_ws = plane_normal_world(plane_obj)
    center_ws = plane_center_world(plane_obj)
    diag = mesh_bbox_diagonal_world(mesh_obj)

    # Lateral extent (XY in cutter-local space): cover the full mesh footprint
    lateral = diag * CUTTER_LATERAL_PADDING
    # Depth (along -normal, into the head region): half the diagonal is enough
    depth = diag * 1.0

    # Create mesh data for the cutter box
    mesh_data = bpy.data.meshes.new(mesh_obj.name + "_cutter_mesh")
    cutter = bpy.data.objects.new(mesh_obj.name + "_cutter", mesh_data)
    bpy.context.collection.objects.link(cutter)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    # Scale the unit cube: X/Y = lateral, Z = depth
    bmesh.ops.scale(
        bm,
        vec=mathutils.Vector((lateral, lateral, depth)),
        space=mathutils.Matrix.Identity(4),
        verts=bm.verts,
    )
    bm.to_mesh(mesh_data)
    bm.free()

    # Align cutter +Z to -normal (into head), offset centre by depth/2 from plane
    neg_normal = -normal_ws
    rot = align_z_to_vector(neg_normal)
    cutter_center = center_ws + neg_normal * (depth / 2.0)
    cutter.matrix_world = mathutils.Matrix.Translation(cutter_center) @ rot

    return cutter


def apply_boolean_cut(
    mesh_obj: bpy.types.Object,
    cutter: bpy.types.Object,
    context: bpy.types.Context,
) -> None:
    """Add a Boolean DIFFERENCE modifier to *mesh_obj* using *cutter* and apply it."""
    bpy.ops.object.select_all(action="DESELECT")
    context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.mode_set(mode="OBJECT")

    mod = mesh_obj.modifiers.new(name="HeadCut_Boolean", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter
    # Solver attribute exists in Blender 2.91+
    if hasattr(mod, "solver"):
        mod.solver = BOOLEAN_SOLVER

    bpy.ops.object.modifier_apply(modifier=mod.name)


# ──────────────────────────────────────────────────────────────────────────────
# Bisect cut (alternative method)
# ──────────────────────────────────────────────────────────────────────────────


def apply_bisect_cut(
    mesh_obj: bpy.types.Object,
    plane_obj: bpy.types.Object,
    context: bpy.types.Context,
) -> None:
    """
    Bisect *mesh_obj* at the cutting plane, removing head geometry.

    Uses bmesh.ops.bisect_plane which works on any mesh topology (even
    non-manifold).  Geometry on the **negative-normal side** (head side) is
    removed via clear_inner=True.

    Note on Blender's bisect convention:
        clear_inner=True  → removes geometry where dot(v - plane_co, plane_no) < 0
        clear_outer=True  → removes geometry where dot(v - plane_co, plane_no) > 0
    Since the normal points *away from the head*, the head sits in the
    negative-dot region → clear_inner=True removes it.
    """
    bpy.ops.object.select_all(action="DESELECT")
    context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    normal_ws = plane_normal_world(plane_obj)
    center_ws = plane_center_world(plane_obj)

    # Transform plane geometry to mesh local space
    inv = mesh_obj.matrix_world.inverted()
    center_ls = inv @ center_ws
    # Normal transform: inverse-transpose of the 3×3 world matrix
    normal_ls = (inv.to_3x3().transposed() @ normal_ws).normalized()

    bm = bmesh.from_edit_mesh(mesh_obj.data)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)

    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=center_ls,
        plane_no=normal_ls,
        clear_inner=True,   # remove head side (-normal direction)
        clear_outer=False,  # keep torso side (+normal direction)
    )

    bmesh.update_edit_mesh(mesh_obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")


# ──────────────────────────────────────────────────────────────────────────────
# Vertex selection
# ──────────────────────────────────────────────────────────────────────────────


def select_boundary_vertices(
    mesh_obj: bpy.types.Object,
    plane_obj: bpy.types.Object,
    margin_factor: float = MARGIN_FACTOR,
) -> int:
    """
    Select vertices near the cut plane on the remaining (torso) side.

    After the cut the head geometry is gone, so only vertices with
    dist >= 0 along the plane normal remain.  We select those with
    dist in [0, margin] where margin = margin_factor * bbox_diagonal.

    The margin is computed in mesh-local space so it is scale-independent.

    Returns the number of selected vertices.
    """
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh = mesh_obj.data
    normal_ws = plane_normal_world(plane_obj)
    center_ws = plane_center_world(plane_obj)

    inv = mesh_obj.matrix_world.inverted()
    center_ls = inv @ center_ws
    normal_ls = (inv.to_3x3().transposed() @ normal_ws).normalized()

    # Adaptive margin: recompute bbox in local space *after* the cut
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

    # Deselect everything, then select boundary band
    for v in mesh.vertices:
        v.select = False

    count = 0
    for v in mesh.vertices:
        # Signed distance along the cut normal from the plane centre
        dist = (v.co - center_ls).dot(normal_ls)
        # [0, margin]: on the torso/normal side, within the margin band.
        # Using a small negative tolerance (-margin_ls * 0.01) to also catch
        # vertices sitting exactly on the plane (e.g. boolean intersection verts).
        if -margin_ls * 0.01 <= dist <= margin_ls:
            v.select = True
            count += 1

    mesh.update()
    return count


# ──────────────────────────────────────────────────────────────────────────────
# Per-pair processing
# ──────────────────────────────────────────────────────────────────────────────


def process_pair(
    plane_obj: bpy.types.Object,
    context: bpy.types.Context,
    out_dir: str,
    margin_factor: float = MARGIN_FACTOR,
) -> bool:
    """
    Cut the mesh that corresponds to *plane_obj*, select its boundary vertices,
    export the cut mesh as PLY and the selected vertex indices as TXT.

    Returns True on success, False if the mesh was not found or is invalid.
    """
    mesh_name = plane_obj.name[: -len(PLANE_SUFFIX)]
    mesh_obj = bpy.data.objects.get(mesh_name)

    if mesh_obj is None:
        print(f"  [SKIP] No object named '{mesh_name}' found for plane '{plane_obj.name}'")
        return False
    if mesh_obj.type != "MESH":
        print(
            f"  [SKIP] '{mesh_name}' is not a MESH object (type={mesh_obj.type}). Skipping."
        )
        return False

    print(f"\n{'─' * 60}")
    print(f"  Mesh  : {mesh_obj.name}")
    print(f"  Plane : {plane_obj.name}")
    print(f"  Method: {'Bisect' if USE_BISECT else 'Boolean'}")

    if USE_BISECT:
        # ── Bisect approach ──────────────────────────────────────────────────
        apply_bisect_cut(mesh_obj, plane_obj, context)
        print(f"  Bisect cut applied.")

    else:
        # ── Boolean approach ─────────────────────────────────────────────────
        diag = mesh_bbox_diagonal_world(mesh_obj)
        print(f"  Mesh bbox diagonal : {diag:.6g} (world units)")

        cutter = create_cutter(mesh_obj, plane_obj)
        print(f"  Cutter created     : {cutter.name}")

        apply_boolean_cut(mesh_obj, cutter, context)
        print(f"  Boolean cut applied.")

        # Remove the temporary cutter
        bpy.ops.object.select_all(action="DESELECT")
        cutter.select_set(True)
        bpy.ops.object.delete()
        print(f"  Cutter deleted.")

    # ── Select boundary vertices ─────────────────────────────────────────────
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    context.view_layer.objects.active = mesh_obj

    n_selected = select_boundary_vertices(mesh_obj, plane_obj, margin_factor)
    print(f"  Selected vertices  : {n_selected}  (margin factor = {margin_factor})")

    # ── Export PLY ───────────────────────────────────────────────────────────
    ply_path = export_mesh_ply(mesh_obj, out_dir)
    print(f"  PLY exported       : {ply_path}")

    # ── Export vertex indices ────────────────────────────────────────────────
    txt_path = export_selected_vertices_txt(mesh_obj, out_dir)
    print(f"  Vertices exported  : {txt_path}")

    # ── Export face indices ──────────────────────────────────────────────────
    faces_path = export_selected_faces_txt(mesh_obj, out_dir)
    print(f"  Faces exported     : {faces_path}")

    # ── Export cut-plane geometry (for post-remesh smoothing) ────────────
    json_path = export_cut_plane_json(plane_obj, mesh_obj, margin_factor, ply_path, out_dir)
    print(f"  Cut-plane JSON     : {json_path}")
    # Enter edit mode so the selection is visible in the viewport
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")
    print(f"  Object is now in EDIT mode with boundary vertices selected.")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    context = bpy.context
    out_dir = resolve_output_dir()

    plane_objects = [
        obj
        for obj in bpy.data.objects
        if obj.name.endswith(PLANE_SUFFIX) and obj.type == "MESH"
    ]

    if not plane_objects:
        print(
            f"No cutting planes found.  Create mesh objects whose names end with"
            f" '{PLANE_SUFFIX}' and re-run this script."
        )
        return

    print(f"\n{'=' * 60}")
    print(f"Head/Torso Bisection  –  {len(plane_objects)} plane(s) found")
    print(f"{'=' * 60}")
    for p in plane_objects:
        print(f"  {p.name}")
    print(f"  Output dir : {out_dir}")

    processed = 0
    for plane_obj in plane_objects:
        if process_pair(plane_obj, context, out_dir):
            processed += 1

    print(f"\n{'=' * 60}")
    print(f"Done: {processed}/{len(plane_objects)} mesh(es) processed.")
    print(f"{'=' * 60}\n")


main()
