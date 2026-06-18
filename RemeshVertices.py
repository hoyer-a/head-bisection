# %%
import sys
import pymeshlab as ml
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from datetime import datetime
import json
import os
# %%
# Load selected indices
print("Loading input index files...", flush=True)
vertices = np.loadtxt('mesh_in_vertices.txt', dtype=np.int64)
face_indices = np.loadtxt('selected_faces.txt', dtype=np.int64)


def _normalize_vertex_indices(vertex_indices, vertex_count):
    idx = np.asarray(vertex_indices).reshape(-1)

    if idx.size == 0:
        raise ValueError("vertex_indices is empty")

    if np.issubdtype(idx.dtype, np.floating):
        if not np.all(np.isfinite(idx)):
            raise ValueError("vertex_indices contains non-finite values")

        if not np.allclose(idx, np.round(idx)):
            raise ValueError("vertex_indices must contain integer values")

        idx = np.round(idx).astype(np.int64)
    else:
        idx = idx.astype(np.int64, copy=False)

    idx = np.unique(idx)

    valid = idx[(idx >= 0) & (idx < vertex_count)]

    if valid.size == 0:
        raise ValueError("No valid vertex index is within mesh bounds")

    dropped = idx.size - valid.size

    if dropped:
        print(f"Warning: dropped {dropped} out-of-range vertex indices")

    return valid


def detect_touched_vertices(
    original_vertices,
    remeshed_vertices,
    tolerance=1e-6,
):
    """
    Returns indices of vertices in remeshed mesh that do not
    spatially match original mesh vertices within tolerance.
    """

    tree = cKDTree(original_vertices)

    distances, nearest = tree.query(remeshed_vertices, k=1)

    touched = np.where(distances > tolerance)[0]

    return touched, distances


def local_remesh_from_indices(
    input_mesh,
    output_mesh,
    vertex_indices=None,
    face_indices=None,
    tolerance=1e-6,
    log_file=None,
):
    """
    Perform selective remeshing on specified faces/vertices.
    
    Parameters:
    -----------
    input_mesh : str
        Path to input mesh
    output_mesh : str
        Path to output mesh
    vertex_indices : array-like, optional
        Vertex indices to remesh
    face_indices : array-like, optional
        Face indices to remesh (used for direct selection)
    tolerance : float
        Tolerance for detecting touched vertices
    log_file : str, optional
        Path to save detailed log
        
    Returns:
    --------
    dict with comprehensive statistics
    """
    
    if vertex_indices is None and face_indices is None:
        raise ValueError("Either vertex_indices or face_indices must be provided")

    print(f"Loading mesh: {input_mesh}", flush=True)
    ms = ml.MeshSet()
    ms.load_new_mesh(input_mesh)

    mesh = ms.current_mesh()

    original_vertices = mesh.vertex_matrix().copy()
    original_faces = mesh.face_matrix().copy()
    
    # Initialize stats dictionary
    stats = {
        "timestamp": datetime.now().isoformat(),
        "input_mesh": input_mesh,
        "output_mesh": output_mesh,
    }
    
    # Original mesh statistics
    stats["original_vertex_count"] = original_vertices.shape[0]
    stats["original_face_count"] = original_faces.shape[0]
    print(f"Mesh loaded: {original_vertices.shape[0]} vertices, "
          f"{original_faces.shape[0]} faces", flush=True)
    
    # Compute original mesh bounds
    original_min = original_vertices.min(axis=0)
    original_max = original_vertices.max(axis=0)
    original_size = original_max - original_min
    stats["original_mesh_bounds"] = {
        "min": original_min.tolist(),
        "max": original_max.tolist(),
        "size": original_size.tolist(),
    }

    # ---------------------------------------------------------
    # Build face selection
    # ---------------------------------------------------------
    
    ms.set_selection_none(allfaces=True, allverts=True)
    
    # Use face indices if provided, otherwise use vertex-based selection
    if face_indices is not None:
        face_idx = np.asarray(face_indices, dtype=np.int64).reshape(-1)
        face_idx = np.unique(face_idx)
        
        # Validate face indices
        invalid_faces = face_idx[(face_idx < 0) | (face_idx >= original_faces.shape[0])]
        if invalid_faces.size > 0:
            print(f"Warning: {invalid_faces.size} out-of-range face indices")
            face_idx = face_idx[(face_idx >= 0) & (face_idx < original_faces.shape[0])]
        
        stats["input_selected_faces"] = len(face_idx)
        
        # Select faces by index
        chunk_size = 1000
        n_chunks = (len(face_idx) + chunk_size - 1) // chunk_size
        print(f"Selecting {len(face_idx)} faces in {n_chunks} chunk(s)...", flush=True)
        for chunk_num, start in enumerate(range(0, len(face_idx), chunk_size)):
            chunk = face_idx[start:start + chunk_size]
            expr = " || ".join(f"(fi == {int(i)})" for i in chunk)
            cond = f"(fsel == 1) || ({expr})" if start > 0 else expr
            ms.compute_selection_by_condition_per_face(condselect=cond)
            if (chunk_num + 1) % 10 == 0 or (chunk_num + 1) == n_chunks:
                print(f"  chunk {chunk_num + 1}/{n_chunks}", flush=True)
        
        print(f"Selected {len(face_idx)} faces for remeshing")
    
    elif vertex_indices is not None:
        indices = _normalize_vertex_indices(
            vertex_indices,
            mesh.vertex_number()
        )
        
        stats["input_selected_vertices"] = len(indices)
        
        # Select vertices and transfer to faces
        chunk_size = 200
        for start in range(0, indices.size, chunk_size):
            chunk = indices[start:start + chunk_size]
            expr = " || ".join(f"(vi == {int(i)})" for i in chunk)
            cond = f"(vsel == 1) || ({expr})" if start > 0 else expr
            ms.compute_selection_by_condition_per_vertex(condselect=cond)
        
        ms.compute_selection_transfer_vertex_to_face(inclusive=True)
    
    # Get selected faces before dilation
    selected_faces_before_dilation = mesh.face_selection_array().copy()
    stats["faces_before_dilation"] = np.count_nonzero(selected_faces_before_dilation)

    # Compute spatial bounding box of pre-dilation selection.
    # Used to clip dilation so it cannot jump to unrelated mesh regions via
    # topologically-connected but spatially distant vertices.
    pre_dil_face_idx = np.where(selected_faces_before_dilation)[0]
    pre_dil_verts = original_vertices[original_faces[pre_dil_face_idx].flatten()]
    sel_bbox_min = pre_dil_verts.min(axis=0)
    sel_bbox_max = pre_dil_verts.max(axis=0)
    sel_bbox_margin = (sel_bbox_max - sel_bbox_min) * 0.15
    exp_bbox_min = sel_bbox_min - sel_bbox_margin
    exp_bbox_max = sel_bbox_max + sel_bbox_margin
    print(f"  Dilation bbox: {exp_bbox_min.round(4)} -> {exp_bbox_max.round(4)}", flush=True)

    # Pre-compute per-face centroids and which faces are inside the bbox.
    face_centroids = original_vertices[original_faces].mean(axis=1)  # (nf, 3)
    in_bbox = (
        np.all(face_centroids >= exp_bbox_min, axis=1) &
        np.all(face_centroids <= exp_bbox_max, axis=1)
    )
    print(f"  Faces within bbox: {np.count_nonzero(in_bbox)}", flush=True)

    # Build vertex → face incidence sparse matrix (nv x nf).
    # vtof[v, f] = True  iff  vertex v belongs to face f.
    nv = original_vertices.shape[0]
    nf = original_faces.shape[0]
    flat_vert_idx = original_faces.flatten()          # (3*nf,)
    flat_face_idx = np.repeat(np.arange(nf, dtype=np.int32), 3)  # (3*nf,)
    vtof = csr_matrix(
        (np.ones(len(flat_vert_idx), dtype=bool), (flat_vert_idx, flat_face_idx)),
        shape=(nv, nf),
    )

    # BFS dilation: at every step expand to neighbouring faces and immediately
    # clip to the bbox so topological shortcuts cannot drag the selection across
    # the whole mesh.
    dilation_iterations = 1
    face_mask = selected_faces_before_dilation.astype(bool)
    for it in range(dilation_iterations):
        vert_mask = np.zeros(nv, dtype=bool)
        vert_mask[original_faces[face_mask].flatten()] = True
        dilated = np.asarray(vtof[vert_mask].sum(axis=0) > 0).flatten()
        face_mask = dilated & in_bbox
        print(f"  Dilation step {it + 1}: {np.count_nonzero(face_mask)} faces", flush=True)

    dilated_face_idx = np.where(face_mask)[0]
    print(f"  Dilated+clipped faces: {len(dilated_face_idx)}", flush=True)

    # Sync the NumPy face mask back into PyMeshLab using a membership range
    # expression: group dilated_face_idx into contiguous runs and emit
    # "(fi >= lo && fi <= hi)" range terms instead of one "fi == x" per face.
    # This reduces tens-of-thousands of terms to a handful of ranges, staying
    # well under MuParser's expression-length limit regardless of face count.
    ms.set_selection_none(allfaces=True, allverts=True)

    # Build contiguous-run ranges from the sorted index array.
    runs = []
    if len(dilated_face_idx):
        lo = hi = int(dilated_face_idx[0])
        for idx in dilated_face_idx[1:]:
            idx = int(idx)
            if idx == hi + 1:
                hi = idx
            else:
                runs.append((lo, hi))
                lo = hi = idx
        runs.append((lo, hi))

    # Batch ranges into chunks that stay under ~4 KB per expression.
    range_chunk = 200
    n_chunks = (len(runs) + range_chunk - 1) // range_chunk if runs else 0
    print(f"  Re-selecting {len(dilated_face_idx)} faces via {len(runs)} range(s) "
          f"in {n_chunks} chunk(s)...", flush=True)
    for chunk_num, start in enumerate(range(0, len(runs), range_chunk)):
        batch = runs[start:start + range_chunk]
        terms = [f"(fi>={lo} && fi<={hi})" for lo, hi in batch]
        expr = " || ".join(terms)
        cond = f"(fsel == 1) || ({expr})" if start > 0 else expr
        ms.compute_selection_by_condition_per_face(condselect=cond)
        if (chunk_num + 1) % 10 == 0 or (chunk_num + 1) == n_chunks:
            print(f"  chunk {chunk_num + 1}/{n_chunks}", flush=True)

    selected_faces_after_dilation = mesh.face_selection_array().copy()
    stats["faces_after_dilation"] = np.count_nonzero(selected_faces_after_dilation)
    stats["dilation_iterations"] = dilation_iterations

    # Sync face selection → vertex selection so that selected_vertex_indices
    # correctly reflects the dilated+constrained region (used by the containment check).
    ms.compute_selection_transfer_face_to_vertex(inclusive=True)

    # Get affected vertices
    selected_vertices_before = mesh.vertex_selection_array().copy()
    selected_vertex_indices = np.where(selected_vertices_before)[0]
    stats["affected_vertex_count"] = len(selected_vertex_indices)
    
    affected_faces = np.where(selected_faces_after_dilation)[0]
    stats["affected_face_count"] = len(affected_faces)
    
    # Analyze boundary of affected region
    boundary_faces = selected_faces_after_dilation ^ mesh.face_selection_array()
    stats["boundary_face_count"] = np.count_nonzero(boundary_faces)

    # ---------------------------------------------------------
    # Remesh
    # ---------------------------------------------------------

    print(f"Starting remeshing on {stats['affected_face_count']} faces...")
    
    ms.meshing_isotropic_explicit_remeshing(
        iterations=20,
        selectedonly=True,
        targetlen=ml.PercentageValue(0.100007),
        checksurfdist=True,
        maxsurfdist=ml.PercentageValue(0.199988)
    )

    remeshed_mesh = ms.current_mesh()
    remeshed_vertices = remeshed_mesh.vertex_matrix().copy()
    remeshed_faces = remeshed_mesh.face_matrix().copy()

    # Post-remesh statistics
    stats["remeshed_vertex_count"] = remeshed_vertices.shape[0]
    stats["remeshed_face_count"] = remeshed_faces.shape[0]
    
    # Vertex count changes
    stats["vertex_count_delta"] = stats["remeshed_vertex_count"] - stats["original_vertex_count"]
    stats["face_count_delta"] = stats["remeshed_face_count"] - stats["original_face_count"]
    
    # ---------------------------------------------------------
    # Detect touched vertices in affected region
    # ---------------------------------------------------------

    touched_vertices, distances = detect_touched_vertices(
        original_vertices,
        remeshed_vertices,
        tolerance=tolerance,
    )

    stats["touched_vertex_count"] = touched_vertices.size
    stats["touched_vertex_ratio"] = (
        touched_vertices.size / remeshed_vertices.shape[0]
    ) * 100
    stats["distance_stats"] = {
        "min": float(distances.min()),
        "max": float(distances.max()),
        "mean": float(distances.mean()),
        "std": float(distances.std()),
    }

    # ---------------------------------------------------------
    # Check whether untouched region changed
    # ---------------------------------------------------------

    tree_selected = cKDTree(
        original_vertices[selected_vertex_indices]
    )

    dsel, _ = tree_selected.query(
        remeshed_vertices,
        k=1
    )

    outside_region = np.where(dsel > tolerance)[0]
    stats["vertices_outside_region"] = outside_region.size
    
    if outside_region.size > 0:
        outside_ratio = (outside_region.size / remeshed_vertices.shape[0]) * 100
        stats["vertices_outside_region_ratio"] = outside_ratio
        print(f"WARNING: {outside_region.size} vertices outside original region ({outside_ratio:.2f}%)")
    else:
        stats["vertices_outside_region_ratio"] = 0.0

    # ---------------------------------------------------------
    # Remesh bounds analysis
    # ---------------------------------------------------------
    
    remeshed_min = remeshed_vertices.min(axis=0)
    remeshed_max = remeshed_vertices.max(axis=0)
    remeshed_size = remeshed_max - remeshed_min
    
    stats["remeshed_mesh_bounds"] = {
        "min": remeshed_min.tolist(),
        "max": remeshed_max.tolist(),
        "size": remeshed_size.tolist(),
    }

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    ms.save_current_mesh(
        output_mesh,
        save_vertex_coord=True,
        save_vertex_normal=True,
        save_vertex_color=True
    )
    
    stats["output_saved"] = True

    # ---------------------------------------------------------
    # Print and log results
    # ---------------------------------------------------------
    
    _print_stats(stats, touched_vertices, outside_region)
    
    if log_file:
        _write_log_file(log_file, stats, touched_vertices, outside_region)

    return {
        "stats": stats,
        "touched_vertices": touched_vertices,
        "outside_region_vertices": outside_region,
        "distances": distances,
    }


def _print_stats(stats, touched_vertices, outside_region):
    """Print statistics to console."""
    print("\n" + "="*60)
    print("SELECTIVE REMESHING REPORT")
    print("="*60)
    
    print("\n--- INPUT SELECTION ---")
    if "input_selected_faces" in stats:
        print(f"Selected faces (input):     {stats['input_selected_faces']}")
    if "input_selected_vertices" in stats:
        print(f"Selected vertices (input):  {stats['input_selected_vertices']}")
    
    print("\n--- SELECTION PROCESSING ---")
    print(f"Faces before dilation:      {stats['faces_before_dilation']}")
    print(f"Faces after dilation:       {stats['faces_after_dilation']}")
    print(f"Dilation iterations:        {stats['dilation_iterations']}")
    print(f"Affected vertices:          {stats['affected_vertex_count']}")
    print(f"Affected faces:             {stats['affected_face_count']}")
    print(f"Boundary faces:             {stats['boundary_face_count']}")
    
    print("\n--- ORIGINAL MESH ---")
    print(f"Vertices:                   {stats['original_vertex_count']}")
    print(f"Faces:                      {stats['original_face_count']}")
    
    print("\n--- REMESHED MESH ---")
    print(f"Vertices:                   {stats['remeshed_vertex_count']}")
    print(f"Faces:                      {stats['remeshed_face_count']}")
    print(f"Vertex delta:               {stats['vertex_count_delta']:+d}")
    print(f"Face delta:                 {stats['face_count_delta']:+d}")
    
    print("\n--- VERTEX MODIFICATIONS ---")
    print(f"Touched vertices:           {stats['touched_vertex_count']}")
    print(f"Touched ratio:              {stats['touched_vertex_ratio']:.2f}%")
    print(f"Distance (min/max/mean):    {stats['distance_stats']['min']:.6e} / "
          f"{stats['distance_stats']['max']:.6e} / {stats['distance_stats']['mean']:.6e}")
    print(f"Vertices outside region:    {stats['vertices_outside_region']} "
          f"({stats['vertices_outside_region_ratio']:.2f}%)")
    
    print("\n" + "="*60 + "\n")


def _write_log_file(log_file, stats, touched_vertices, outside_region):
    """Write detailed log to file."""
    
    with open(log_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("SELECTIVE REMESHING DETAILED LOG\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Timestamp: {stats['timestamp']}\n")
        f.write(f"Input mesh: {stats['input_mesh']}\n")
        f.write(f"Output mesh: {stats['output_mesh']}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("INPUT SELECTION\n")
        f.write("-"*70 + "\n")
        if "input_selected_faces" in stats:
            f.write(f"Selected faces (input):        {stats['input_selected_faces']}\n")
        if "input_selected_vertices" in stats:
            f.write(f"Selected vertices (input):     {stats['input_selected_vertices']}\n")
        f.write("\n")
        
        f.write("-"*70 + "\n")
        f.write("SELECTION PROCESSING\n")
        f.write("-"*70 + "\n")
        f.write(f"Faces before dilation:        {stats['faces_before_dilation']}\n")
        f.write(f"Faces after dilation:         {stats['faces_after_dilation']}\n")
        f.write(f"  Increase: {stats['faces_after_dilation'] - stats['faces_before_dilation']} faces\n")
        f.write(f"Dilation iterations:          {stats['dilation_iterations']}\n")
        f.write(f"Affected vertices:            {stats['affected_vertex_count']}\n")
        f.write(f"Affected faces:               {stats['affected_face_count']}\n")
        f.write(f"Boundary faces:               {stats['boundary_face_count']}\n")
        f.write("\n")
        
        f.write("-"*70 + "\n")
        f.write("ORIGINAL MESH STATISTICS\n")
        f.write("-"*70 + "\n")
        f.write(f"Vertices:                     {stats['original_vertex_count']}\n")
        f.write(f"Faces:                        {stats['original_face_count']}\n")
        f.write(f"Bounds: {stats['original_mesh_bounds']['min']} to "
                f"{stats['original_mesh_bounds']['max']}\n")
        f.write(f"Size: {stats['original_mesh_bounds']['size']}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("REMESHED MESH STATISTICS\n")
        f.write("-"*70 + "\n")
        f.write(f"Vertices:                     {stats['remeshed_vertex_count']}\n")
        f.write(f"Faces:                        {stats['remeshed_face_count']}\n")
        f.write(f"Vertex delta:                 {stats['vertex_count_delta']:+d} "
                f"({stats['vertex_count_delta']/stats['original_vertex_count']*100:+.2f}%)\n")
        f.write(f"Face delta:                   {stats['face_count_delta']:+d} "
                f"({stats['face_count_delta']/stats['original_face_count']*100:+.2f}%)\n")
        f.write(f"Bounds: {stats['remeshed_mesh_bounds']['min']} to "
                f"{stats['remeshed_mesh_bounds']['max']}\n")
        f.write(f"Size: {stats['remeshed_mesh_bounds']['size']}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("VERTEX MODIFICATION ANALYSIS\n")
        f.write("-"*70 + "\n")
        f.write(f"Touched vertices:             {stats['touched_vertex_count']}\n")
        f.write(f"Total remeshed vertices:      {stats['remeshed_vertex_count']}\n")
        f.write(f"Touched ratio:                {stats['touched_vertex_ratio']:.4f}%\n\n")
        f.write(f"Distance statistics:\n")
        f.write(f"  Minimum:                    {stats['distance_stats']['min']:.6e}\n")
        f.write(f"  Maximum:                    {stats['distance_stats']['max']:.6e}\n")
        f.write(f"  Mean:                       {stats['distance_stats']['mean']:.6e}\n")
        f.write(f"  Std Dev:                    {stats['distance_stats']['std']:.6e}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("BOUNDARY CONTAINMENT CHECK\n")
        f.write("-"*70 + "\n")
        f.write(f"Vertices outside region:      {stats['vertices_outside_region']}\n")
        f.write(f"Outside region ratio:         {stats['vertices_outside_region_ratio']:.4f}%\n")
        if stats['vertices_outside_region'] > 0:
            f.write(f"⚠️  WARNING: Remeshing propagated outside intended area\n")
        else:
            f.write(f"✓ PASS: Remeshing contained within intended area\n")
        f.write("\n")
        
        f.write("-"*70 + "\n")
        f.write("SUMMARY\n")
        f.write("-"*70 + "\n")
        f.write(f"Selective remeshing completed successfully.\n")
        f.write(f"Processed {stats['affected_face_count']} faces affecting "
                f"{stats['affected_vertex_count']} vertices.\n")
        f.write(f"Modified mesh: {stats['original_vertex_count']} → {stats['remeshed_vertex_count']} vertices, "
                f"{stats['original_face_count']} → {stats['remeshed_face_count']} faces\n")
        f.write("\n" + "="*70 + "\n")
    
    print(f"Detailed log written to: {log_file}")


# Example - using face indices for direct selection
# Create timestamped log filename
log_filename = f"remesh_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

try:
    report = local_remesh_from_indices(
        "mesh_in_cut.ply",
        "mesh_in_remeshed.ply",
        vertex_indices=vertices,
        face_indices=None,
        tolerance=1e-5,
        log_file=log_filename,
    )
except Exception as exc:
    print(f"\nERROR: {type(exc).__name__}: {exc}", flush=True)
    raise

print(f"\n✓ Remeshing complete. Results saved to: {report['stats']['output_mesh']}")
print(f"✓ Log file saved to: {log_filename}")