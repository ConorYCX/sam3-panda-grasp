#!/usr/bin/env python3
"""Rebuild assets/meshes/object_{a..e}.obj from the GraspGenX sample clouds.

The clouds in ``GraspGenX/assets/sample_data/object_pc`` are partial single-view
scans, so every object is rebuilt as a convex hull. The hull is then aligned to
its principal axes and rotated so that a chosen principal axis points along
world +Z:

    --up longest   (default) tallest possible stance; a parallel-jaw pad is
                   1.7 cm tall, so a 7 cm column keeps the pads on the middle
                   of the body instead of on a thin cross-section
    --up middle
    --up shortest   the original "flattest stance" build

After rotation the hull is scaled uniformly so its largest extent is
``--max-extent`` (7 cm by default), centred on X/Y and dropped onto Z = 0, which
is what ``assets/scene.xml`` expects (bodies sit at z = 0.0005).

A raw hull of a partial scan ends in a sharp point, so standing an object on its
longest axis makes it topple. The build therefore slices the hull horizontally,
re-hulls the result and drops it back onto Z = 0. The slice height is the lowest
one that clears two stability conditions:

  * the cross-section is at least ``--min-base`` across in both X and Y, and
  * the volume centroid of the *remaining* body projects inside that
    cross-section with ``--base-margin`` clearance (the hull of a single-view
    scan bulges towards the unseen side, so its centroid is easily off-centre).

The cut never removes more than ``--max-base-cut`` of the height. Pass
``--no-flat-base`` to keep the raw hull.

Usage:
    python scripts/regenerate_object_meshes.py [--up longest] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PC_DIR = Path("/home/conor/GraspGenX-main/assets/sample_data/object_pc")
DEFAULT_OUT = ROOT / "assets/meshes"
BACKUP_DIR_NAME = "prev_flat_stance"

# GraspGenX sample cloud -> project object name, matching assets/meshes/objects_meta.json
SOURCES = {
    "object_a": "1740787815_545011.json",
    "object_b": "1740787897_012511.json",
    "object_c": "1740788032_190651.json",
    "object_d": "1741385877_42353.json",
    "object_e": "1741544869_79815.json",
}
MASS_KG = 0.05


def principal_axes(points):
    """Columns are the principal axes, ordered longest to shortest."""
    import numpy as np

    centre = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov((points - centre).T))
    order = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, order]


def up_frame(axes, up: str):
    """Rotation whose rows map the chosen axis (and its partners) to X/Y/Z."""
    import numpy as np

    longest, middle, shortest = axes[:, 0], axes[:, 1], axes[:, 2]
    mapping = {
        "longest": (middle, shortest, longest),
        "middle": (longest, shortest, middle),
        "shortest": (longest, middle, shortest),
    }
    x_axis, y_axis, z_axis = mapping[up]
    rotation = np.stack([x_axis, y_axis, z_axis])
    if np.linalg.det(rotation) < 0:
        rotation[1] = -rotation[1]  # keep the frame right-handed (and normals outward)
    return rotation


def section_points(vertices, edges, height: float):
    """Vertices of a convex polyhedron's cross-section (they lie on its edges)."""
    import numpy as np

    start, end = vertices[edges[:, 0]], vertices[edges[:, 1]]
    crossing = (start[:, 2] - height) * (end[:, 2] - height) < 0
    if not crossing.any():
        return np.empty((0, 2))
    low, high = start[crossing], end[crossing]
    ratio = (height - low[:, 2]) / (high[:, 2] - low[:, 2])
    return (low + ratio[:, None] * (high - low))[:, :2]


def recap(vertices, section, cut):
    """Re-hull the part above ``cut`` plus its cross-section, and rest it on Z = 0."""
    import numpy as np
    import trimesh

    kept = vertices[vertices[:, 2] >= cut]
    ring = np.column_stack([section, np.full(len(section), cut)])
    capped = trimesh.convex.convex_hull(np.vstack([kept, ring]))
    capped.vertices[:, 2] -= capped.vertices[:, 2].min()
    return capped


def stable_base(mesh, min_base: float, max_cut_fraction: float,
                margin: float = 0.15, steps: int = 64):
    """Slice off the pointed tip, choosing the lowest height that stands still."""
    import numpy as np
    from scipy.spatial import ConvexHull

    vertices, edges = mesh.vertices, mesh.edges_unique
    low, high = vertices[:, 2].min(), vertices[:, 2].max()
    best = None
    for fraction in np.linspace(0.02, max_cut_fraction, steps):
        cut = low + fraction * (high - low)
        section = section_points(vertices, edges, cut)
        if len(section) < 3 or float(np.ptp(section, axis=0).min()) < min_base:
            continue
        capped = recap(vertices, section, cut)
        # Signed distance of the centroid to each base edge: negative means inside.
        boundary = ConvexHull(section)
        clearance = float((boundary.equations[:, :2] @ capped.center_mass[:2]
                           + boundary.equations[:, 2]).max())
        if best is None or clearance < best[0]:
            best = (clearance, capped, cut)
        if clearance <= -margin * float(np.ptp(section, axis=0).min()):
            return capped, cut - low, fraction
    if best is None:
        raise RuntimeError("the mesh has no usable cross-section")
    return best[1], best[2] - low, max_cut_fraction


def build_object(cloud_path: Path, up: str, max_extent: float,
                 use_flat_base: bool, min_base: float, max_cut_fraction: float,
                 margin: float):
    import numpy as np
    import trimesh

    points = np.asarray(json.loads(cloud_path.read_text())["pc"], dtype=float)
    hull = trimesh.convex.convex_hull(points)
    rotation = up_frame(principal_axes(points), up)
    vertices = hull.vertices @ rotation.T

    extent = vertices.max(axis=0) - vertices.min(axis=0)
    vertices *= max_extent / float(extent.max())
    mesh = trimesh.Trimesh(vertices=vertices, faces=hull.faces, process=False)
    trimmed, fraction = 0.0, 0.0
    if use_flat_base:
        mesh, trimmed, fraction = stable_base(mesh, min_base, max_cut_fraction, margin)

    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    mesh.vertices -= np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    return mesh, trimmed, fraction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pc-dir", type=Path, default=DEFAULT_PC_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--up", choices=["longest", "middle", "shortest"], default="longest")
    parser.add_argument("--max-extent", type=float, default=0.07,
                        help="Largest bounding-box side in metres (default: 0.07)")
    parser.add_argument("--no-flat-base", action="store_true",
                        help="Keep the raw hull (leaves a pointed bottom that topples)")
    parser.add_argument("--min-base", type=float, default=None,
                        help="Minimum cross-section side at the cut, in metres "
                             "(default: 0.22 * --max-extent, i.e. 16 mm at 7 cm)")
    parser.add_argument("--max-base-cut", type=float, default=0.30,
                        help="Never cut more than this fraction of the height (default: 0.30)")
    parser.add_argument("--base-margin", type=float, default=0.15,
                        help="Required centroid clearance from the base edge, as a "
                             "fraction of the base's narrow side (default: 0.15)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", default="",
                        help="Comma-separated object names to rebuild; the rest keep "
                             "their current mesh and metadata (default: all)")
    args = parser.parse_args(argv)
    if args.min_base is None:
        args.min_base = 0.22 * args.max_extent

    meta_path = args.out / "objects_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    backup = args.out / BACKUP_DIR_NAME
    rebuilt = {}

    for name, source in SOURCES.items():
        if args.only and name not in {n.strip() for n in args.only.split(",")}:
            continue
        cloud = args.pc_dir / source
        if not cloud.is_file():
            raise FileNotFoundError(cloud)
        mesh, trimmed, fraction = build_object(cloud, args.up, args.max_extent,
                                               not args.no_flat_base, args.min_base,
                                               args.max_base_cut, args.base_margin)
        extent = mesh.extents
        rebuilt[name] = {
            "source": source,
            "pca_up": args.up,
            "base_trim_mm": round(trimmed * 1000, 2),
            "base_trim_fraction": round(fraction, 3),
            "n_verts": int(len(mesh.vertices)),
            "n_faces": int(len(mesh.faces)),
            "size_cm": [round(float(v) * 100, 2) for v in extent],
            "volume_cm3": round(float(mesh.volume) * 1e6, 1),
            "mass_kg": MASS_KG,
        }
        before = meta.get(name, {}).get("size_cm", [])
        print(f"{name}: {before} cm -> {rebuilt[name]['size_cm']} cm "
              f"(base trim {rebuilt[name]['base_trim_mm']:.1f} mm = "
              f"{100 * rebuilt[name]['base_trim_fraction']:.0f}% of height, "
              f"{rebuilt[name]['volume_cm3']} cm3, {len(mesh.faces)} faces)", flush=True)
        if args.dry_run:
            continue
        target = args.out / f"{name}.obj"
        if target.is_file():
            backup.mkdir(parents=True, exist_ok=True)
            # Keep the very first copy: a second rebuild must not overwrite the
            # only surviving sample of the previous mesh set.
            if not (backup / target.name).exists():
                shutil.copy2(target, backup / target.name)
        mesh.export(target)

    if args.dry_run:
        print("\n--dry-run: nothing written", flush=True)
        return 0

    meta.update(rebuilt)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote 5 meshes + objects_meta.json to {args.out}"
          f" (previous meshes in {backup})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())