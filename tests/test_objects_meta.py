"""Verify objects_meta.json stays consistent with scene.xml and list_scene_objects helpers."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest

from panda_pick_place.tools import (
    _mesh_name_to_shape,
    _rgba_to_color_name,
    _sam3_friendly_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
BODIES = ["blue_cube", "object_a", "object_b", "object_c", "object_d"]


@pytest.mark.parametrize("body_name", BODIES)
def test_objects_meta_matches_scene_and_src(body_name: str) -> None:
    meta = json.loads(
        (ROOT / "assets/meshes/objects_meta.json").read_text(encoding="utf-8")
    )[body_name]
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/scene.xml"))
    body_id = model.body(body_name).id
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body_id]
    assert len(geoms) == 1
    geom_id = geoms[0]
    geom_type = int(model.geom_type[geom_id])

    # Colour and recommended prompt follow the same derivation as list_scene_objects().
    mat_id = int(model.geom_matid[geom_id])
    rgba = model.mat_rgba[mat_id] if mat_id >= 0 else model.geom_rgba[geom_id]
    color_name = _rgba_to_color_name(rgba)
    type_names = {2: "sphere", 3: "capsule", 5: "cylinder", 6: "box", 7: "mesh"}
    shape_desc = type_names.get(geom_type, f"type_{geom_type}")
    if geom_type == 7:
        shape_desc = _mesh_name_to_shape(model.mesh(int(model.geom_dataid[geom_id])).name)
    assert meta["color"] == color_name
    assert meta["sam3_prompt"] == _sam3_friendly_prompt(color_name, shape_desc)
    assert meta["mass_kg"] == pytest.approx(float(model.body_mass[body_id]), abs=1e-6)

    sizes = model.geom_size[geom_id]
    if geom_type == 6:
        assert meta["geom_type"] == "native box"
        expected_cm = [round(float(x) * 200, 2) for x in sizes]
        assert meta["size_cm"] == pytest.approx(expected_cm, abs=1e-2)
    elif geom_type == 5:
        assert meta["geom_type"] == "native cylinder"
        assert meta["size_cm"] == pytest.approx(
            [round(float(sizes[0]) * 200, 2)] * 2 + [round(float(sizes[1]) * 200, 2)], abs=1e-2
        )
    else:
        assert geom_type == 7 and meta["geom_type"] == "mesh"
        mesh_id = int(model.geom_dataid[geom_id])
        assert meta["n_verts"] == int(model.mesh_vertnum[mesh_id])
        assert meta["n_faces"] == int(model.mesh_facenum[mesh_id])
        obj_file = ROOT / "assets/meshes" / meta["mesh_file"]
        verts = [
            [float(v) for v in line.split()[1:4]]
            for line in obj_file.read_text(encoding="utf-8").splitlines()
            if line.startswith("v ")
        ]
        spans_cm = [
            round((max(v[i] for v in verts) - min(v[i] for v in verts)) * 100, 2)
            for i in range(3)
        ]
        assert meta["size_cm"] == pytest.approx(spans_cm, abs=1e-2)
