# ADR-0003: trimesh instead of Open3D for the depth mesh

Status: accepted (29 Nov 2026)

## Context
Spec §6 lists Open3D for point-cloud/mesh utilities. The MVP only needs a UV sphere displaced by a
radius field (spec §7.3) exported as GLB with a texture. Open3D is a ~400 MB install and is not present.

## Decision
Use trimesh (MIT, already installed) to build and export `scene/depth_mesh.glb`. Revisit Open3D when
TSDF fusion or multi-panorama reconstruction is needed.
