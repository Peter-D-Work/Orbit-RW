# Blender Add-on & Model Studio Import/Export (PET-188)

This document explains how to install and use the ORBIT Blender add-on and the
Model Studio Blender buttons, and lists the manual acceptance checklist. It
complements the normative formats in
[`docs/architecture/blender-workspace-schema.md`](../architecture/blender-workspace-schema.md)
and
[`docs/architecture/blender-geometry-patch.md`](../architecture/blender-geometry-patch.md).

> **Status / verification note.** Blender is not installed on the build machine
> where this feature was implemented, so the `bpy` layer has **not been run
> inside Blender**. The pure add-on core, shared validation, packaging and a
> full backend round trip are covered by automated tests; the thin `bpy` layer
> was checked against the official Blender Python API documentation for
> Blender 3.6-4.2 (`WindowManager.fileselect_add`, `Mesh.from_pydata`,
> `Mesh.calc_loop_triangles`, `MeshLoopTriangle.vertices`, `Object` transform /
> lock properties, `Operator` / `Panel` registration and the 4.2 extension
> manifest). The "Manual acceptance checklist" below closes that gap.

## What was built

* **Pure add-on core** (`tools/orbit_blender/addon.py`, standard library only,
  no `bpy`/`mujoco`/backend imports):
  * verifies an untrusted workspace ZIP with the shared
    `orbit_blender.workspace.read_workspace_zip` reader (hashes, limits, path
    containment, manifest/profile validation; no filesystem writes);
  * reads bodies, geoms, named/unnamed `patchable` flags, meshes,
    `protected_parts`, `collision_rules` and mesh `scale`/`ref_pos`/`ref_quat`
    from the workspace manifest/profile (nothing is hard-coded to a specific
    robot);
  * builds the Blender scene plan using the exact manifest vertex transform
    `geom.pos + R(geom.quat) @ (scale ⊙ R(mesh.ref_quat)^T @ (v - ref_pos))`,
    including negative scale components; negative-determinant mesh scale
    reverses triangle winding on import (matching MuJoCo's compiled face
    orientation), and negative-determinant object scale reverses winding on
    export;
  * compares an edited scene snapshot with the workspace and emits a validated
    replacement patch (`replacement_spec.json` + metric geom-local binary STL
    files) using the shared `orbit_blender.patch` validation, including
    `patchable` / protected-part checks;
  * **shared mesh files are protected by default**: replacing a file used by
    several geoms refuses with a message naming the affected geoms unless the
    user enables the explicit shared-mesh option; replacing a file used by an
    unnamed/non-patchable geom never emits `all_users` unless the explicit
    all-users option is enabled; `geoms` / `all_users` are emitted only for
    those explicit choices;
  * validates body-empty transforms and refuses export if any body empty was
    moved, rotated, scaled or re-parented;
  * returns an **empty patch** (zero operations, no ZIP) when nothing changed.
* **Thin Blender layer** (`tools/blender_addon/addon_src/`): operators
  `orbit.import_workspace` / `orbit.export_patch`, a 3D View sidebar panel
  (`N` -> **Orbit** tab), body empties (`B:<body_id>`) and mesh geom objects
  (`G:<geom_id>`). Body empties and non-patchable geom transforms are locked.
  Edit Mode is flushed to Object Mode before import/export (or refused with a
  clear message); objects with modifiers are refused with a message telling
  the user to apply them; the verified workspace ZIP bytes are cached in the
  `.blend` as a base64 Text datablock (`orbit_workspace_cache.b64`), so moving
  or deleting the downloaded ZIP after import does not lose edits (a missing
  cache and ZIP produce a clear error). Unsupported (non-STL) mesh geoms are
  listed in the panel summary regardless of whether a profile is present.
* **Packager** (`tools/blender_addon/packaging.py`): deterministic ZIPs for
  * Blender 4.2+ Extension: `orbit_blender_workspace_extension_blender42.zip`
  * Blender 3.6-4.1 Legacy Add-on: `orbit_blender_workspace_addon_legacy.zip`

  The pure modules are vendored inside the add-on package (no `mjcf.py`, no
  MuJoCo). Sources are AST-checked as Python 3.10 compatible.
* **Model Studio buttons** (`frontend/src/modelStudio/BlenderPanel.tsx`):
  * **Export to Blender** — downloads the revision workspace ZIP.
  * **Import patch** — picks a patch ZIP (or `.json` spec), shows a dry-run
    preview (diff, diagnostics, compile/invariant status) and only creates a
    new revision after **Confirm apply**.
  * **Download add-on** — downloads the 4.2+ extension ZIP; the secondary link
    downloads the 3.6-4.1 legacy ZIP (`GET /api/v1/blender-addon?flavor=...`).
* **Backend endpoint** `GET /api/v1/blender-addon?flavor=extension|legacy`
  serves the packaged ZIPs (no prebuilt binaries are stored in the repo).

## Install and use

1. In Model Studio open the model revision and click **Download add-on**.
   * Blender 4.2+: `Edit -> Preferences -> Get Extensions ->` top-right
     dropdown `-> Install from Disk...` and choose
     `orbit_blender_workspace_extension_blender42.zip`. Enable the extension.
   * Blender 3.6-4.1: `Edit -> Preferences -> Add-ons -> Install...` and choose
     `orbit_blender_workspace_addon_legacy.zip`; enable "Orbit Blender Workspace".
2. In Model Studio click **Export to Blender** to download
   `blender-workspace-<model>-<revision>.zip`.
3. In Blender open the 3D View sidebar (`N`) -> **Orbit** tab ->
   **Import Workspace ZIP...** and select the workspace ZIP. The scene gets a
   `B:<body>` Empty hierarchy and `G:<geom>` mesh objects placed in metres;
   the panel shows the model/revision, body count and editable/patchable geoms,
   protected-part patterns and collision-rule violations from the workspace.
4. Edit mesh geometry (Object or Edit Mode) and/or move/rotate a geom object.
   To replace a part with a new STL, import it and replace the object's mesh
   data (or edit the existing mesh). Replacement STL geometry is interpreted in
   metres in the geom's local frame; object moves/scales are baked into the
   exported local geometry. Negative object scale (negative determinant)
   reverses triangle winding on export. Apply modifiers before exporting
   (objects with modifiers are refused). Body empties are locked and must stay
   at the workspace pose.
5. For a mesh file shared with other geoms, choose the explicit panel
   checkboxes before exporting: **Replace shared mesh for all geoms** (waives
   the default refusal for named users and emits `geoms`) and/or **Include
   non-patchable users (all_users)** (allows replacing a file also used by an
   unnamed geom and emits `all_users: true`). Without these, export refuses
   with a message naming the affected geoms.
6. Click **Export Patch ZIP...**. If nothing changed the add-on reports
   "No edits detected" and writes no file. Otherwise it writes
   `replacement_spec.json` + `meshes/<source_path>` entries after local
   validation against the workspace manifest/profile. The workspace ZIP is
   cached in the `.blend` at import, so the downloaded ZIP file is no longer
   needed for later exports.
7. In Model Studio click **Import patch** and choose the patch ZIP. Review the
   dry-run preview (diff, diagnostics, compile/invariants). If it is valid,
   click **Confirm apply** to create a new model revision. The original
   revision and its bundle stay untouched. The preview clears when the revision
   changes, and stale dry-run responses are ignored.

## Windows <-> WSL notes

* Workspace and patch ZIPs are downloaded/uploaded through the browser's normal
  download / file-picker flow. No UNC paths (`\\wsl$...`) or shared folders are
  used by the add-on or Model Studio; save files anywhere the browser/file
  dialog can reach and upload the same file back.
* The add-on itself reads only the ZIP file selected by the user and writes
  only the patch ZIP path chosen in the file dialog.

## Safety / untrusted workspace ZIP

* The workspace ZIP is treated as untrusted input: member paths, symlinks,
  duplicate names, size/count/compression limits and all hashes are verified by
  `read_workspace_zip` before any scene object is created; manifest and profile
  are re-validated; meshes are parsed in memory (no extraction to disk, no code
  execution). STL parsing rejects malformed structure and non-finite values.
* Patchability follows the manifest: `world` and unnamed elements
  (`patchable: false`) cannot be pose-updated or deleted; deleting requires a
  patchable geom; protected meshes are refused by shared validation; shared
  mesh files emit `geoms` (all named users) or `all_users: true` only when the
  corresponding explicit operator/panel option is enabled.
* The verified workspace ZIP is cached in the `.blend` Text datablock
  `orbit_workspace_cache.b64` (base64). If the cache is missing/corrupted and
  the original ZIP path is unavailable, export reports a clear error instead of
  silently producing an incomplete patch.
* Timings: Edit Mode is switched to Object Mode (flushing edits) before import
  or export; if Blender refuses to leave the mode, the operator cancels with a
  clear message. Objects with modifiers are refused until modifiers are
  applied.

## Limitations

* Only mesh geoms whose workspace asset is an `.stl` file are loaded/editable
  (the geometry-patch contract is metric STL only). Inline meshes and non-STL
  assets are skipped and listed as unsupported in the panel summary (whether or
  not a profile is present); bodies and all other geoms still appear in the
  workspace summary.
* The add-on edits existing mesh geometry and geom poses, and can delete a geom
  by removing its `G:<geom>` object. Adding new geoms/sites/meshes is done via
  other workflows, not from the add-on.
* Modifiers are not evaluated: apply modifiers before exporting; otherwise
  export refuses with a clear message naming the object.
* A mesh file shared by multiple geoms requires the explicit shared-mesh
  option; editing two users of the same file to different shapes is rejected.
  Never is `all_users` emitted for a non-patchable geom unless the explicit
  all-users option is enabled.
* Body empties are locked; if they are moved, rotated, scaled or re-parented,
  export refuses with a message naming the body(ies).
* The panel's collision-rule display is informational; the backend enforced
  compile/invariant/profile checks are authoritative on apply.

## Manual acceptance checklist

Mark each item after trying it in a real Blender install (4.2+ extension and
3.6-4.1 legacy if both are in use):

- [ ] **Model Studio buttons**: on a model revision, **Export to Blender**
      downloads a workspace ZIP; **Download add-on** downloads the 4.2+
      extension ZIP and the secondary link downloads the 3.6-4.1 legacy ZIP;
      **Import patch** opens a file picker.
- [ ] **Install**: 4.2+ extension installs from disk and appears in
      `N -> Orbit`; legacy add-on installs and enables in 3.6-4.1.
- [ ] **Workspace import**: importing a workspace ZIP with `refpos`/`refquat`
      and a negative mesh scale component places objects matching MuJoCo/Model
      Studio coordinates, with normals/winding matching the compiled model; the
      panel lists model/revision, bodies, editable geoms, protected patterns and
      collision-rule status from the package, plus skipped non-STL mesh geoms
      (also when no `robot_profile.json` is present).
- [ ] **No edits**: pressing Export Patch ZIP immediately reports "No edits
      detected" and writes nothing (empty patch).
- [ ] **Negative scale / winding**: mirror a mesh geom object via negative
      object scale (odd number of negative axes) and export; the resulting STL
      has reversed winding and applies with normals matching the intended
      mirrored geometry; multi-user import winding matches MuJoCo compiled faces.
- [ ] **Edit Mode**: entering Edit Mode, changing a vertex and exporting (or
      importing) either flushes the edit to Object Mode or cancels with a clear
      message; no silent loss of the edit.
- [ ] **Modifiers**: adding a modifier to an editable geom object and exporting
      refuses with a clear message telling you to apply modifiers.
- [ ] **Body empties**: body empties are locked; moving/rotating/scaling or
      re-parenting a body empty (if unlocked) makes export refuse naming it.
- [ ] **Workspace cache**: after import, saving/reopening the `.blend` and
      moving or deleting the original workspace ZIP still allows exporting the
      patch from the cached workspace; if both cache and ZIP are missing, export
      reports a clear error instead of a broken patch.
- [ ] **Head shell swap**: modify/replace the head shell mesh (and optionally
      move/rotate its object) -> export patch -> Model Studio dry-run preview is
      valid with the expected diff -> Confirm apply creates a new revision ->
      Model Studio viewport/simulation shows the new geometry and the original
      revision is unchanged.
- [ ] **Foot sole swap**: replace the foot sole mesh (including the case where
      the mesh file is shared with an unnamed geom, `all_users: true`) -> dry-run
      valid -> apply succeeds.
- [ ] **Non-reference self-built model**: import another self-made MJCF model
      (not the original reference robot), repeat workspace import -> edit ->
      export -> dry-run -> apply; no robot-specific names/bodies are assumed.
- [ ] **Protected part**: with `robot_profile.json` `protected_parts`, trying to
      replace a protected mesh fails export with a clear message; pose-only
      edits still work if allowed by policy.
- [ ] **Unnamed / shared mesh rules**: unnamed geom transforms are locked and
      pose edits are refused; editing one geom whose mesh file is shared refuses
      by default with a message naming the other geoms; enabling **Replace
      shared mesh for all geoms** emits `geoms`; a file also used by an unnamed
      geom still requires **Include non-patchable users (all_users)** and never
      emits `all_users` unless that option is enabled; inconsistent edits to two
      users of one file are rejected.
- [ ] **Panel revision reset**: while a dry-run preview is visible, switch to
      another revision (or trigger a newer file selection): the preview resets
      and an older dry-run response arriving late is ignored.
- [ ] **Windows <-> WSL**: download workspace ZIP from Model Studio in Windows
      browser, edit/export patch in Blender (Windows or WSL), upload patch ZIP
      in Model Studio; no UNC path errors.
- [ ] **Stale/invalid patch**: upload an old patch ZIP after another revision
      was created -> dry-run/apply reports the stale error without changing the
      model.
