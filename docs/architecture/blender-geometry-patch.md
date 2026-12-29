# Blender Geometry Patch (ORW-76 / PET-187)

This document is the normative contract for applying a Blender geometry patch
back to a model revision. The Blender add-on (PET-188) produces the patch
package described here; the backend and the add-on share validation through
[`tools/orbit_blender/patch.py`](../../tools/orbit_blender/patch.py) (pure
standard library, no `bpy`, no `mujoco`, no `orbit_backend` imports).

Design decisions:

* **XML write-back in place.** Modified MJCF XML files are patched at the
  element level; comments, XML declarations and untouched files stay intact.
  `<include>` fragments are patched in their own file, and default classes are
  respected by compiling the result.
* **New revision with its own bundle.** Applying a patch calls
  `ModelImportService.create_bundle_revision`, which stores a fresh copy under
  `revisions/<new_revision_id>/original/`. The original / parent bundle is never
  modified, and the new revision inherits the parent's parameter overrides.
* **Validation is shared and server-enforced.** The add-on may call
  `orbit_blender.patch` locally to fail early, but the server re-validates the
  same spec, STL bytes, staleness binding, patchability, protected parts,
  dangling references, compiled invariants and profile rules.

---

## 1. Patch package

A patch package is either a ZIP archive or a multipart upload.

### 1.1 Canonical layout

```
replacement_spec.json          required; exact filename
meshes/<source_path>           one metric-local STL per mesh operation
```

* `<source_path>` is the bundle-relative canonical POSIX path from the
  manifest (`meshes[].source_path`, e.g. `assets/link.stl`). The patch member
  prefix is always `meshes/`, exactly like the workspace ZIP member path
  (`meshes/assets/link.stl`).
* For `replace`, `<source_path>` must match an existing manifest mesh
  `source_path` and the uploaded bytes replace that file in the new bundle.
* For `add`, `<source_path>` must not already exist in the source bundle, must
  be a `.stl` path under the compiler `meshdir` (bundle root when `meshdir` is
  unset), and becomes the new mesh file in the new bundle.
* Paths are canonical relative POSIX paths: no absolute paths, drive prefixes,
  backslashes, NUL bytes, empty, `.` or `..` segments. Symbolic links are
  rejected.

### 1.2 Limits (untrusted input)

| Limit | Value |
| --- | --- |
| `replacement_spec.json` size | 1 MiB |
| JSON nesting depth | 24 |
| Mesh files per patch | 64 |
| One STL file size | 16 MiB |
| Total STL bytes | 64 MiB |
| STL triangles | 200,000 |
| STL vertex coordinate magnitude | 1000 m |
| Operations per kind (`meshes`/`geoms`/`sites`) | 256 |
| ZIP compression ratio / member count | 100:1 / 65 (`spec` + 64 meshes) |
| Whole request body (`multipart`/ZIP) | 66 MiB (`64 MiB meshes + 1 MiB spec + 1 MiB overhead`) |
| Whole JSON request body | 2 MiB + 1 KiB |

Transport limits are enforced **while reading**: both the write-audit middleware
and the route check `Content-Length` up front and then accumulate the streamed
body chunk-by-chunk with a running cap, stopping as soon as the cap is crossed
(no full-body buffering first; multipart form parsing is wrapped with the same
capped receive, upload reads are chunked and capped, and JSON bodies use a
capped stream read). The middleware recognizes the route independently of path
spelling (trailing slashes such as `.../geometry-patch/` are capped too).

JSON hardening: UTF-8 only; duplicate object keys rejected; `NaN`, `Infinity`
and `-Infinity` rejected; integers/numbers beyond `2^53` rejected; deeply
nested JSON rejected; unknown keys rejected (`extra="forbid"` semantics).

### 1.3 STL format and coordinate frame

STL files are **metric local STLs**: binary (little-endian, exact
`84 + 50 * triangle_count` length) or ASCII STL, with vertex coordinates in
metres in the **geom-local frame**. Replacing a mesh resets the `<mesh>`
asset to `scale="1 1 1"` and removes `refpos`/`refquat`, so for geom
`pos`/`quat` the compiled body-frame vertex is:

```
p_body = geom.pos + R(geom.quat) @ v_metric_local
```

This is the inverse of the workspace manifest vertex transform (§2.4 of
[blender-workspace-schema.md](blender-workspace-schema.md)) after setting
`scale = [1,1,1]`, `ref_pos = [0,0,0]`, `ref_quat = identity`.

Rejected STL inputs: empty files, zero triangles, count/size mismatch,
malformed ASCII structure, non-finite coordinates or normals, coordinates
beyond 1000 m, any degenerate zero-area triangle (including collinear or
repeated vertices).

---

## 2. `replacement_spec.json` — schema v1

Top-level object (unknown keys rejected):

| Key | Type | Required | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | yes | Exactly `"1.0"` |
| `kind` | string | yes | Exactly `"orbit.replacement_spec"` |
| `revision_id` | string | yes | `manifest.source.revision_id` (the workspace revision the patch was authored against) |
| `source_hashes` | object | one binding form | Exact copy of `manifest.source.source_hashes` (bundle-relative path → lowercase sha256 hex) |
| `root_mjcf_sha256` | string | with `content_sha256` | Alternative binding: `manifest.source.root_mjcf_sha256`; must be accompanied by `content_sha256` |
| `content_sha256` | string | with `root_mjcf_sha256` | Alternative binding: `manifest.source.content_sha256` |
| `meshes` | array | no (default `[]`) | Mesh operations (§2.1) |
| `geoms` | array | no (default `[]`) | Geom operations (§2.2) |
| `sites` | array | no (default `[]`) | Site operations (§2.3) |

At least one operation must be present. A spec must bind to the workspace via
`source_hashes`, or via both `root_mjcf_sha256` and `content_sha256`; when a
hash key is present it is always checked. Binding mismatches are rejected as
stale (`409 STALE_GEOMETRY_PATCH`).

Numbers are finite JSON numbers (`-2^53 <= n <= 2^53`; booleans are not
numbers). Vectors are arrays of exactly the stated length. Quaternions are
`[w, x, y, z]`, non-zero, and normalized when written. Names are non-empty
strings of at most 200 characters with no control characters and no leading or
trailing whitespace; new names (`action: "add"`) additionally must not start
with the reserved synthetic prefix `__orbit_unnamed_`.

### 2.1 `meshes[]`

| Action | Keys | Meaning |
| --- | --- | --- |
| `replace` | `action`, `source_path`, optional `geoms` or `all_users` | Replace an existing bundle mesh file (`source_path` must match at least one manifest `meshes[].source_path`) |
| `add` | `action`, `name`, `source_path` | Add a new named `<mesh>` and a new bundle file at `source_path` |

* `source_path` is a canonical relative `.stl` path.
* `replace` requires `meshes/<source_path>` in the package; all `<mesh>`
  elements whose resolved `compiler meshdir`/`assetdir` + `file` equals
  `source_path` (including elements in `<include>` fragments) get
  `scale="1 1 1"` and have `refpos`/`refquat` removed.
* **Shared mesh/file protection:** a replaced mesh file may be referenced by
  multiple geoms. If more than one named manifest geom uses it, `geoms` must
  list **every** affected manifest geom id (exact set, each named/patchable),
  or every affected geom may be explicitly named by a geom update operation in
  the same spec; otherwise the replacement is only allowed when the file is
  used by at most one geom. Missing or extra names are rejected.
* **Unnamed users / explicit opt-in (`all_users`):** when any geom using the
  file is unnamed (`patchable: false`, e.g. unnamed visual geoms sharing a mesh
  with named collision geoms), naming is impossible; the mesh replace **must**
  set `"all_users": true`, meaning every geom using that file is intentionally
  changed. `all_users` is a boolean and cannot be combined with `geoms`. The
  compiled guard then allows exactly the mesh `scale` reset to `1 1 1` and the
  mesh AABB `size` change for every named and unnamed geom using the file;
  every other field must remain identical. The Blender add-on should emit
  `all_users: true` when replacing a mesh file shared with unnamed geoms.
* `add` requires a mesh name that does not collide with any existing manifest
  mesh id/name or protected pattern, a `source_path` that does not already
  exist in the bundle and lies under the root `<compiler meshdir>` or
  `<compiler assetdir>` (bundle root if neither is set; `meshdir` wins when
  both are present), and inserts
  `<mesh name="..." file="<path relative to meshdir>" scale="1 1 1"/>` into the
  root `<asset>` (creating `<asset>` if absent; inserted before `<worldbody>`).
* Inline (no-file) meshes cannot be targeted because they have no
  `source_path`.

### 2.2 `geoms[]`

All existing-element targets use manifest geom `id` (`id == name` for named
elements). Any geom with `patchable: false` (unnamed geoms with synthetic ids,
including `__orbit_unnamed_geom_*`) is refused.

| Action | Exact keys | Fields |
| --- | --- | --- |
| `delete` | `action`, `id` | Deletes the named `<geom>` element |
| `update` | `action`, `id` + at least one field | Optional: `pos`, `quat`, `size`, `rgba`, `material`, `mesh`, `contype`, `conaffinity`, `group`, `class` |
| `add` | `action`, `name`, `body`, `type` + optional fields | Optional: `mesh`, `pos`, `quat`, `size`, `rgba`, `material`, `contype`, `conaffinity`, `group`, `class` |

Field rules:

* `pos`: 3 finite numbers (m, body frame); `quat`: non-zero 4-vector (`wxyz`);
  `size`: 3 numbers, non-negative, `size[0] > 0`; **`size` is refused on mesh
  geoms** (add or update: the mesh file defines its extents) with a clear
  validation error; `rgba`: 4 numbers in `[0, 1]`, and **`rgba` cannot be
  combined with a non-null `material`** in the same geom/site op (use one or
  the other; both are refused at spec validation); 
  `material`: non-empty string or `null` (removes the attribute on update;
  on `add`, `null` omits the attribute instead of writing `"None"`);
  `class`: non-empty string or `null` (same: removes on update, omits on add);
  `contype`, `conaffinity`, `group`: integers in `[0, 2^30 - 1]`.
* `mesh` is only valid when `type == "mesh"` (required on add; on update the
  target must already be a mesh geom) and must reference an existing **named**
  manifest mesh or a mesh added in the same spec.
* `add` requires a body that exists and is patchable (`world` and unnamed
  bodies are refused), and a new name that does not collide with existing or
  added geom ids/names.
* Deleting/updating the same geom twice in one spec is rejected.
* Updating a geom that uses a mesh protected by `robot_profile.json`
  (`protected_parts`) so that its mesh changes, or deleting it, is refused.

### 2.3 `sites[]`

| Action | Exact keys | Fields |
| --- | --- | --- |
| `delete` | `action`, `id` | Deletes the named `<site>` element |
| `update` | `action`, `id` + at least one field | Optional: `type`, `pos`, `quat`, `size`, `rgba`, `material`, `group` |
| `add` | `action`, `name`, `body` + optional fields | Optional: `type`, `pos`, `quat`, `size`, `rgba`, `material`, `group` |

Site `id` must be patchable (named); `type` defaults to `"sphere"` on add and
must be one of the manifest geom types. Field validation mirrors geoms, except
sites have no `mesh`/`contype`/`conaffinity`/`class`.

### 2.4 Pose rewriting and XML attribute removal

When an `update` includes `pos` or `quat` (or `size` on an element with
effective `fromto`), the patch writes **both** `pos` and `quat`:

* provided `pos`/`quat` win; missing components fall back to the manifest's
  compiled declared values (`geoms[].pos/quat` or `sites[].pos/quat`);
* `euler`, `axisangle`, `xyaxes`, `zaxis` and `fromto` are removed from the
  element (explicit `pos`/`quat` and `size` take over);
* if effective `fromto` was present on a geom (or `size` is provided), the
  `size` attribute is rewritten from the spec or, when omitted, from the
  manifest compiled size. Capsule/cylinder write `[radius, half_length]`,
  sphere writes `[radius]`, other types write all three values;
* **`<frame>` ancestors in the expanded model:** pose/fromto/size updates on
  a geom or site nested inside any `<frame>` — including a frame in a parent
  document wrapping an `<include>` whose content is edited, or a frame in an
  already frame-wrapped included document — are refused
  (`400 INVALID_GEOMETRY_PATCH`) rather than writing frame-relative values;
  flatten the frame into the parent body first. Frame wrapping is propagated
  through include edges when reachable XML is loaded. Non-pose updates
  (rgba/material/class/group) remain allowed;
* **inherited `fromto`:** multiple top-level `<default>` blocks are merged
  like MuJoCo, and named classes inherit the merged main defaults. Existing
  default blocks are never edited. If effective `fromto` comes from the
  anonymous main default (directly or through named classes), any pose/size
  rewrite is **refused** (`400 INVALID_GEOMETRY_PATCH`) with a message telling
  the user to make `fromto` explicit on the element (or move it to a named
  class) first. If a **named** default class explicitly declares `fromto`, the
  patcher appends a brand-new top-level `<default>` block containing a unique
  `__orbit_patch_<kind>_<id>` class (copied resolved attributes minus
  `fromto`), switches the element to that class, and writes the requested
  pose/size; existing default blocks are left untouched. Combining an explicit
  `class` whose defaults explicitly contain `fromto` with a pose/size rewrite
  is refused;
* default classes still apply for any attribute not explicitly given; when the
  element lives in an `<include>` fragment, that fragment file is edited.

`update` without pose fields only touches the listed attributes. `add`
elements are inserted into the target body in the file that owns that body
(`<include>` fragments included), before the first `site`/`camera`/`body`
(geom) or `camera`/`body` (site). `add` with `material: null`/`class: null`
omits those attributes (no `"None"` attribute is written).

### 2.5 Diff object

Both dry-run and apply return:

```json
{
  "added":   [{"kind": "mesh|geom|site", "id": "...", ...}],
  "changed": [{"kind": "mesh|geom|site", "id": "...", "before": {...}, "after": {...}}],
  "removed": [{"kind": "geom|site", "id": "...", "before": {...}}]
}
```

`before`/`after` snapshots contain the relevant MJCF attributes (`name`,
`type`, `pos`, `quat`, `size`, `rgba`, `material`, `mesh`, `class`, `contype`,
`conaffinity`, `group`, `euler`, `axisangle`, `xyaxes`, `zaxis`, `fromto`,
`refpos`, `refquat`, `scale`, `file`). Mesh changes show `sha256` digests.

---

## 3. Validation and server pipeline

1. **Package and spec validation** (shared `orbit_blender.patch`): limits,
   hardened JSON, STL validation, unknown keys, types/ranges, exact mesh file
   bijection (`meshes/<source_path>` iff referenced).
2. **Context and staleness**: target model/revision must exist; `revision_id`
   must equal the target revision; the target revision must be the latest
   revision number for the model (patching an older branch is stale);
   `source_hashes` (or the root/content hash pair) must match the revision's
   workspace manifest and its actual source bundle. Stale →
   `409 STALE_GEOMETRY_PATCH`.
3. **Manifest/patchability/profile rules** (shared): targets must exist and be
   `patchable: true`; new names/bodies/meshes must satisfy collision rules;
   `robot_profile.json` `protected_parts` refuses replacing protected meshes,
   changing a geom away from a protected mesh, or deleting a geom that uses
   one. Profile parsing/validation failures are `422 INVALID_ROBOT_PROFILE`.
4. **XML patch** (shared, in-memory copy): reachable XML files are rooted at
   `root_mjcf` and follow `<include file/href>`. Nested includes resolve like
   MuJoCo: relative to the **main model directory** first, then relative to the
   including file's directory (candidates are resolved independently, so
   `../` references valid from the including file's directory still work);
   both the patch loader and package containment validation follow this order.
   DTD/XML entities are rejected; comments and untouched files are preserved.
   If deletions leave an included fragment with no element children (comments
   or PIs only), its `<include>` element(s) are detached, the empty file is
   removed from the new bundle and listed in `changed_files`, and nested
   fragments that become empty are cleaned up in turn, because MuJoCo rejects
   empty include files.
5. **Dangling reference check** (backend): deleting named geoms/sites is
   checked against:
   * the parent revision's inherited `ParameterOverride`s targeting that
     `geom`/`site` name;
   * every `TaskRevision` in the model's project **plus every task revision in
     any project whose `role_binding.model_revision_id` equals the target
     revision**: `role_binding.target_sites`,
     `scene.sensors.feet_contact.geom_names`,
     `scene.sensors.foot_height.site_names`, `scene.collisions.geom_names` and
     `collisions.overrides[].geom_names` (regex `re.match` like task
     validation), and builtin/plugin component params that reference
     `geom`/`site` names (e.g. `geom_names`, `site_names`,
     `foot_site_names`, registry `ref_params`). Body-name references (for
     example `self_collision`/`angular_momentum` body names) are
     never confused with geom names.
   Dry-run returns them in `dangling_references` and marks
   `validation_status: "invalid"`; apply is refused with
   `409 GEOMETRY_PATCH_CONFLICT` and the list in `error.details`.
6. **Compile verification**: both the parent and patched bundles are compiled
   on CPU with inherited overrides. The patched result must compile with no
   errors, and is compared against the parent compiled `MjModel`:
   * **Kinematics invariants**: identical body count/order/names/parents and
     body `pos`/`quat`; identical joint count/order/names/types/owning
     bodies/axes/anchors/limited flags/ranges/reference poses and DOF/qpos
     layout.
   * **Mass/inertia validity**: every non-world body has finite mass `> 0`,
     finite non-negative principal inertia not all zero satisfying the
     triangle inequality (`I1 + I2 >= I3` within tolerance), finite inertial
     frame and unit `iquat`; total mass is positive.
   * **Protected parts on the compiled result:** for every `protected_parts`
     mesh, its manifest record (`source_path`, `scale`, `ref_pos`, `ref_quat`,
     name) must be unchanged, and each protected geom must keep the same
     mesh/type/body; effective pose/size/contact/material/role fields may only
     change when explicitly requested. This catches indirect changes made via
     `class`/`childclass` default switches.
   * **General compiled geometry guard:** every manifest element not named by
     the spec (geoms, sites, meshes, body frames/tree, joints, materials,
     cameras) must be identical to the parent. Unnamed elements are matched by
     **content** rather than their index-based `__orbit_unnamed_*` ids, so
     adding/deleting a named sibling that shifts synthetic ids does not reject
     a valid edit. Every named element touched by the spec is checked against
     the request fields (`pos`, `quat`, `size`, `mesh`, `material`, `rgba`,
     `contype`, `conaffinity`, `group`, `type`, `class`, `body` and mesh
     `scale`/`ref_pos`/`ref_quat` reset), and **all unrequested geometry fields
     (`pos`, `quat`, `size`) must equal the parent** (this guard alone catches
     frame-relative rewrites even if frame detection were disabled). Size
     changes implied by the request are allowed: a `class` update may change
     effective default `size`, and a mesh replace may change the AABB `size`
     (and reset `scale` to 1 1 1) of every affected geom, including unnamed
     users under `all_users: true`; all other fields must match parent.
   * **Profile collision rules**: when `robot_profile.json` exists, a preview
     manifest is built from the patched compiled model and
     `check_collision_rules` must report no violations.
   Failures reject apply with `422 GEOMETRY_PATCH_REJECTED` (details list);
   dry-run reports them in `compile`/`invariants`/`diagnostics`.
7. **Apply**: `create_bundle_revision` receives `require_latest_parent=True`.
   It rechecks that the parent is still the latest revision both before
   writing and immediately before inserting the new revision row; a concurrent
   revision (or a unique revision-number conflict) discards any newly written
   files and returns `409 STALE_GEOMETRY_PATCH`. Otherwise it stores the new
   revision's bundle under `revisions/<new_revision_id>/original/`,
   `compiled.xml`, records audit/event `apply_geometry_patch` and returns the
   new revision. The original bundle is never written.

### Dry-run

`dry_run=true` runs steps 1–6 only. It returns `diff`, `changed_files`,
`dangling_references`, `compile`, `invariants`, `validation_status`,
`diagnostics`, `structure`, preview `files` hashes and `mesh_stats`. It writes
no artifacts, no revision rows, no marker/compiled files and no audit rows
(the write-audit middleware is suppressed for dry-run **including failed
dry-run requests**, as soon as dry-run is identified from query/form/body).

---

## 4. HTTP endpoint

`POST /api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch`

### Request forms

1. **Multipart** (`spec` + repeated `meshes`):
   * `spec`: upload `replacement_spec.json` (≤ 1 MiB)
   * `meshes`: zero or more STL uploads; each filename is either
     `meshes/<source_path>` (canonical) or `<source_path>` (the server prefixes
     `meshes/`)
   * `dry_run`: form field `true`/`false` (also accepted as query parameter
     `?dry_run=true`)
   * `created_by`: `gui` | `cli` | `mcp` (default `gui`; `X-Orbit-Actor` header
     overrides as elsewhere)
2. **ZIP archive** (`file`):
   * `file`: `.zip` with `replacement_spec.json` and `meshes/<source_path>`
     members; or a `.json` file containing only a spec (no meshes)
   * `dry_run` / `created_by` as above (form field or query parameter)
3. **JSON** (no STL payloads): `{"spec": {…}, "dry_run": true, "created_by":
   "gui"}` or a bare spec object. Use for operations that do not reference
   mesh files. Duplicate object keys (in the wrapper or spec), `NaN`/
   `Infinity` and oversized bodies are rejected with 400/413. Corrupt,
   truncated, unknown-compression or CRC-failing ZIP archives are also 400
   `INVALID_GEOMETRY_PATCH`.

### Response (`200 OK`)

```json
{
  "model_id": "mdl_...",
  "revision_id": "mrev_parent",
  "new_revision_id": "mrev_new_or_null",
  "new_revision_number": 2,
  "dry_run": false,
  "validation_status": "valid",
  "diagnostics": [{"level": "WARNING|ERROR", "code": "...", "message": "...", "target": "..."}],
  "structure": {"bodies": [], "joints": [], "geoms": [], "sites": [], "actuators": [], "sensors": [], "tendons": []},
  "files": [{"relative_path": "...", "sha256": "...", "size_bytes": 0}],
  "content_sha256": "…",
  "diff": {"added": [], "changed": [], "removed": []},
  "changed_files": ["assets/link.stl", "parts.xml", "robot.xml"],
  "dangling_references": [],
  "compile": {"ok": true, "error": null, "diagnostics": []},
  "invariants": {
    "compiled": true,
    "kinematics_unchanged": true,
    "mass_inertia_valid": true,
    "profile_collision_rules_valid": true,
    "protected_parts_valid": true,
    "compiled_geometry_matches_request": true,
    "problems": []
  },
  "mesh_stats": {"assets/link.stl": {"triangles": 4, "bounds_min": [], "bounds_max": [], "size": []}},
  "warnings": []
}
```

For dry-run, `new_revision_id`/`new_revision_number`/`content_sha256` are
`null`; `validation_status` is `"invalid"` if compilation, invariants, profile
rules or dangling references fail, while `compile`/`dangling_references`
describe why.

### Errors

Standard envelope `{"error": {"code", "message", "details"}}`.

| Status | Code | Cause |
| --- | --- | --- |
| 404 | `NOT_FOUND` | model or revision missing |
| 400 | `INVALID_GEOMETRY_PATCH` | malformed/unsafe package or spec, unknown or non-patchable target, protected mesh, invalid/degenerate STL, XML target missing |
| 409 | `STALE_GEOMETRY_PATCH` | `revision_id` mismatch, non-latest target revision, source hash mismatch |
| 409 | `GEOMETRY_PATCH_CONFLICT` | apply would leave dangling override/task name references (`details` list) |
| 422 | `GEOMETRY_PATCH_REJECTED` | patched MJCF fails compile, kinematic invariant, mass/inertia validity or profile collision rules |
| 422 | `INVALID_ROBOT_PROFILE` | revision profile invalid during workspace/context build |
| 413 | `HTTP_ERROR` | upload exceeds size limit |

Unknown fields in request responses follow the backend's standard error
envelope; invalid booleans/actor values return `422`.

---

## 5. Shared API (`tools/orbit_blender/patch.py`)

Pure-stdlib entry points usable from Blender and the backend:

* `parse_replacement_spec(data) -> dict` — hardened parse + structural
  validation.
* `validate_replacement_spec(spec, *, manifest=None, profile=None,
  available_mesh_files=None, existing_files=None) -> dict` — structural
  validation plus optional manifest/staleness/patchability/protection checks;
  returns normalized spec.
* `validate_patch_against_manifest(spec, manifest, *, profile=None,
  available_mesh_files=None, existing_files=None)` — raises
  `PatchStaleError` or `PatchValidationError`.
* `validate_patch_package(spec_bytes, package_mesh_files, *, manifest=None,
  profile=None, existing_files=None) -> (spec, mesh_bytes_by_source_path,
  stl_stats)` — validates the whole package including `meshes/...` members.
* `validate_stl_bytes(data) -> dict` — STL validation/statistics.
* `apply_geometry_patch(files, *, root_mjcf, spec, mesh_bytes, manifest,
  profile=None) -> AppliedGeometryPatch` — in-memory XML/file patch returning
  new files, changed paths, diff and mesh stats.

Errors: `PatchValidationError` (`INVALID_GEOMETRY_PATCH`) and
`PatchStaleError` (`STALE_GEOMETRY_PATCH`) in `orbit_blender.errors`.

PET-188 should vendor `orbit_blender.patch` (like the other pure modules), read
the workspace with `read_workspace_zip`, emit `revision_id` +
`source_hashes` from `manifest.source`, reference mesh `source_path`s from
`manifest.meshes`, and export replacement STLs in metres in the geom-local
frame.
