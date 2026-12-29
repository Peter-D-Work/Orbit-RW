# Blender Workspace Schema (ORW-75 / PET-186)

This document is the normative contract for the Blender ↔ MJCF Phase 1
workflow. PET-187 (geometry patch write-back) and PET-188 (Blender add-on and
Model Studio UI) build on it; changes to any field or rule below require a
schema version bump and a documentation update.

The shared core lives in [`tools/orbit_blender/`](../../tools/orbit_blender/).
It has **no `bpy` and no `orbit_backend` dependencies**:

| Module | Depends on | Purpose |
| --- | --- | --- |
| `orbit_blender.errors` | stdlib | Validation error types (`ManifestValidationError`, `ProfileValidationError`, `WorkspaceValidationError`) |
| `orbit_blender.paths` | stdlib | Portable relative-path and MJCF reference resolution |
| `orbit_blender.manifest` | stdlib | Manifest v2 constants, geom role classification, `validate_manifest` |
| `orbit_blender.profile` | stdlib | `robot_profile.json` parsing, validation, protected-part and collision-rule helpers |
| `orbit_blender.workspace` | stdlib | Deterministic workspace ZIP builder and verified reader |
| `orbit_blender.mjcf` | `mujoco` | Builds manifest v2 from `MjSpec` + compiled `MjModel` |
| `orbit_blender.patch` | stdlib | `replacement_spec.json` parsing/validation, STL checks, in-place XML write-back (PET-187; see [blender-geometry-patch.md](blender-geometry-patch.md)) |
| `orbit_blender.addon` | stdlib | Pure Blender add-on core (PET-188): untrusted workspace scene plan, mesh transform placement, scene snapshot -> validated patch package, STL parse/encode, add-on metadata (see [blender-addon.md](../product/blender-addon.md)) |

Importing `orbit_blender` (and the `manifest`, `profile`, `workspace`,
`paths`, `errors`, `patch` submodules) never imports `mujoco` or `orbit_backend`
(enforced by a test). Only `orbit_blender.mjcf` imports MuJoCo, so Blender's
Python can vendor the package and use everything except extraction.

The backend bridge is `backend/src/orbit_backend/blender/builder.py`; the
endpoint lives in `backend/src/orbit_backend/mjcf/routes.py`.

---

## 1. Conventions

* **Units are SI**: metres (`m`), radians (`rad`), kilograms (`kg`),
  `kg*m^2`. MuJoCo's compiled model already converts `compiler angle="degree"`
  and `units`/mesh scaling, so manifest values are always SI regardless of the
  MJCF authoring units.
* **Quaternions are `[w, x, y, z]`**, right-handed, MuJoCo's convention.
  MuJoCo's Z-up world frame applies (only local transforms are exported).
* **Transforms are parent-relative** (`body.pos`/`body.quat` relative to
  `body.parent`; geom/site/camera/joint poses relative to their owning body).
  No forward kinematics is applied; joint values are the MJCF zero
  configuration.
* **Arrays are ordered by MJCF declaration order** after MuJoCo expands
  `<include>` and flattens the body tree: `bodies` is world-first pre-order;
  `joints`, `geoms`, `sites`, `cameras` follow `MjSpec` declaration order
  (which equals compiled model order). To recover a body's joints/geoms in
  order, filter the flat list by `body == <body id>`.
* **Sources of truth**: `MjSpec` (loaded from disk, so `<include>` is already
  expanded and default-class fields are resolved into element fields) plus the
  compiled `MjModel` for effective values. Poses/sizes/orientations come from
  the compiled model so `euler`/`axisangle`/`xyaxes`/`zaxis`/`fromto` and
  default inheritance are resolved. Mesh geoms use the **declared** pose: the
  compiled mesh recentring frame (`mesh_pos`/`mesh_quat`) is removed, because
  the workspace ships the raw mesh file and the mesh `scale` is applied by the
  consumer.
* **Ids and patchability**: every element has a unique `id`, a `name`
  (the MJCF `name` or `null` when unnamed), and — for bodies, joints, geoms,
  sites and cameras — a boolean `patchable`. `id == name` holds **if and only
  if** the element is named (`name != null`). Named elements are
  `patchable: true` except the world body (`id: "world"`, `name: "world"`,
  `parent: null`, `patchable: false`). Unnamed elements have `name: null`,
  `patchable: false` (explicitly **not** patchable by XML name for PET-187),
  and a manifest-local synthetic id `__orbit_unnamed_<kind>_<index>` (e.g.
  `__orbit_unnamed_geom_3`, using the zero-based `MjSpec` declaration index
  after `<include>` expansion). The allocator reserves every MJCF name in the
  same kind, so a synthetic id never collides with a named element; a `_2`,
  `_3`, … suffix is appended only if a synthetic id itself collides. All
  cross-references use `id`, never `name`. PET-187 must refuse patches that
  target any element with `patchable: false` (the world body is immutable and
  unnamed elements cannot be addressed safely in XML). A geom's `mjcf_class`
  is the resolved default-class name (e.g. `main`, `visual`, `collision`,
  `self_collision_only`) and is informational.
* **Strict objects**: every object has exactly the listed keys. Unknown keys
  fail validation (`extra="forbid"` semantics) so typos are caught in tests,
  the backend, and the add-on.

---

## 2. `scene_manifest.json` — schema v2

Top-level object (exact keys):

| Key | Type | Value / meaning |
| --- | --- | --- |
| `schema_version` | string | Exactly `"2.0"` |
| `kind` | string | Exactly `"orbit.scene_manifest"` |
| `length_unit` | string | Exactly `"m"` |
| `angle_unit` | string | Exactly `"rad"` |
| `mass_unit` | string | Exactly `"kg"` |
| `inertia_unit` | string | Exactly `"kg*m^2"` |
| `quaternion_order` | string | Exactly `"wxyz"` |
| `source` | object | Revision binding and source hashes (§2.1) |
| `counts` | object | Derived counts (§2.2) |
| `materials` | array | Material records (§2.3) |
| `meshes` | array | Mesh asset records (§2.4) |
| `bodies` | array | Body tree records (§2.5) |
| `joints` | array | Joint records (§2.6) |
| `geoms` | array | Geom records (§2.7) |
| `sites` | array | Site records (§2.8) |
| `cameras` | array | Camera records (§2.9) |

### 2.1 `source`

| Key | Type | Meaning |
| --- | --- | --- |
| `project_id` | non-empty string | Owning project id |
| `model_id` | non-empty string | Robot model id |
| `model_name` | non-empty string | Model display name at export time |
| `revision_id` | non-empty string | Model revision id this workspace was built from |
| `revision_number` | int ≥ 1 | Revision number |
| `parent_revision_id` | string \| null | Parent revision id |
| `content_sha256` | sha256 hex (64 lowercase) | `ModelRevision.content_sha256` (root MJCF sha for the initial revision, compiled XML sha for override/absolute revisions) |
| `compiled_mjcf_sha256` | sha256 hex | sha256 of the UTF-8 `compiled.xml` produced for this export (after overrides) |
| `source_bundle_artifact_id` | string \| null | Revision's own bundle artifact id when it carries/inherits one (ORW-74); `null` when the model base bundle is used |
| `source_bundle_sha256` | sha256 hex | sha256 stored on the bundle `Artifact` row (root MJCF digest) |
| `root_mjcf` | relative path | Root MJCF path relative to the source bundle root, canonical POSIX |
| `root_mjcf_sha256` | sha256 hex | Must equal `source_hashes[root_mjcf]` |
| `profile` | object \| null | `{"path": "robot_profile.json", "source_path": <bundle-relative path>, "sha256": <hex>}` when a profile is present, else `null` |
| `source_hashes` | object | Map of **every file in the revision's resolved source bundle** (bundle-relative canonical POSIX path → lowercase sha256 hex), non-empty. Includes root MJCF, `<include>` fragments, meshes, textures, and `robot_profile.json` if present. |

`source_hashes` keys are relative to the **source bundle root** (the directory
from which `root_mjcf` is resolved, i.e. `original/` for the base bundle or
`revisions/<rev>/original/` for a revision bundle), not to the workspace ZIP.
`compiled_mjcf_sha256` is the digest of the compiled XML actually exported, not
necessarily of a file in `source_hashes` (overrides exist only in the compiled
XML). Before hashing (and before storing/returning `compiled.xml`), absolute
paths under MuJoCo's temporary extraction directory are rewritten back to
bundle-relative paths, so `compiled_mjcf_sha256` is deterministic across
exports and temporary server paths never appear in manifests, compiled XML or
API error messages. Mesh paths resolved absolutely by MuJoCo (for example
meshes declared in an `<include>` fragment inside a subdirectory) are mapped
back to bundle-relative `source_path` values the same way.

**Staleness rule for PET-187**: an incoming geometry patch must carry the
workspace's `revision_id` plus `source_hashes` (or root/content hashes). The
server rejects a patch whose recorded revision id or source hashes differ from
the current revision's manifest/source bundle.

### 2.2 `counts`

Exact keys (all non-negative integers, must equal the actual list lengths):

```json
{
  "bodies": 0, "joints": 0, "geoms": 0,
  "visual_geoms": 0, "collision_geoms": 0, "self_collision_only_geoms": 0,
  "sites": 0, "cameras": 0, "meshes": 0, "materials": 0
}
```

### 2.3 `materials[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique material id |
| `name` | string \| null | MJCF material name |
| `rgba` | `[r,g,b,a]` numbers | Material colour, 0–1 |

Taken from `<asset><material>` definitions (resolved defaults).

### 2.4 `meshes[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique mesh id referenced by `geoms[].mesh` |
| `name` | string \| null | MJCF mesh name (MuJoCo auto-names unnamed meshes from the file stem) |
| `source_path` | relative path \| null | Bundle-relative path resolved from `compiler meshdir` + mesh `file` (canonical POSIX, contained in the bundle); `null` for inline (no-file) meshes |
| `workspace_path` | relative path \| null | Workspace ZIP path; always `"meshes/" + source_path` when `source_path` is set, else `null` |
| `scale` | `[sx,sy,sz]` numbers ≠ 0 | Per-axis mesh scale from the MJCF `<mesh scale=...>` (default `[1,1,1]`); negative components mirror the mesh |
| `ref_pos` | `[x,y,z]` numbers | Mesh reference position from `<mesh refpos=...>` (m, default `[0,0,0]`) |
| `ref_quat` | `[w,x,y,z]` numbers (unit, non-zero) | Mesh reference orientation from `<mesh refquat=...>` (default identity) |

`source_path` must be a key in `source.source_hashes`.

**Mesh vertex transform.** For a raw mesh-file vertex `v` (in the file's own
units) referenced by a mesh geom, the exact body-frame position matching the
compiled MuJoCo model is:

```
p_body = geom.pos
       + R(geom.quat) @ ( scale ⊙ R(mesh.ref_quat)^T @ (v - mesh.ref_pos) )
```

where `R(q)` is the rotation matrix of a `wxyz` quaternion, `R(ref_quat)^T`
is rotation by the conjugate quaternion, and `⊙` is component-wise
multiplication by `mesh.scale`. Consumers must apply `ref_pos`/`ref_quat`
subtraction/rotation before component-wise scaling; omitting them produces
wrong geometry whenever the mesh declares `refpos`/`refquat`. The manifest's
geom `pos`/`quat` is the declared geom pose (MuJoCo's compiled mesh
recentring/orientation frame already removed), so the formula above with the
mesh fields reproduces compiled `MjModel` vertex positions (verified against
`MjModel.geom_xpos`/`geom_xmat`/`mesh_vert` in tests, including non-uniform
and negative scales).

### 2.5 `bodies[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique body id; the world body is always exactly `"world"` |
| `name` | string \| null | MJCF body name (`"world"` for world) |
| `parent` | string \| null | Parent body id; `null` only for `"world"`; top-level MJCF bodies have parent `"world"` |
| `pos` | `[x,y,z]` numbers | Body origin in parent frame (compiled, m) |
| `quat` | `[w,x,y,z]` numbers | Body orientation in parent frame (compiled, unit) |
| `mjcf_class` | string \| null | Resolved default class name |
| `inertial` | object \| null | Effective inertia for non-world bodies; `null` for `"world"` |
| `patchable` | boolean | `false` for the world body and unnamed bodies; `true` for named non-world bodies (`id == name`) |

`inertial` object (exact keys):

| Key | Type | Meaning |
| --- | --- | --- |
| `pos` | `[x,y,z]` | Centre of mass in the body frame (compiled `body_ipos`, m) |
| `quat` | `[w,x,y,z]` | Orientation of the principal inertia frame relative to the body frame (compiled `body_iquat`) |
| `mass` | number ≥ 0 | Mass (kg, compiled `body_mass`) |
| `inertia` | `[Ixx,Iyy,Izz]` numbers ≥ 0 | Principal moments of inertia about the COM in the `quat` frame (kg·m², compiled `body_inertia`) |
| `explicit` | boolean | `true` when the MJCF/override supplied an explicit `<inertial>` (`explicitinertial`); `false` when MuJoCo derived it from geoms |

Bodies form a tree rooted at `"world"`; parent cycles and dangling parents are
rejected.

### 2.6 `joints[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique joint id |
| `name` | string \| null | MJCF joint name |
| `body` | body id | Owning body id |
| `type` | enum | `"free"`, `"ball"`, `"slide"`, `"hinge"` |
| `axis` | `[x,y,z]` | Joint axis in body frame (compiled `jnt_axis`) |
| `pos` | `[x,y,z]` | Joint anchor in body frame (compiled `jnt_pos`, m) |
| `range` | `[lo,hi]` numbers | Compiled `jnt_range`: hinge rad; slide m; ball `[0, max_angle]` rad; free `[0,0]` |
| `limited` | boolean | Compiled `jnt_limited` (whether `range` is enforced) |
| `ref` | number \| null | Reference position (`qpos0`) for `hinge`/`slide`; `null` for `ball`/`free` |
| `damping` | number | First-DOF damping (compiled `dof_damping` at `jnt_dofadr`) |
| `mjcf_class` | string \| null | Resolved default class name |
| `patchable` | boolean | `true` when the joint is named (`id == name`); `false` for unnamed joints |

### 2.7 `geoms[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique geom id |
| `name` | string \| null | MJCF geom name |
| `body` | body id | Owning body id (world-level geoms use `"world"`) |
| `type` | enum | `plane`, `hfield`, `sphere`, `capsule`, `ellipsoid`, `cylinder`, `box`, `mesh`, `sdf` |
| `role` | enum | `visual`, `collision`, `self_collision_only` (classification below) |
| `size` | `[x,y,z]` numbers | Compiled `geom_size` (semantics per MuJoCo geom type; for `mesh` it is the compiled AABB half-extent; for `capsule` `[radius, half-length, 0]` etc.) |
| `pos` | `[x,y,z]` | Declared geom origin in body frame (compiled pose with mesh recentring removed, m) |
| `quat` | `[w,x,y,z]` | Declared geom orientation in body frame (compiled pose with mesh recentring removed) |
| `rgba` | `[r,g,b,a]` | Effective colour: the referenced material's `rgba` when `material` is non-null, otherwise the compiled `geom_rgba` |
| `material` | material id \| null | Referenced material id |
| `mesh` | mesh id \| null | Mesh id; non-null iff `type == "mesh"` |
| `scale` | `[sx,sy,sz]` > 0 | Mesh scale for mesh geoms (same as the referenced mesh's `scale`); `[1,1,1]` for non-mesh geoms |
| `group` | int ≥ 0 | Compiled `geom_group` |
| `contype` | int ≥ 0 | Compiled `geom_contype` bitmask |
| `conaffinity` | int ≥ 0 | Compiled `geom_conaffinity` bitmask |
| `mjcf_class` | string \| null | Resolved default class name |
| `patchable` | boolean | `true` when the geom is named (`id == name`); `false` for unnamed geoms (`id` starts with `__orbit_unnamed_geom_`) |

**Role classification** (`classify_geom_role(contype, conaffinity)`, computed
from compiled masks):

1. `visual` — `contype == 0` **and** `conaffinity == 0` (never collides; the
   standard MuJoCo visual-geom convention, typically with `group="2"`).
2. `self_collision_only` — otherwise, when `contype == conaffinity` and
   `(contype & 1) == 0`. Such a mask has no bit 0, so it cannot collide with
   default-configured geoms or the world plane (default `contype=1
   conaffinity=1`) and only collides with geoms sharing its mask (e.g.
   `contype=2 conaffinity=2`, the HD1910 `self_collision_only` class).
3. `collision` — every other contacting geom (e.g. `1/1`).

### 2.8 `sites[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique site id |
| `name` | string \| null | MJCF site name |
| `body` | body id | Owning body id |
| `type` | enum | Same geom-type enum (`sphere` default) |
| `pos` | `[x,y,z]` | Compiled site position relative to body (m) |
| `quat` | `[w,x,y,z]` | Compiled site orientation relative to body (resolved from `euler`/`xyaxes`/…) |
| `size` | `[x,y,z]` | Compiled `site_size` (m) |
| `rgba` | `[r,g,b,a]` | Effective colour: the referenced material's `rgba` when `material` is non-null, otherwise the compiled `site_rgba` |
| `material` | material id \| null | Referenced material id |
| `group` | int ≥ 0 | Compiled `site_group` |
| `patchable` | boolean | `true` when named (`id == name`); `false` when unnamed |

### 2.9 `cameras[]`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | non-empty string | Unique camera id |
| `name` | string \| null | MJCF camera name |
| `body` | body id | Owning body id |
| `pos` | `[x,y,z]` | Compiled camera position relative to body (m) |
| `quat` | `[w,x,y,z]` | Compiled camera orientation relative to body (MuJoCo camera frame) |
| `fovy` | number > 0 | Vertical field of view in degrees (compiled `cam_fovy`) |
| `mode` | enum | `fixed`, `track`, `trackcom`, `targetbody`, `targetbodycom` (MuJoCo `cam_mode` 0–4) |
| `target_body` | body id \| null | Target body when `mode` is a target mode, else `null` (compiled `cam_targetbodyid`) |
| `patchable` | boolean | `true` when named (`id == name`); `false` when unnamed |

### 2.10 Validation

`orbit_blender.manifest.validate_manifest(manifest)` raises
`ManifestValidationError` (with `.problems`) on any violation: wrong
schema/kind/units, missing/unknown keys, duplicate ids, dangling references
(`body`, `body.parent`, `joint.body`, `geom.body`, `geom.mesh`,
`geom.material`, `site.body/material`, `camera.body/target_body`), wrong mesh
workspace path (`"meshes/" + source_path`), mesh source path missing from
`source_hashes`, root hash mismatch, non-finite numbers, out-of-range integers
(beyond `2^53`), bad quaternions (zero norm), zero mesh/geom scale components,
bad counts, body-tree cycles, `id != name` on named elements, synthetic ids on
named elements, or `patchable` inconsistent with `name`/world. `build_scene_manifest`
always runs this validation before returning.

---

## 3. `robot_profile.json` — schema v1 (optional)

A profile lives in the revision's source bundle **next to the root MJCF**:
`<dirname(root_mjcf)>/robot_profile.json` (bundle root when the root MJCF is at
the bundle root). It is optional. When absent, the workflow performs only
generic validation (compile, unchanged kinematics, positive mass, valid
inertia — implemented in PET-187); when present, it is parsed, validated and
copied verbatim into the workspace ZIP as `robot_profile.json`. An invalid
profile fails workspace export with HTTP 422 `INVALID_ROBOT_PROFILE`.

Top-level keys (unknown keys rejected; duplicate JSON keys rejected):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | `"1.0"` | Must be `"1.0"` when present |
| `protected_parts` | array of non-empty strings | `[]` | Case-sensitive shell glob patterns (`fnmatchcase`, supports `*`, `?`, `[...]`) matched against manifest **mesh** `id` or `name`. A mesh matching any pattern is protected from replacement/renaming. |
| `collision_rules` | array of rule objects | `[]` | See below |
| `variants` | array of variant objects | `[]` | See below |
| `materials` | object | `{}` | Map material name → `{"density_kg_m3": number > 0, "infill_factor": number in (0,1] (default 1.0)}`; unknown keys rejected |
| `hardware_mass_kg` | object | `{}` | Map mesh id/name → mass in kg (number > 0) |

Rule object (`collision_rules[]`):

| Key | Type | Required | Meaning |
| --- | --- | --- | --- |
| `body` | non-empty glob string | yes | Matched against body `id`s (includes `"world"`; patterns matching no body are reported as a violation by `check_collision_rules`) |
| `role` | enum | no (default `"collision"`) | One of `visual`, `collision`, `self_collision_only` |
| `name` | non-empty glob string | no | Optional glob matched against geom `id` (substring/wildcards; no template placeholders) |
| `exactly` | int ≥ 0 | one count constraint | Exactly this many matching geoms per matched body |
| `min` / `max` | int ≥ 0 | one count constraint | Bounds on the matching geom count per matched body; `min <= max`; cannot combine with `exactly` |

At least one of `exactly` or `min`/`max` is required.

Variant object (`variants[]`):

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | string matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` | Unique variant id |
| `root` | canonical bundle-relative path | Alternative root MJCF path; must exist in the revision's source bundle when validated during workspace export |

Parsing is hardened: invalid UTF-8/JSON, duplicate JSON object keys, deeply
nested JSON (`RecursionError`), integer literals beyond Python's JSON digit
limit, and integers beyond the safe numeric range are all reported as
`ProfileValidationError` (HTTP 422 `INVALID_ROBOT_PROFILE`), never a server
error. Numeric values must be finite and convertible to float; collision rule
counts are capped at 1,000,000.

Helpers in `orbit_blender.profile`:

* `parse_profile_bytes(data)` — UTF-8 + JSON parse, duplicate keys rejected.
* `validate_profile(profile, available_files=None)` — structural validation;
  returns a normalized dict with defaults filled in; when `available_files`
  (bundle-relative paths) is given, validates variant roots exist.
* `load_profile(data, available_files=None)` — parse + validate.
* `matches_pattern(pattern, value)` — case-sensitive `fnmatchcase`.
* `protected_mesh_ids(profile, manifest)` → set of matching mesh ids.
* `is_protected_mesh(profile, mesh_entry)` → bool.
* `check_collision_rules(profile, manifest)` → list of human-readable
  violation strings (empty when satisfied).

---

## 4. Workspace ZIP

Produced by `GET /api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace`
and by `orbit_blender.workspace.build_workspace_zip`.

### 4.1 Layout

| Member path | Presence | Content |
| --- | --- | --- |
| `workspace.json` | always | Workspace metadata and member index (§4.2) |
| `scene_manifest.json` | always | Manifest v2 (§2), UTF-8 JSON, 2-space indent, ASCII-escaped, trailing newline |
| `robot_profile.json` | only when a profile exists in the source bundle | **Verbatim** bytes of `<dirname(root_mjcf)>/robot_profile.json` from the revision bundle |
| `meshes/<source_path>` | one per distinct `meshes[].source_path` | Verbatim bytes of that mesh file from the revision bundle |

No MJCF XML, include fragments or textures are included; the ZIP is a
read-only export snapshot bound to the revision by hashes.

### 4.2 `workspace.json`

Exact keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `kind` | string | `"orbit.blender.workspace"` |
| `project_id`, `model_id`, `model_name`, `revision_id` | non-empty strings | Same as `manifest.source` |
| `revision_number` | int ≥ 1 | Same as `manifest.source` |
| `parent_revision_id` | string \| null | Same as `manifest.source` |
| `content_sha256` | sha256 hex | Same as `manifest.source` |
| `source_bundle_artifact_id` | string \| null | Same as `manifest.source` |
| `source_bundle_sha256` | sha256 hex | Same as `manifest.source` |
| `root_mjcf` | relative path | Same as `manifest.source` |
| `source_hashes` | object | Identical copy of `manifest.source.source_hashes` |
| `manifest` | `{"path": "scene_manifest.json", "sha256": hex, "size_bytes": int}` | Manifest member index |
| `profile` | `null` or `{"path": "robot_profile.json", "source_path": <bundle-rel>, "sha256": hex, "size_bytes": int}` | Profile member index; mirrors `manifest.source.profile` (path/source_path/sha256) |
| `entries` | non-empty array of `{"path": <workspace-rel>, "sha256": hex, "size_bytes": int}`, sorted by `path` | Index of **every** member except `workspace.json` (manifest, profile, meshes) |

### 4.3 Determinism and safety

* The ZIP is **byte-deterministic** for the same revision state: members are
  written sorted by path, with fixed timestamp `1980-01-01 00:00:00`, Unix
  permissions `0644`, and deterministic JSON. Members are DEFLATE-compressed
  only when the compressed ratio stays safely ≤ 50:1; highly compressible
  members (for example zero-filled meshes) are stored uncompressed
  (`ZIP_STORED`, ratio 1:1) so the writer never emits an archive its own
  reader rejects with the 100:1 compression-ratio guard.
* `orbit_blender.workspace.read_workspace_zip(data)` returns
  `WorkspaceContents(workspace, manifest, profile, files)` after verifying:
  member paths are canonical relative POSIX paths, no duplicate paths, no
  symlinks, member count ≤ 1024, member size ≤ 64 MiB, total ≤ 256 MiB,
  compression ratio ≤ 100; every `entries` hash/size matches; no missing or
  unlisted members; manifest/profile hashes match; `validate_manifest`
  passes; profile (if present) validates against `source_hashes` as available
  files; every binding field in `workspace.json` equals `manifest.source` and
  the profile references agree. `files` contains every member including
  `workspace.json`.
* Builder errors raise `WorkspaceValidationError`: missing mesh bytes,
  profile hash/byte mismatch, missing profile source file, conflicting mesh
  contents for one workspace path, `profile_bytes` present iff
  `manifest.source.profile` is set.

### 4.4 Asset resolution

The backend resolves the revision's source bundle exactly like ORW-74
(`resolve_source_bundle` / `_load_revision_context`):

* initial revision → model base bundle `original/`;
* bundle revision (`ModelRevision.source_bundle_artifact_id` set) →
  `revisions/<bundle_rev>/original/`;
* override/rollback revision inheriting a bundle → the inherited bundle's
  `revisions/<bundle_rev>/original/`.

Not the model's base `original/` when the revision carries its own bundle.
Manifest meshes/profile and `source_hashes` are read from that resolved
bundle directory; `original/` artifacts are never modified.

---

## 5. HTTP endpoint

`GET /api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace`

* **200 OK** — `Content-Type: application/zip`,
  `Content-Disposition: attachment; filename="blender-workspace-{model_id}-{revision_id}.zip"`,
  body is the deterministic workspace ZIP (§4). The revision is recompiled on
  demand with its overrides applied; nothing is written to the artifact store.
* **404** — model id missing, revision missing, or revision does not belong
  to the model (standard `{"error": {"code", "message", "details"}}` envelope;
  `code` is `NOT_FOUND`).
* **422 `INVALID_ROBOT_PROFILE`** — the revision bundle has a
  `robot_profile.json` that fails parsing/validation (message contains the
  specific problems, including missing variant roots, deeply nested JSON, or
  out-of-range numbers).
* **422 `BLENDER_WORKSPACE_UNAVAILABLE`** — the revision does not compile,
  the source bundle directory is missing/empty, or manifest/workspace
  assembly fails (e.g. a referenced mesh file is absent or path-escaping).

---

## 6. Consumer contract notes

* **PET-187 (geometry patch)**: implemented in `tools/orbit_blender/patch.py`
  and `POST /api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch`;
  the exact `replacement_spec.json` format, package layout, validation rules,
  dry-run response and error codes are specified in
  [blender-geometry-patch.md](blender-geometry-patch.md). Read the workspace
  with `read_workspace_zip`; use `manifest.source.revision_id` and the source
  hashes for staleness checks; refuse patches targeting elements where
  `patchable` is `false` (unnamed elements and `world`); match incoming
  replacement meshes against `mesh.source_path` (bundle-relative, for XML
  patching) and write metric STL geometry described by geom
  `pos`/`quat`/`scale` (plus `ref_pos`/`ref_quat`) in body frames; evaluate
  `profile.check_collision_rules` / `protected_mesh_ids` when a profile is
  present and fall back to generic validation when it is absent.
* **PET-188 (Blender add-on)**: implemented in `tools/orbit_blender/addon.py`
  (pure core) and `tools/blender_addon/` (thin `bpy` layer + deterministic
  packager for Blender 4.2+ Extension and 3.6-4.1 Legacy Add-on ZIPs, served
  by `GET /api/v1/blender-addon?flavor=extension|legacy`). Vendor the pure
  modules (`manifest`, `profile`, `workspace`, `paths`, `errors`, `patch`,
  `addon`) — do not import or ship `orbit_blender.mjcf`. Build one Empty per
  non-world body (parent from `body.parent`) using `body.pos`/`body.quat`; mesh
  geoms load `workspace_path` raw bytes and apply the mesh vertex transform
  from §2.4 (`ref_pos`/`ref_quat`/`scale`, then geom `pos`/`quat`); units are
  metres, quaternions `[w,x,y,z]`. Negative-determinant mesh/object scale
  reverses triangle winding so normals match the compiled mesh. Shared mesh
  replacements require explicit user options (`geoms` / `all_users`); body
  empties are locked and validated on export; Edit Mode is flushed/refused and
  modifiers are refused; the workspace ZIP is cached in the `.blend`. Model
  Studio exposes Export to Blender, Import patch (dry-run preview then confirm,
  stale previews ignored) and Download add-on. Installation, usage,
  untrusted-input notes and the manual Blender acceptance checklist are in
  [blender-addon.md](../product/blender-addon.md); the `bpy` layer has not been
  executed in Blender during development.
