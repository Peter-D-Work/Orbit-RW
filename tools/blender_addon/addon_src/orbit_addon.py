"""Thin Blender UI layer for Orbit Blender Workspace (Blender 3.6-4.2+).

All workspace verification, scene planning, patch generation and validation
lives in the vendored pure ``orbit_blender`` package. This module only wires
file dialogs, scene properties, a 3D View sidebar panel and operators.
"""

import json
import os

import bpy

from . import bpy_scene
from .orbit_blender import addon as addon_core


def _abspath(path):
    if not path:
        return ""
    try:
        return bpy.path.abspath(path)
    except Exception:
        return path


class ORBIT_OT_import_workspace(bpy.types.Operator):
    bl_idname = "orbit.import_workspace"
    bl_label = "Import Workspace ZIP"
    bl_description = "Verify an ORBIT Blender workspace ZIP and build its body/geom scene"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(name="Workspace ZIP", subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.zip", options={"HIDDEN"})

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = getattr(context.scene, "orbit_workspace_path", "") or ""
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        filepath = _abspath(self.filepath)
        if not filepath:
            self.report({"ERROR"}, "Select a workspace ZIP file first.")
            return {"CANCELLED"}
        try:
            _plan, summary = bpy_scene.import_workspace_zip(context, filepath)
        except Exception as exc:
            self.report({"ERROR"}, "Import failed: {0}".format(exc))
            return {"CANCELLED"}
        try:
            scene = context.scene
            scene.orbit_workspace_path = filepath
            if not getattr(scene, "orbit_patch_path", ""):
                base = filepath[:-4] if filepath.lower().endswith(".zip") else filepath
                scene.orbit_patch_path = base + ".patch.zip"
            scene["orbit_summary_json"] = json.dumps(summary)
        except Exception as exc:
            self.report({"ERROR"}, "Could not store workspace state: {0}".format(exc))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            "Imported {0} r{1}: {2} bodies, {3} mesh geoms, {4} patchable".format(
                summary["model_name"],
                summary["revision_number"],
                summary["body_count"],
                summary["mesh_geom_count"],
                len(summary["editable_geom_ids"]),
            ),
        )
        return {"FINISHED"}


class ORBIT_OT_export_patch(bpy.types.Operator):
    bl_idname = "orbit.export_patch"
    bl_label = "Export Patch ZIP"
    bl_description = "Compare the edited scene with the workspace and export a validated patch ZIP"
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(name="Patch ZIP", subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.zip", options={"HIDDEN"})
    allow_shared_mesh_replace: bpy.props.BoolProperty(
        name="Replace shared mesh for all geoms", default=False
    )
    allow_all_users: bpy.props.BoolProperty(
        name="Replace non-patchable mesh users (all_users)", default=False
    )

    def invoke(self, context, event):
        self.allow_shared_mesh_replace = bool(
            getattr(context.scene, "orbit_allow_shared_mesh_replace", False)
        )
        self.allow_all_users = bool(getattr(context.scene, "orbit_allow_all_users", False))
        if not self.filepath:
            self.filepath = getattr(context.scene, "orbit_patch_path", "") or ""
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        workspace_path = _abspath(getattr(context.scene, "orbit_workspace_path", ""))
        patch_path = _abspath(self.filepath) or _abspath(
            getattr(context.scene, "orbit_patch_path", "")
        )
        if not patch_path:
            self.report({"ERROR"}, "Choose an output patch ZIP path first.")
            return {"CANCELLED"}
        if not patch_path.lower().endswith(".zip"):
            patch_path = patch_path + ".zip"
        try:
            archive = bpy_scene.load_cached_workspace()
            if archive is None:
                if workspace_path:
                    try:
                        with open(workspace_path, "rb") as handle:
                            archive = handle.read()
                    except OSError:
                        archive = None
                if archive is None:
                    raise addon_core.AddonError(
                        "no cached workspace data in this .blend and the workspace ZIP file "
                        "is unavailable; restore the ZIP at its saved path or re-import the "
                        "workspace ZIP (re-importing rebuilds the scene)"
                    )
                bpy_scene.store_workspace_cache(archive)
            plan = addon_core.load_workspace_plan(archive)
            snapshot = bpy_scene.extract_scene_snapshot(context, plan)
            allow_shared = bool(self.allow_shared_mesh_replace) or bool(
                getattr(context.scene, "orbit_allow_shared_mesh_replace", False)
            )
            allow_all = bool(self.allow_all_users) or bool(
                getattr(context.scene, "orbit_allow_all_users", False)
            )
            result = addon_core.export_patch(
                plan,
                snapshot,
                allow_shared_mesh_replace=allow_shared,
                allow_all_users=allow_all,
            )
        except Exception as exc:
            self.report({"ERROR"}, "Export failed: {0}".format(exc))
            return {"CANCELLED"}
        if result.empty:
            self.report({"WARNING"}, "No edits detected; patch is empty and was not written.")
            return {"CANCELLED"}
        try:
            payload = result.to_zip_bytes()
            parent = os.path.dirname(patch_path)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            with open(patch_path, "wb") as handle:
                handle.write(payload)
        except Exception as exc:
            self.report({"ERROR"}, "Could not write patch ZIP: {0}".format(exc))
            return {"CANCELLED"}
        try:
            context.scene.orbit_patch_path = patch_path
        except Exception:
            pass
        self.report(
            {"INFO"},
            "Exported {0} operation(s) and {1} mesh file(s) to {2}".format(
                result.change_count, len(result.mesh_files), patch_path
            ),
        )
        return {"FINISHED"}


class ORBIT_PT_blender_workflow(bpy.types.Panel):
    bl_label = "Orbit Blender Workflow"
    bl_idname = "ORBIT_PT_blender_workflow"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Orbit"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box = layout.box()
        box.label(text="1. Workspace ZIP", icon="IMPORT")
        box.prop(scene, "orbit_workspace_path", text="ZIP")
        box.operator("orbit.import_workspace", text="Import Workspace ZIP...", icon="IMPORT")
        summary_text = scene.get("orbit_summary_json", "")
        if summary_text:
            try:
                summary = json.loads(summary_text)
            except Exception:
                summary = None
            if summary:
                box.label(text="{0} · r{1}".format(summary["model_name"], summary["revision_number"]))
                box.label(
                    text="Bodies {0} · geoms {1} · patchable {2}".format(
                        summary["body_count"],
                        summary["geom_count"],
                        len(summary["editable_geom_ids"]),
                    )
                )
                if summary.get("has_profile"):
                    patterns = ", ".join(summary.get("protected_patterns", [])) or "none"
                    box.label(text="Protected parts: {0}".format(patterns))
                    if summary.get("protected_geom_ids"):
                        box.label(
                            text="Protected geoms: {0}".format(
                                len(summary["protected_geom_ids"])
                            )
                        )
                    if summary.get("collision_rule_violations"):
                        box.label(
                            text="Collision rule issues: {0}".format(
                                len(summary["collision_rule_violations"])
                            )
                        )
                else:
                    box.label(text="No robot_profile.json (generic validation)")
                unsupported = summary.get("unsupported_mesh_geom_ids") or []
                if unsupported:
                    shown = ", ".join(unsupported[:5])
                    if len(unsupported) > 5:
                        shown = shown + ", ..."
                    box.label(text="Skipped non-STL meshes: {0}".format(shown))

        box = layout.box()
        box.label(text="2. Edit", icon="MESH_DATA")
        box.label(text="Edit mesh objects G:<geom> or their pose.")
        box.label(text="B:<body> empties are locked (fixed kinematics).")
        box.prop(scene, "orbit_allow_shared_mesh_replace", text="Replace shared mesh for all geoms")
        box.prop(scene, "orbit_allow_all_users", text="Include non-patchable users (all_users)")

        box = layout.box()
        box.label(text="3. Export Patch ZIP", icon="EXPORT")
        box.prop(scene, "orbit_patch_path", text="ZIP")
        box.operator("orbit.export_patch", text="Export Patch ZIP...", icon="EXPORT")


_CLASSES = (
    ORBIT_OT_import_workspace,
    ORBIT_OT_export_patch,
    ORBIT_PT_blender_workflow,
)
_SCENE_PROPERTIES = (
    "orbit_workspace_path",
    "orbit_patch_path",
    "orbit_allow_shared_mesh_replace",
    "orbit_allow_all_users",
)


def unregister():
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    for name in _SCENE_PROPERTIES:
        if hasattr(bpy.types.Scene, name):
            try:
                delattr(bpy.types.Scene, name)
            except Exception:
                pass


def register():
    unregister()
    bpy.types.Scene.orbit_workspace_path = bpy.props.StringProperty(
        name="Workspace ZIP",
        description="ORBIT Blender workspace ZIP exported from Model Studio",
        subtype="FILE_PATH",
        default="",
    )
    bpy.types.Scene.orbit_patch_path = bpy.props.StringProperty(
        name="Patch ZIP",
        description="Output path for the exported geometry patch ZIP",
        subtype="FILE_PATH",
        default="",
    )
    bpy.types.Scene.orbit_allow_shared_mesh_replace = bpy.props.BoolProperty(
        name="Replace shared mesh for all geoms",
        description=(
            "Explicitly allow replacing a mesh file used by several geoms "
            "(emits geoms with every named user)"
        ),
        default=False,
    )
    bpy.types.Scene.orbit_allow_all_users = bpy.props.BoolProperty(
        name="Include non-patchable users (all_users)",
        description=(
            "Explicitly allow replacing a mesh file also used by unnamed/non-patchable "
            "geoms (emits all_users: true)"
        ),
        default=False,
    )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
