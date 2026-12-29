"""ORBIT Blender add-on sources and deterministic packager (PET-188).

``addon_src/`` contains the thin ``bpy`` UI layer. ``packaging.py`` bundles it
together with the vendored pure ``orbit_blender`` modules (excluding
``orbit_blender.mjcf``) into a Blender 4.2+ Extension ZIP and a Blender
3.6-4.1 Legacy Add-on ZIP.
"""
