import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { fetchRevisionFile } from "./api";
import {
  entryMatchesHighlight,
  makeSelectionId,
  selectionFromGeomName,
  selectionHighlightTarget,
  type HighlightTarget,
} from "./selection";
import type { ModelScene, SceneGeom, SelectionId, SimulationBody } from "./types";
import { bodyWorldPoses, composePose } from "./transforms";
import { filterGeomsForViewport, type LayerFilters } from "./visibility";

type ViewportProps = {
  modelId: string;
  revisionId: string;
  scene: ModelScene | null;
  filters: LayerFilters;
  hiddenNames: ReadonlySet<string>;
  selectedId: SelectionId | null;
  frameToken: number;
  liveBodies: ReadonlyArray<Pick<SimulationBody, "name" | "pos" | "quat">> | null;
  onSelect: (id: SelectionId | null) => void;
};

type GeomEntry = {
  name: string;
  body: string;
  localPos: [number, number, number];
  localQuat: [number, number, number, number];
  object: THREE.Object3D;
  materials: THREE.MeshStandardMaterial[];
};

type LiveBodies = ViewportProps["liveBodies"];

export function Viewport(props: ViewportProps) {
  const framedRevision = useRef<string | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const selectedIdRef = useRef(props.selectedId);
  const onSelectRef = useRef(props.onSelect);
  const liveBodiesRef = useRef(props.liveBodies);
  selectedIdRef.current = props.selectedId;
  onSelectRef.current = props.onSelect;
  liveBodiesRef.current = props.liveBodies;

  const engineRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    root: THREE.Group;
    entries: Map<SceneGeom, GeomEntry>;
    raycaster: THREE.Raycaster;
    pointer: THREE.Vector2;
    requestRender: () => void;
    dispose: () => void;
  } | null>(null);

  // Create Three.js engine once (not inside React render).
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      50,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.01,
      1000,
    );
    camera.up.set(0, 0, 1);
    camera.position.set(0.7, -1, 0.55);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.target.set(0, 0, 0.15);
    controls.update();

    const hemi = new THREE.HemisphereLight(0xffffff, 0x949eb8, 1.5);
    hemi.position.set(0, 0, 1);
    scene.add(hemi);
    const dir = new THREE.DirectionalLight(0xffffff, 1.75);
    dir.position.set(3, -4, 5);
    scene.add(dir);
    const rim = new THREE.DirectionalLight(0xc4dbff, 1.1);
    rim.position.set(-2, 4, 2);
    scene.add(rim);
    const grid = new THREE.GridHelper(4, 40, 0x62636d, 0x34353c);
    grid.material.transparent = true;
    grid.material.opacity = 0.56;
    scene.add(grid.rotateX(Math.PI / 2));
    scene.add(new THREE.AxesHelper(0.2));

    const root = new THREE.Group();
    scene.add(root);

    let renderQueued = false;
    const requestRender = () => {
      if (renderQueued) return;
      renderQueued = true;
      requestAnimationFrame(() => {
        renderQueued = false;
        controls.update();
        renderer.render(scene, camera);
      });
    };

    controls.addEventListener("change", requestRender);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const entries = new Map<SceneGeom, GeomEntry>();

    const onPointerDown = (event: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects([...entries.values()].map((e) => e.object), true);
      if (hits.length === 0) {
        onSelectRef.current(null);
        return;
      }
      let obj: THREE.Object3D | null = hits[0].object;
      while (obj && obj.userData.geomName === undefined) obj = obj.parent;
      const name = obj?.userData.geomName as string | undefined;
      if (name) onSelectRef.current(selectionFromGeomName(name));
      else if (obj?.userData.bodyName) onSelectRef.current(makeSelectionId('bodies', obj.userData.bodyName));
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);

    const onResize = () => {
      if (!container.isConnected) return;
      const width = container.clientWidth;
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      requestRender();
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);

    engineRef.current = {
      renderer,
      scene,
      camera,
      controls,
      root,
      entries,
      raycaster,
      pointer,
      requestRender,
      dispose: () => {
        resizeObserver.disconnect();
        renderer.domElement.removeEventListener("pointerdown", onPointerDown);
        controls.dispose();
        clearGroup(root, entries);
        grid.dispose();
        renderer.dispose();
        if (renderer.domElement.parentElement === container) {
          container.removeChild(renderer.domElement);
        }
      },
    };

    requestRender();
    return () => {
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  // Rebuild geom meshes when scene / filters / hidden set change.
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    let cancelled = false;

    const rebuild = async () => {
      clearGroup(engine.root, engine.entries);
      if (!props.scene) {
        engine.requestRender();
        return;
      }
      const visible = filterGeomsForViewport(props.scene.geoms, props.filters, props.hiddenNames);
      for (const geom of visible) {
        if (cancelled) return;
        const object = await createGeomObject(geom, props.modelId, props.revisionId, props.scene.original_prefix);
        if (cancelled) {
          disposeObject(object);
          return;
        }
        object.userData.geomName = geom.name;
        object.userData.bodyName = geom.body;
        object.traverse((child) => {
          child.userData.geomName = geom.name;
          child.userData.bodyName = geom.body;
        });
        const materials: THREE.MeshStandardMaterial[] = [];
        object.traverse((child) => {
          if (child instanceof THREE.Mesh && child.material instanceof THREE.MeshStandardMaterial) {
            materials.push(child.material);
          }
        });
        engine.root.add(object);
        engine.entries.set(geom, {
          name: geom.name,
          body: geom.body,
          localPos: geom.pos,
          localQuat: geom.quat,
          object,
          materials,
        });
      }
      applyBodyPoses(engine.entries, props.scene, liveBodiesRef.current);
      applyHighlight(engine.entries, selectionHighlightTarget(selectedIdRef.current));
      if (framedRevision.current !== props.revisionId && engine.entries.size) {
        fitCamera(engine.camera, engine.controls, modelObjects(engine.entries));
        framedRevision.current = props.revisionId;
      }
      engine.requestRender();
    };

    void rebuild();
    return () => {
      cancelled = true;
    };
  }, [props.scene, props.filters, props.hiddenNames, props.modelId, props.revisionId]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !props.scene) return;
    applyBodyPoses(engine.entries, props.scene, props.liveBodies);
    engine.requestRender();
  }, [props.liveBodies, props.scene]);

  // Selection highlight only.
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    applyHighlight(engine.entries, selectionHighlightTarget(props.selectedId));
    engine.requestRender();
  }, [props.selectedId]);

  // Frame camera on selection when requested.
  useEffect(() => {
    if (props.frameToken === 0) return;
    const engine = engineRef.current;
    if (!engine) return;
    const target = selectionHighlightTarget(selectedIdRef.current);
    const objects = target ? [...engine.entries.values()]
      .filter(entry => entryMatchesHighlight(entry, target))
      .map(entry => entry.object) : [];
    if (props.scene) {
      fitCamera(engine.camera, engine.controls, objects.length ? objects : modelObjects(engine.entries));
      engine.requestRender();
    }
  }, [props.frameToken]);

  return <div ref={containerRef} className="ms-viewport-canvas" data-testid="model-viewport" />;
}

function modelObjects(entries: Map<SceneGeom, GeomEntry>) {
  return [...entries].filter(([geom]) => geom.type !== "plane").map(([, entry]) => entry.object);
}

// Fit each visible box into the central area between the two floating tools.
function fitCamera(camera: THREE.PerspectiveCamera, controls: OrbitControls, objects: THREE.Object3D[]) {
  const bounds = new THREE.Box3();
  const boxes = objects.map(object => new THREE.Box3().setFromObject(object)).filter(box => !box.isEmpty());
  for (const box of boxes) bounds.union(box);
  if (bounds.isEmpty()) return;

  const center = bounds.getCenter(new THREE.Vector3());
  const width = Math.max(1, controls.domElement!.clientWidth);
  const inset = width > 760 && !controls.domElement!.closest('[data-focused="true"]') ? Math.min(320, width * 0.29) : 0;
  const tanY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.88;
  const tanX = tanY * camera.aspect * (1 - 2 * inset / width);
  const inverse = camera.quaternion.clone().invert();
  let distance = 0.05;
  for (const { min, max } of boxes) {
    for (const x of [min.x, max.x]) for (const y of [min.y, max.y]) for (const z of [min.z, max.z]) {
      const point = new THREE.Vector3(x, y, z).sub(center).applyQuaternion(inverse);
      distance = Math.max(distance, point.z + Math.max(Math.abs(point.x) / tanX, Math.abs(point.y) / tanY));
    }
  }
  controls.target.copy(center);
  camera.position.set(0, 0, distance).applyQuaternion(camera.quaternion).add(center);
  controls.update();
}

function applyBodyPoses(entries: Map<SceneGeom, GeomEntry>, scene: ModelScene, liveBodies: LiveBodies) {
  const poses = liveBodies
    ? new Map(
        liveBodies.map((body) => [
          body.name,
          {
            pos: body.pos,
            quat: body.quat,
          },
        ]),
      )
    : bodyWorldPoses(scene.bodies);
  for (const entry of entries.values()) {
    const pose = poses.get(entry.body) ?? {
      pos: [0, 0, 0] as [number, number, number],
      quat: [1, 0, 0, 0] as [number, number, number, number],
    };
    const world = composePose(pose, entry.localPos, entry.localQuat);
    entry.object.position.set(world.pos[0], world.pos[1], world.pos[2]);
    entry.object.quaternion.set(world.quat[1], world.quat[2], world.quat[3], world.quat[0]);
  }
}

function applyHighlight(entries: Map<SceneGeom, GeomEntry>, target: HighlightTarget | null) {
  for (const entry of entries.values()) {
    const selected = entryMatchesHighlight(entry, target);
    for (const material of entry.materials) {
      material.emissive.setHex(selected ? 0x3355aa : 0x000000);
      material.emissiveIntensity = selected ? 0.55 : 0;
    }
  }
}

export async function createGeomObject(
  geom: SceneGeom,
  modelId: string,
  revisionId: string,
  originalPrefix: string,
): Promise<THREE.Object3D> {
  const color = new THREE.Color(geom.rgba[0], geom.rgba[1], geom.rgba[2]);
  const material = new THREE.MeshStandardMaterial({
    color,
    transparent: geom.rgba[3] < 0.999,
    opacity: geom.rgba[3],
    metalness: 0.05,
    roughness: 0.65,
  });

  if (geom.mesh) {
    const filePath = geom.mesh.startsWith(originalPrefix)
      ? geom.mesh
      : `${originalPrefix}/${geom.mesh}`;
    const buffer = await fetchRevisionFile(modelId, revisionId, filePath);
    const object = await loadMeshBuffer(geom.mesh, buffer, material);
    const [sx, sy, sz] = geom.scale ?? [1, 1, 1];
    if (sx !== 1 || sy !== 1 || sz !== 1) {
      object.scale.set(sx, sy, sz);
    }
    return object;
  }
  return new THREE.Mesh(createPrimitiveGeometry(geom), material);
}

function createPrimitiveGeometry(geom: SceneGeom): THREE.BufferGeometry {
  const [sx, sy, sz] = geom.size;
  switch (geom.type) {
    case "sphere":
      return new THREE.SphereGeometry(Math.max(sx, 1e-4), 24, 16);
    case "box":
      return new THREE.BoxGeometry(Math.max(sx * 2, 1e-4), Math.max(sy * 2, 1e-4), Math.max(sz * 2, 1e-4));
    case "cylinder":
      return new THREE.CylinderGeometry(Math.max(sx, 1e-4), Math.max(sx, 1e-4), Math.max(sy * 2, 1e-4), 24).rotateX(Math.PI / 2);
    case "capsule": {
      const radius = Math.max(sx, 1e-4);
      const half = Math.max(sy, 0);
      return new THREE.CapsuleGeometry(radius, half * 2, 6, 12).rotateX(Math.PI / 2);
    }
    case "ellipsoid":
      {
        const geometry = new THREE.SphereGeometry(1, 24, 16);
        geometry.scale(Math.max(sx, 1e-4), Math.max(sy, 1e-4), Math.max(sz, 1e-4));
        return geometry;
      }
    case "plane":
      return new THREE.PlaneGeometry(2, 2);
    default:
      return new THREE.SphereGeometry(Math.max(sx || 0.02, 1e-4), 12, 8);
  }
}

async function loadMeshBuffer(
  meshPath: string,
  buffer: ArrayBuffer,
  material: THREE.MeshStandardMaterial,
): Promise<THREE.Object3D> {
  const lower = meshPath.toLowerCase();
  if (lower.endsWith(".stl")) {
    const geometry = new STLLoader().parse(buffer);
    geometry.computeVertexNormals();
    return new THREE.Mesh(geometry, material);
  }
  if (lower.endsWith(".obj")) {
    const text = new TextDecoder().decode(buffer);
    const group = new OBJLoader().parse(text);
    group.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.material = material;
      }
    });
    return group;
  }
  return new THREE.Mesh(new THREE.SphereGeometry(0.03, 12, 8), material);
}

function clearGroup(root: THREE.Group, entries: Map<SceneGeom, GeomEntry>) {
  for (const entry of entries.values()) {
    root.remove(entry.object);
    disposeObject(entry.object);
  }
  entries.clear();
}

export function disposeObject(object: THREE.Object3D) {
  object.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry?.dispose();
      const material = child.material;
      if (Array.isArray(material)) material.forEach((m) => m.dispose());
      else material?.dispose();
    }
  });
}
