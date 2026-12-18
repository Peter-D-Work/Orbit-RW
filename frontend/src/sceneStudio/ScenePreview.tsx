import { useT } from "../i18n";
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { sceneToPreviewBoxes } from "./previewGeometry";
import type { TaskScene } from "./types";

type Props = {
  scene: TaskScene;
  selected: number;
  hovered: number;
  onHover: (index: number) => void;
  onSelect: (index: number) => void;
};

export function ScenePreview({ scene, selected, onSelect, hovered, onHover }: Props) {
  const t = useT();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    root: THREE.Group;
    requestRender: () => void;
    dispose: () => void;
  } | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setClearColor(getComputedStyle(container).getPropertyValue("--stage").trim(), 1);
    container.appendChild(renderer.domElement);

    const threeScene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      50,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.01,
      500,
    );
    camera.position.set(2.6, 2, 3.2);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.target.set(0, 0.2, 0);

    threeScene.add(new THREE.HemisphereLight(0xffffff, 0x949eb8, 1.5));
    const dir = new THREE.DirectionalLight(0xffffff, 1.45);
    dir.position.set(3, 6, 2);
    threeScene.add(dir);
    threeScene.add(new THREE.AxesHelper(0.4));
    const grid = new THREE.GridHelper(10, 40, 0x62636d, 0x404148);
    grid.position.y = 0.001;
    threeScene.add(grid);

    const root = new THREE.Group();
    threeScene.add(root);

    let renderQueued = false;
    const requestRender = () => {
      if (renderQueued) return;
      renderQueued = true;
      requestAnimationFrame(() => {
        renderQueued = false;
        controls.update();
        renderer.render(threeScene, camera);
      });
    };

    const onResize = () => {
      const width = container.clientWidth;
      const height = Math.max(container.clientHeight, 1);
      const inset = window.innerWidth > 900 ? Math.min(360, width * 0.36) : 0;
      camera.setViewOffset(width, height, -inset / 2, 0, width, height);
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      requestRender();
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);
    controls.addEventListener("change", requestRender);

    engineRef.current = {
      renderer,
      scene: threeScene,
      camera,
      controls,
      root,
      requestRender,
      dispose: () => {
        resizeObserver.disconnect();
        controls.removeEventListener("change", requestRender);
        controls.dispose();
        grid.dispose();
        renderer.dispose();
        container.removeChild(renderer.domElement);
      },
    };
    requestRender();

    return () => {
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;

    while (engine.root.children.length > 0) {
      const child = engine.root.children[0];
      engine.root.remove(child);
      if (child instanceof THREE.Mesh) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) {
          child.material.forEach((item) => item.dispose());
        } else {
          child.material.dispose();
        }
      }
    }

    let index = 0;
    for (const box of sceneToPreviewBoxes(scene)) {
      const geometry = new THREE.BoxGeometry(box.size[0], box.size[1], box.size[2]);
      const material = new THREE.MeshStandardMaterial({
        color: box.color,
        transparent: box.kind === "ground",
        opacity: box.kind === "ground" ? 0.85 : 1,
        roughness: 0.85,
        metalness: 0.05,
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(box.position[0], box.position[1], box.position[2]);
      mesh.name = box.name;
      mesh.userData.kind = box.kind;
      if (box.kind === "obstacle") {
        const q = scene.obstacles[index].orientation;
        mesh.quaternion.set(q.x, q.z, -q.y, q.w).normalize();
        mesh.userData.index = index;
        mesh.userData.color = box.color;
        index++;
      }
      engine.root.add(mesh);
    }
    engine.requestRender();
  }, [scene]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    for (const mesh of engine.root.children) {
      if (!(mesh instanceof THREE.Mesh) || mesh.userData.kind !== "obstacle") continue;
      const current = mesh.userData.index === selected;
      const highlighted = mesh.userData.index === hovered && !current;
      mesh.material.color.set(highlighted ? 0x5ab4ee : mesh.userData.color);
      mesh.material.emissive.set(current ? 0x769300 : 0);
      if (selected >= 0 && !current && !highlighted) mesh.material.color.multiplyScalar(0.4);
    }
    engine.requestRender();
  }, [scene, selected, hovered]);

  const ray = useRef(new THREE.Raycaster());
  function hitIndex(clientX: number, clientY: number) {
    const engine = engineRef.current;
    const bounds = containerRef.current?.getBoundingClientRect();
    if (!engine || !bounds?.width || !bounds.height) return -1;
    ray.current.setFromCamera(new THREE.Vector2(
      2 * (clientX - bounds.left) / bounds.width - 1,
      1 - 2 * (clientY - bounds.top) / bounds.height,
    ), engine.camera);
    const hit = ray.current.intersectObjects(engine.root.children).find(item => item.object.userData.kind === "obstacle");
    return hit?.object.userData.index ?? -1;
  }

  const down = useRef<[number, number] | null>(null);

  return (
    <div
      className="scene-preview"
      ref={containerRef}
      data-hit={hovered >= 0}
      onPointerMove={event => {
        if (event.buttons || event.pointerType === "touch") return;
        const index = hitIndex(event.clientX, event.clientY);
        if (index !== hovered) onHover(index);
      }}
      onPointerLeave={() => onHover(-1)}
      onPointerCancel={() => { down.current = null; onHover(-1); }}
      onPointerDown={event => { down.current = [event.clientX, event.clientY]; }}
      onPointerUp={event => {
        const start = down.current;
        down.current = null;
        if (!start || Math.hypot(event.clientX - start[0], event.clientY - start[1]) > 4) return;
        const index = hitIndex(event.clientX, event.clientY);
        if (index >= 0) onSelect(index);
      }}
      role="img"
      aria-label={t("Scene preview with ground and obstacles")}
      data-testid="scene-preview"
    />
  );
}
