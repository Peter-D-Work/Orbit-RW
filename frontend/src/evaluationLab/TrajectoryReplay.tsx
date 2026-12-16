import { useEffect, useRef } from "react";
import { useT } from "../i18n";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

type Frame = {
  body_pos?: number[][];
  body_quat?: number[][];
  joint_pos: number[];
};

type Props = {
  frames: Frame[];
  bodyNames: string[];
  frameIndex: number;
};

/** Lightweight body-pose replay for Evaluation Lab (reuses Three.js like Model Studio). */
export function TrajectoryReplay(props: Props) {
  const t = useT();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    markers: THREE.Mesh[];
    requestRender: () => void;
    dispose: () => void;
  } | null>(null);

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
      100,
    );
    camera.up.set(0, 0, 1);
    camera.position.set(0.9, -1.2, 0.7);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0.2);
    controls.update();

    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a93a8, 1.4));
    const dir = new THREE.DirectionalLight(0xffffff, 1.4);
    dir.position.set(2, -3, 4);
    scene.add(dir);
    const grid = new THREE.GridHelper(3, 30, 0x62636d, 0x34353c);
    grid.rotateX(Math.PI / 2);
    scene.add(grid);

    let needsRender = true;
    const requestRender = () => {
      needsRender = true;
    };
    controls.addEventListener("change", requestRender);

    let raf = 0;
    const tick = () => {
      raf = window.requestAnimationFrame(tick);
      if (!needsRender) return;
      needsRender = false;
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    const onResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(container.clientHeight, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
      requestRender();
    };
    window.addEventListener("resize", onResize);

    engineRef.current = {
      renderer,
      scene,
      camera,
      controls,
      markers: [],
      requestRender,
      dispose: () => {
        window.cancelAnimationFrame(raf);
        window.removeEventListener("resize", onResize);
        controls.dispose();
        renderer.dispose();
        container.removeChild(renderer.domElement);
      },
    };

    return () => {
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const frame = props.frames[props.frameIndex];
    for (const marker of engine.markers) {
      engine.scene.remove(marker);
      marker.geometry.dispose();
      (marker.material as THREE.Material).dispose();
    }
    engine.markers = [];

    if (!frame) {
      engine.requestRender();
      return;
    }

    const positions = frame.body_pos?.length
      ? frame.body_pos
      : [[0, 0, 0.15 + 0.02 * (frame.joint_pos[0] ?? 0)]];

    positions.forEach((pos, index) => {
      const geom = new THREE.SphereGeometry(0.035, 16, 12);
      const mat = new THREE.MeshStandardMaterial({
        color: index === 0 ? 0x7dd3a7 : 0x8eb6ff,
        roughness: 0.45,
        metalness: 0.1,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(pos[0] ?? 0, pos[1] ?? 0, pos[2] ?? 0);
      const quat = frame.body_quat?.[index];
      if (quat && quat.length >= 4) {
        mesh.quaternion.set(quat[1] ?? 0, quat[2] ?? 0, quat[3] ?? 0, quat[0] ?? 1);
      }
      engine.scene.add(mesh);
      engine.markers.push(mesh);
    });
    engine.requestRender();
  }, [props.frames, props.frameIndex, props.bodyNames]);

  return <div className="evaluation-viewer" ref={containerRef} aria-label={t("3D trajectory replay")} />;
}
