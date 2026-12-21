import { useEffect, useRef, useState } from "react";
import { useT } from "../i18n";
import type { ModelLibraryItem } from "./api";
import type { ExperimentRun, ExperimentSpec } from "../trainingStudio/types";

type Portrait = { image: string; rows: string };
const pending = new Map<string, Promise<Portrait>>();

export function featuredModel(models: ModelLibraryItem[], latest?: { experiment: ExperimentSpec; run: ExperimentRun }) {
  const valid = models.flatMap(model => {
    const revision = model.revisions.find(r => r.validation_status === "valid");
    return revision ? [{ model, revision }] : [];
  });
  const newest = valid.sort((a,b) => (b.model.created_at ?? "").localeCompare(a.model.created_at ?? ""))[0];
  if (latest && newest && latest.run.created_at >= newest.model.created_at) {
    for (const {model} of valid) {
      const revision = model.revisions.find(r => r.id === latest.experiment.model_revision_id && r.validation_status === "valid");
      if (revision) return {model, revision, trained: true};
    }
  }
  return newest && {...newest, trained: false};
}

async function render(model: string, revision: string): Promise<Portrait> {
  const [{fetchScene}, THREE, {createGeomObject, disposeObject}, {bodyWorldPoses, composePose}] = await Promise.all([
    import("../modelStudio/api"), import("three"), import("../modelStudio/Viewport"), import("../modelStudio/transforms")
  ]);
  const data = await fetchScene(model, revision);
  const parts = data.geoms?.filter(g => g.type !== "plane" && g.type !== "hfield" && g.body !== "world");
  if (!parts?.length) throw Error("Empty scene");
  const poses = bodyWorldPoses(data.bodies);
  const scene = new THREE.Scene();
  const group = new THREE.Group();
  scene.add(group);
  const sources = new Map<string, import("three").Object3D>();
  let renderer: import("three").WebGLRenderer | undefined;
  try {
    const visual = parts.filter(g => g.visual);
    for (const geom of visual.length ? visual : parts) {
      const pose = poses.get(geom.body);
      if (!pose) continue;
      const source = geom.mesh && sources.get(geom.mesh);
      const object = source ? source.clone() : await createGeomObject(geom, model, revision, data.original_prefix);
      if (geom.mesh) sources.set(geom.mesh, object);
      const {pos, quat} = composePose(pose, geom.pos, geom.quat);
      object.position.set(...pos);
      object.quaternion.set(quat[1],quat[2],quat[3],quat[0]);
      if (!source) object.traverse(child => {
        if (child instanceof THREE.Mesh) {
          child.material.color.setScalar(0.18 + child.material.color.r * 0.65);
          child.material.opacity = 1;
          child.material.transparent = false;
        }
      });
      group.add(object);
    }
    const bounds = new THREE.Box3().setFromObject(group);
    if (bounds.isEmpty()) throw Error("No geometry");
    group.position.copy(bounds.getCenter(new THREE.Vector3())).negate();
    const size = bounds.getSize(new THREE.Vector3()).length();
    const camera = new THREE.OrthographicCamera(-1,1,1,-1,0.001,size*6);
    camera.up.set(0,0,1);
    camera.position.set(0.74,-1,0.48).multiplyScalar(size*2);
    camera.lookAt(0,0,0);
    camera.updateMatrixWorld();
    group.updateMatrixWorld();
    const frame = new THREE.Box3();
    group.traverse(child => {
      if (!(child instanceof THREE.Mesh)) return;
      const transform = camera.matrixWorldInverse.clone().multiply(child.matrixWorld);
      const vertices = child.geometry.attributes.position;
      const point = new THREE.Vector3();
      for (let i=0; i<vertices.count; i++) frame.expandByPoint(point.fromBufferAttribute(vertices,i).applyMatrix4(transform));
    });
    const extent = frame.getSize(new THREE.Vector3());
    const center = frame.getCenter(new THREE.Vector3());
    const w = Math.max(extent.x,extent.y*1.25)*0.54;
    Object.assign(camera,{left:center.x-w,right:center.x+w,top:center.y+w*.8,bottom:center.y-w*.8});
    camera.updateProjectionMatrix();
    scene.add(new THREE.HemisphereLight(0xddeaff,0x38405a,0.9));
    const key = new THREE.DirectionalLight(0xffffff,2.5);
    key.position.set(2,-2,4);
    const rim = new THREE.DirectionalLight(0xd3ebff,3);
    rim.position.set(-2,3,1);
    scene.add(key,rim);
    renderer = new THREE.WebGLRenderer({alpha:true,antialias:true});
    renderer.setSize(800,640);
    renderer.render(scene,camera);
    const columns = 108, lines = 52;
    const canvas = document.createElement("canvas");
    canvas.width=columns;
    canvas.height=lines;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(renderer.domElement,0,0,columns,lines);
    const pixels = ctx.getImageData(0,0,columns,lines).data;
    const ramp = ".:;-~=+x17Y5S8G#%@";
    const rows = Array.from({length:lines},(_,y) => Array.from({length:columns},(_,x) => {
      const i = (y*columns+x)*4;
      if (pixels[i+3]<50) return " ";
      const light = (pixels[i+1]-48)/194 * pixels[i+3]/255;
      return ramp[Math.round(Math.min(1,Math.max(0,light))*(ramp.length-1))];
    }).join("")).join("\n");
    return {image:renderer.domElement.toDataURL("image/png"),rows};
  } finally {
    disposeObject(group);
    renderer?.dispose();
    renderer?.forceContextLoss();
  }
}

async function cached(model: string, revision: string, key: string) {
  const cache = await window.caches?.open("orbit-portraits-v2").catch(() => undefined);
  const hit = await cache?.match(key).catch(() => undefined);
  if (hit) return await hit.json() as Portrait;
  const portrait = await render(model, revision);
  if (cache) {
    await cache.put(key, Response.json(portrait)).catch(() => {});
    const keys = await cache.keys().catch(() => []);
    for (const old of keys.slice(0,-24)) await cache.delete(old).catch(() => {});
  }
  return portrait;
}

export function ModelPortrait({model, revision, ascii=false}: {model:string;revision:string;ascii?:boolean}) {
  const t = useT();
  const [data,setData] = useState<Portrait | null>();
  useEffect(() => {
    let live = true;
    setData(undefined);
    const key = "/portraits/"+model+"/"+revision;
    let request = pending.get(key);
    if (!request) {
      request = cached(model,revision,key).finally(() => pending.delete(key));
      pending.set(key,request);
    }
    request.then(value => {if(live) setData(value)}, () => {if(live) setData(null)});
    return () => {live=false};
  },[model,revision]);
  if (!data) return <small role="status">{data === null ? t("Preview unavailable") : t("Loading…")}</small>;
  return ascii ? <AsciiScan rows={data.rows} /> : <img src={data.image} alt="" />;
}

function AsciiScan({ rows }: { rows: string }) {
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const motion = matchMedia("(hover: hover) and (prefers-reduced-motion: no-preference)");
    const lines = rows.split("\n");
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    if (!context) return;
    const ctx = context;
    let raf = 0, last = 0, x = 0, y = 0, tx = 0, ty = 0;
    const trail: { x: number; y: number; time: number }[] = [];
    const lifetime = 320;
    const smooth = (v: number) => v * v * (3 - 2 * v);
    // Blend teal into pale green, keeping the peak tint at 10%.
    const palette = Array.from({length: 101}, (_, i) => {
      const t = i / 100;
      const green = smooth(t);
      const tint = [76 + 136 * green, 235 + 20 * green, 213 - 62 * green];
      const rgb = [215, 220, 228].map((base, k) => base + (tint[k] - base) * .1 * t);
      return "rgb(" + rgb.join(",") + ")";
    });
    function paint(now: number) {
      raf = 0;
      const blend = 1 - Math.exp(-Math.max(0, Math.min(50, now - last)) / 105);
      last = now;
      const moving = Math.hypot(tx-x,ty-y) > .15;
      while (trail.length && now - trail[0].time >= lifetime) trail.shift();
      if (moving && (!trail.length || now - trail[trail.length - 1].time >= 20)) {
        trail.push({x, y, time: now});
      }
      x += (tx - x) * blend;
      y += (ty - y) * blend;
      const {width, height} = el.getBoundingClientRect();
      const ratio = devicePixelRatio;
      const cw = width / lines[0].length, ch = height / lines.length;
      const radius = 1.5 * Math.min(width * .28, 115);
      const style = getComputedStyle(el);
      if (canvas.width !== Math.round(width*ratio) || canvas.height !== Math.round(height*ratio)) {
        canvas.width = Math.round(width*ratio);
        canvas.height = Math.round(height*ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0,0,width,height);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const fonts = Array.from({length: 9}, (_, i) =>
        style.fontWeight + " " + (parseFloat(style.fontSize) * (1 + .035*i)) + "px " + style.fontFamily);
      const samples = trail.map(point => ({
        x: point.x, y: point.y, strength: .72 * smooth(1 - (now - point.time) / lifetime),
      }));
      samples.push({x, y, strength: 1});
      lines.forEach((line,j) => {
        for (let i=0; i<line.length; i++) {
          if (line[i] === " ") continue;
          const px = (i+.5)*cw, py = (j+.5)*ch;
          let light = 0;
          for (const point of samples) {
            const distanceSq = ((px-point.x)**2 + (py-point.y)**2)/(radius*radius);
            if (distanceSq >= 1) continue;
            light = Math.max(light, point.strength * smooth(1 - Math.sqrt(distanceSq)));
          }
          ctx.fillStyle = palette[Math.round(100 * light)];
          ctx.font = fonts[Math.round(8 * light)];
          ctx.fillText(line[i],px,py);
        }
      });
      if (moving || trail.length) raf = requestAnimationFrame(paint);
    }
    function move(event: PointerEvent) {
      if (event.pointerType === "touch" || !motion.matches) return;
      const rect = el.getBoundingClientRect();
      tx = event.clientX - rect.left;
      ty = event.clientY - rect.top;
      if (!canvas.parentNode) {
        x = tx; y = ty;
        el.append(canvas);
        el.classList.add("scanning");
      }
      if (!raf) {
        last = performance.now();
        raf = requestAnimationFrame(paint);
      }
    }
    function stop() {
      cancelAnimationFrame(raf);
      raf = 0;
      trail.length = 0;
      canvas.remove();
      el.classList.remove("scanning");
    }
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerleave", stop);
    const resize = new ResizeObserver(stop);
    resize.observe(el);
    return () => {
      resize.disconnect();
      stop();
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerleave", stop);
    };
  }, [rows]);
  return <pre ref={ref} className="ascii" aria-hidden="true">{rows}</pre>;
}
