import type { SceneBody } from "./types";

export type QuatWxyz = readonly [number, number, number, number];
export type Vec3 = readonly [number, number, number];

export type WorldPose = {
  pos: [number, number, number];
  quat: [number, number, number, number];
};

/** Compose parent←child MJCF poses (quat is wxyz). */
export function composePose(parent: WorldPose, localPos: Vec3, localQuat: QuatWxyz): WorldPose {
  const rotated = rotateByQuat(localPos, parent.quat);
  return {
    pos: [parent.pos[0] + rotated[0], parent.pos[1] + rotated[1], parent.pos[2] + rotated[2]],
    quat: multiplyQuat(parent.quat, localQuat),
  };
}

export function bodyWorldPoses(bodies: SceneBody[]): Map<string, WorldPose> {
  const byName = new Map(bodies.map((body) => [body.name, body]));
  const cache = new Map<string, WorldPose>();

  const resolve = (name: string, stack: Set<string>): WorldPose => {
    const cached = cache.get(name);
    if (cached) return cached;
    if (stack.has(name)) {
      return { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
    }
    const body = byName.get(name);
    if (!body) {
      return { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
    }
    const local: WorldPose = {
      pos: [...body.pos] as [number, number, number],
      quat: [...(body.quat ?? [1, 0, 0, 0])] as [number, number, number, number],
    };
    if (body.parent === null || body.parent === undefined || body.parent === "") {
      cache.set(name, local);
      return local;
    }
    stack.add(name);
    const parentPose = resolve(body.parent, stack);
    stack.delete(name);
    const world = composePose(parentPose, local.pos, local.quat);
    cache.set(name, world);
    return world;
  };

  for (const body of bodies) {
    resolve(body.name, new Set());
  }
  return cache;
}

function multiplyQuat(a: QuatWxyz, b: QuatWxyz): [number, number, number, number] {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

function rotateByQuat(v: Vec3, q: QuatWxyz): [number, number, number] {
  const [vw, vx, vy, vz] = [0, v[0], v[1], v[2]] as const;
  const qv: QuatWxyz = [vw, vx, vy, vz];
  const qInv: QuatWxyz = [q[0], -q[1], -q[2], -q[3]];
  const rotated = multiplyQuat(multiplyQuat(q, qv), qInv);
  return [rotated[1], rotated[2], rotated[3]];
}
