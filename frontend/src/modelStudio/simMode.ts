export type StudioMode = "static" | "simulation";

export const MAX_EXTERNAL_FORCE = 1000;
export const MAX_EXTERNAL_TORQUE = 500;
export const MIN_SPEED = 0.25;
export const MAX_SPEED = 16;

export function nextStudioMode(mode: StudioMode): StudioMode {
  return mode === "static" ? "simulation" : "static";
}

export function studioModeLabel(mode: StudioMode): string {
  return mode === "simulation" ? "Physics simulation" : "Static preview";
}

export function clampSpeed(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.min(MAX_SPEED, Math.max(MIN_SPEED, value));
}

export function actuatorCommandAllowed(ctrl: number, ctrlrange: readonly [number, number]): boolean {
  return Number.isFinite(ctrl) && ctrl >= ctrlrange[0] && ctrl <= ctrlrange[1];
}

export function externalWrenchAllowed(force: readonly number[], torque: readonly number[]): boolean {
  if (force.length !== 3 || torque.length !== 3) return false;
  if (![...force, ...torque].every((value) => Number.isFinite(value))) return false;
  const forceMagnitude = Math.hypot(force[0], force[1], force[2]);
  const torqueMagnitude = Math.hypot(torque[0], torque[1], torque[2]);
  return forceMagnitude <= MAX_EXTERNAL_FORCE && torqueMagnitude <= MAX_EXTERNAL_TORQUE;
}

/** Map speed multiplier to play-loop steps and interval so sim time ∝ speed. */
export function playTickPlan(speed: number, baseIntervalMs = 80): { steps: number; intervalMs: number } {
  const clamped = clampSpeed(speed);
  const steps = Math.max(1, Math.round(clamped));
  const intervalMs = Math.max(16, Math.round(baseIntervalMs * (steps / clamped)));
  return { steps, intervalMs };
}
