import { useEffect, useMemo, useState } from "react";
import { useT } from "../i18n";
import { Button } from "../design";
import { Viewport } from "../modelStudio/Viewport";
import { fetchScene } from "../modelStudio/api";
import type { ModelScene } from "../modelStudio/types";

const hidden = new Set<string>();

type Props = {
  modelId?: string;
  revisionId?: string;
  bodyNames?: string[];
  frame?: {
    body_pos: number[][];
    body_quat: number[][];
    twist?: number[];
    head_pose?: number[];
    body_pose?: number[];
  } | null;
};

export function TrajectoryReplay({modelId, revisionId, bodyNames, frame}: Props) {
  const t = useT();
  const [scene, setScene] = useState<ModelScene | null>(null);
  const [failed, setFailed] = useState(false);
  const [collision, setCollision] = useState(false);
  const [fit, setFit] = useState(0);
  const [selected, select] = useState<string | null>(null);
  useEffect(() => {
    if (!modelId || !revisionId) return;
    let cancelled = false;
    fetchScene(modelId, revisionId).then(value => {
      if (!cancelled) setScene(value);
    }).catch(() => { if (!cancelled) setFailed(true); });
    return () => { cancelled = true; };
  }, [modelId, revisionId]);

  const visual = scene?.geoms.some(g => g.visual);
  const filters = useMemo(() => ({
    showVisual: true, showCollision: collision || !visual,
  }), [collision, visual]);
  const bodies = useMemo(() => {
    if (!frame || !bodyNames?.length || !scene) return null;
    const names = new Set(scene.bodies.map(body => body.name));
    const poses = bodyNames.flatMap((raw, i) => {
      const name = names.has(raw) ? raw : raw.split("/").pop()!;
      const pos = frame.body_pos?.[i], quat = frame.body_quat?.[i];
      if (!names.has(name) || pos?.length !== 3 || quat?.length !== 4) return [];
      return [{name, pos: pos as [number,number,number], quat: quat as [number,number,number,number]}];
    });
    return poses.length ? poses : null;
  }, [scene, bodyNames, frame]);

  return <div className="evaluation-viewer" data-testid="trajectory-replay" data-poses={bodies?.length ?? 0}>
    <CommandArrow twist={frame?.twist} />
    {scene && modelId && revisionId && <>
      <Viewport modelId={modelId} revisionId={revisionId} scene={scene}
        liveBodies={bodies} filters={filters} hiddenNames={hidden} selectedId={selected}
        frameToken={fit} onSelect={select} />
      <div className="evaluation-tools">
        <Button onClick={() => setFit(n => n+1)}>{t("Fit model")}</Button>
        {visual && <Button aria-pressed={collision} onClick={() => setCollision(v => !v)}>{t("Collision")}</Button>}
        {selected && <code>{selected}</code>}
      </div>
    </>}
    {(failed || (frame && (!modelId || (scene && !bodies)))) &&
      <p className="evaluation-hint">{t("3D pose unavailable. Check the recorded video.")}</p>}
  </div>;
}

function CommandArrow({ twist }: { twist?: number[] }) {
  const t = useT();
  if (!twist || twist.length < 3) return null;
  const [vx, vy, wz] = twist.slice(0, 3).map(Number);
  if (![vx, vy, wz].every(Number.isFinite)) return null;
  const speed = Math.hypot(vx, vy);
  const hasLinear = speed > 1e-4;
  const hasAngular = Math.abs(wz) > 1e-4;
  const originX = 46;
  const originY = 74;
  const length = hasLinear ? Math.min(52, Math.max(10, speed * 140)) : 0;
  // Body frame: +x forward maps to screen up, +y left maps to screen left.
  const dx = hasLinear ? (-vy / speed) * length : 0;
  const dy = hasLinear ? (-vx / speed) * length : 0;
  const radius = 26;
  const sweep = Math.min(1, Math.abs(wz) / 1.0) * Math.PI * 0.9;
  const direction = wz >= 0 ? -1 : 1;
  const endX = originX + radius * Math.cos(direction * sweep);
  const endY = originY + radius * Math.sin(direction * sweep);
  const arc = `M ${originX + radius} ${originY} A ${radius} ${radius} 0 0 ${direction > 0 ? 1 : 0} ${endX} ${endY}`;
  return (
    <div
      className="evaluation-command-overlay"
      data-testid="trajectory-command-arrow"
      data-vx={vx}
      data-vy={vy}
      data-wz={wz}
      aria-label={t("Target command")}
    >
      <svg viewBox="0 0 100 110" role="img" aria-label={t("Target command")}>
        <defs>
          <marker
            id="trajectory-command-arrowhead"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor" />
          </marker>
        </defs>
        <circle cx={originX} cy={originY} r="3" fill="currentColor" />
        {hasLinear && (
          <line
            x1={originX}
            y1={originY}
            x2={originX + dx}
            y2={originY + dy}
            stroke="currentColor"
            strokeWidth="3"
            markerEnd="url(#trajectory-command-arrowhead)"
          />
        )}
        {hasAngular && (
          <path
            d={arc}
            fill="none"
            stroke="currentColor"
            strokeWidth="3"
            strokeDasharray="4 3"
            markerEnd="url(#trajectory-command-arrowhead)"
          />
        )}
      </svg>
      <span>{`vx ${vx.toFixed(2)} · vy ${vy.toFixed(2)} · wz ${wz.toFixed(2)}`}</span>
    </div>
  );
}
