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
  frame?: { body_pos: number[][]; body_quat: number[][] } | null;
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
