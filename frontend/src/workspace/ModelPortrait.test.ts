import { describe, expect, it } from "vitest";
import { featuredModel } from "./ModelPortrait";
import type { ModelLibraryItem } from "./api";
import type { ExperimentRun, ExperimentSpec } from "../trainingStudio/types";

function model(id: string, day: number): ModelLibraryItem {
  return {
    id, created_at: `2026-12-${day}T00:00:00Z`,
    revisions: [2,1].map(n => ({id:id+"-r"+n,validation_status:"valid",revision_number:n})),
  } as ModelLibraryItem;
}

function training(model_revision_id: string, day: number) {
  return {
    experiment: {model_revision_id} as ExperimentSpec,
    run: {created_at:`2026-12-${day}T00:00:00Z`} as ExperimentRun,
  };
}

describe("project portrait", () => {
  const models = [model("a",10),model("b",14)];
  it("uses the actual training revision even when there is a later edit", () => {
    expect(featuredModel(models,training("a-r1",15))).toMatchObject({trained:true,revision:{id:"a-r1"}});
  });
  it("prefers a newer import and falls back for archived training models", () => {
    expect(featuredModel(models,training("a-r1",12))?.revision.id).toBe("b-r2");
    expect(featuredModel(models,training("old",16))?.revision.id).toBe("b-r2");
  });
  it("skips invalid revisions and handles an empty library", () => {
    const item=model("c",16);
    item.revisions[0].validation_status="invalid";
    expect(featuredModel([item])?.revision.id).toBe("c-r1");
    expect(featuredModel([])).toBeUndefined();
  });
});
