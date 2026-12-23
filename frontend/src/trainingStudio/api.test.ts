import { describe, expect, it } from "vitest";
import { distillationStartPayload } from "./api";

describe("distillation start payload", () => {
  it("keeps PPO starts free of distillation fields", () => {
    expect(distillationStartPayload("smoke")).toEqual({ kind: "smoke", created_by: "gui" });
  });

  it("sends the shared distillation start fields", () => {
    expect(
      distillationStartPayload("train", {
        teachers: [
          { expert_id: "walk_teacher", policy_artifact_id: "pol_a" },
          { expert_id: "recovery_teacher", policy_artifact_id: "pol_b" },
        ],
        expert_rule_config: { experts: [], no_match_policy: { strategy: "none" } },
        warm_start_checkpoint_id: "ckpt_student",
      }),
    ).toEqual({
      kind: "train",
      created_by: "gui",
      teachers: [
        { expert_id: "walk_teacher", policy_artifact_id: "pol_a" },
        { expert_id: "recovery_teacher", policy_artifact_id: "pol_b" },
      ],
      expert_rule_config: { experts: [], no_match_policy: { strategy: "none" } },
      warm_start_checkpoint_id: "ckpt_student",
    });
  });
});
