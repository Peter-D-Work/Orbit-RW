import { describe, expect, it } from "vitest";
import { localizeError, translate, type Message } from "./index";
import { zh } from "./messages";

describe("Studio translations", () => {
  it("preserves all placeholders in every nonempty translation", () => {
    const placeholders = (text: string) => (text.match(/\{\d+\}/g) ?? []).sort();
    for (const [key, text] of Object.entries(zh)) {
      expect(text.trim(), key).not.toBe("");
      expect(placeholders(text), key).toEqual(placeholders(key));
    }
  });

  it("keeps identifiers literal even if they resemble copy or placeholders", () => {
    expect(translate("zh-CN", "Hide {0}", "Settings_{0}")).toBe("隐藏 Settings_{0}");
    expect(translate("en", "Hide {0}", "躯干")).toBe("Hide 躯干");
  });

  it("localizes client failures while preserving status and server details", () => {
    const t = (key: Message) => translate("zh-CN", key);
    expect(localizeError(t, "Failed to load scene (404)")).toBe("无法加载场景 (404)");
    expect(localizeError(t, "invalid joint fl_hip")).toBe("请求失败 · invalid joint fl_hip");
  });
});
