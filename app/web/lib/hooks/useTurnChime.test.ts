import { describe, expect, it } from "vitest";

import { turnStarted } from "./useTurnChime";

describe("turnStarted", () => {
  it("is true only on the change to your turn", () => {
    expect(turnStarted(false, true)).toBe(true);
    expect(turnStarted(true, true)).toBe(false);
    expect(turnStarted(true, false)).toBe(false);
    expect(turnStarted(false, false)).toBe(false);
  });
});
