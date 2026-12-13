import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { STORAGE_KEYS } from "./storage";

// The store picks its backing at first use, so each case loads a fresh copy
// of the modules against the window it sets up.
async function fresh(stored: Record<string, string> = {}) {
  vi.resetModules();
  const values = new Map(Object.entries(stored));
  vi.stubGlobal("window", {
    localStorage: {
      getItem: (k: string) => values.get(k) ?? null,
      setItem: (k: string, v: string) => void values.set(k, v),
      removeItem: (k: string) => void values.delete(k),
    },
  });
  return { ...(await import("./turnChimeSetting")), values };
}

describe("turnChimeSetting", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => vi.unstubAllGlobals());

  it("is off when nothing is stored", async () => {
    const { turnChimeSetting } = await fresh();
    expect(turnChimeSetting("t1")).toBe(false);
  });

  it("lets a table's setting win over the last choice, either way", async () => {
    const { turnChimeSetting } = await fresh({
      [STORAGE_KEYS.turnChime]: "on",
      [STORAGE_KEYS.turnChimeAt("t1")]: "off",
      [STORAGE_KEYS.turnChimeAt("t2")]: "on",
    });
    expect(turnChimeSetting("t1")).toBe(false);
    expect(turnChimeSetting("t2")).toBe(true);
  });

  it("is off when storage throws", async () => {
    vi.resetModules();
    vi.stubGlobal("window", {
      localStorage: {
        getItem: () => {
          throw new Error("blocked");
        },
      },
    });
    const { turnChimeSetting } = await import("./turnChimeSetting");
    expect(turnChimeSetting("t1")).toBe(false);
  });
});

describe("saveTurnChime", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => vi.unstubAllGlobals());

  it("starts a table with no setting from the last choice made", async () => {
    const { saveTurnChime, turnChimeSetting } = await fresh();
    saveTurnChime("t1", true);
    expect(turnChimeSetting("t1")).toBe(true);
    expect(turnChimeSetting("t2")).toBe(true);
  });

  it("leaves a table that has its own setting as it was", async () => {
    const { saveTurnChime, turnChimeSetting } = await fresh();
    saveTurnChime("t1", true);
    saveTurnChime("t2", false);
    expect(turnChimeSetting("t1")).toBe(true);
    expect(turnChimeSetting("t2")).toBe(false);
    expect(turnChimeSetting("t3")).toBe(false);
  });
});
