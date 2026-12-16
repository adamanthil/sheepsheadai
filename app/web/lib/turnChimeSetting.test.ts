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
    expect(turnChimeSetting()).toBe(false);
  });

  it("reads what was stored", async () => {
    const on = await fresh({ [STORAGE_KEYS.turnChime]: "on" });
    expect(on.turnChimeSetting()).toBe(true);
    const off = await fresh({ [STORAGE_KEYS.turnChime]: "off" });
    expect(off.turnChimeSetting()).toBe(false);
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
    expect(turnChimeSetting()).toBe(false);
  });
});

describe("saveTurnChime", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => vi.unstubAllGlobals());

  it("keeps the choice under the one key", async () => {
    const { saveTurnChime, turnChimeSetting, values } = await fresh();
    saveTurnChime(true);
    expect(turnChimeSetting()).toBe(true);
    saveTurnChime(false);
    expect(turnChimeSetting()).toBe(false);
    expect([...values.keys()]).toEqual([STORAGE_KEYS.turnChime]);
  });
});
