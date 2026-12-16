import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

interface FakeNode {
  kind: "gain" | "oscillator" | "destination";
  to: FakeNode[];
  connect: (to: FakeNode) => void;
}

function node(kind: FakeNode["kind"]): FakeNode {
  const made: FakeNode = {
    kind,
    to: [],
    connect: (to) => void made.to.push(to),
  };
  return made;
}

function reaches(from: FakeNode, target: FakeNode): boolean {
  return from === target || from.to.some((next) => reaches(next, target));
}

/** As much of an AudioContext as the chime touches, keeping what it was
 * asked to play. */
class FakeAudioContext {
  static made: FakeAudioContext[] = [];
  /** As a browser that will not start audio outside a gesture. */
  static refuses = false;
  state: "suspended" | "interrupted" | "running" = "suspended";
  currentTime = 10;
  destination = node("destination");
  notes: {
    pitch: number;
    at: number;
    until: number;
    node: FakeNode;
    ramps: [number, number][];
  }[] = [];
  gains: (FakeNode & { gain: { value: number } })[] = [];
  resume = vi.fn(async () => {
    if (!FakeAudioContext.refuses) this.state = "running";
  });

  constructor() {
    FakeAudioContext.made.push(this);
  }

  createGain() {
    const ramps: [number, number][] = [];
    const made = Object.assign(node("gain"), {
      ramps,
      gain: {
        value: 1,
        setValueAtTime: (v: number, t: number) => void ramps.push([v, t]),
        linearRampToValueAtTime: (v: number, t: number) =>
          void ramps.push([v, t]),
        exponentialRampToValueAtTime: (v: number, t: number) => {
          if (v <= 0) throw new RangeError("an exponential ramp to zero");
          ramps.push([v, t]);
        },
      },
    });
    this.gains.push(made);
    return made;
  }

  createOscillator() {
    const note = { pitch: 0, at: 0, until: 0, node: node("oscillator") };
    const all = this.notes;
    return {
      frequency: {
        set value(pitch: number) {
          note.pitch = pitch;
        },
      },
      connect: (to: FakeNode & { ramps: [number, number][] }) => {
        note.node.connect(to);
        all.push({ ...note, ramps: to.ramps });
      },
      start: (at: number) => void (note.at = at),
      stop: (at: number) => {
        const kept = all.find((n) => n.node === note.node);
        if (kept) Object.assign(kept, { at: note.at, until: at });
      },
    };
  }
}

async function fresh() {
  vi.resetModules();
  FakeAudioContext.made = [];
  FakeAudioContext.refuses = false;
  vi.stubGlobal("window", { AudioContext: FakeAudioContext });
  return import("./turnChime");
}

describe("the turn chime", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => vi.unstubAllGlobals());

  it("stays silent until the page has been unlocked", async () => {
    const { playTurnChime } = await fresh();
    playTurnChime();
    expect(FakeAudioContext.made[0].notes).toEqual([]);
  });

  it("plays C5, then F5 a moment later", async () => {
    const { playTurnChime, unlockTurnChime } = await fresh();
    expect(await unlockTurnChime()).toBe(true);
    playTurnChime();
    const ctx = FakeAudioContext.made[0];
    const lowest = (at: number) =>
      Math.min(...ctx.notes.filter((n) => n.at === at).map((n) => n.pitch));
    const starts = [...new Set(ctx.notes.map((n) => n.at))].sort();
    expect(starts).toHaveLength(2);
    expect(starts[0]).toBe(10);
    expect(starts[1]).toBeCloseTo(10.14);
    expect(lowest(starts[0])).toBe(523.25);
    expect(lowest(starts[1])).toBe(698.46);
  });

  it("sends every note to the speakers, audibly", async () => {
    const { playTurnChime, unlockTurnChime } = await fresh();
    await unlockTurnChime();
    playTurnChime();
    const ctx = FakeAudioContext.made[0];
    expect(ctx.notes.length).toBeGreaterThan(0);
    for (const note of ctx.notes) {
      expect(reaches(note.node, ctx.destination)).toBe(true);
    }
    const master = ctx.gains.find((g) => g.to.includes(ctx.destination));
    expect(master?.gain.value).toBeGreaterThan(0);
  });

  it("fades each note to silence before stopping it", async () => {
    const { playTurnChime, unlockTurnChime } = await fresh();
    await unlockTurnChime();
    playTurnChime();
    for (const note of FakeAudioContext.made[0].notes) {
      const [level, at] = note.ramps[note.ramps.length - 1];
      expect(level).toBe(0);
      expect(at).toBe(note.until);
      expect(note.until).toBeGreaterThan(note.at);
    }
  });

  it("unlocks again after a phone has interrupted it", async () => {
    const { playTurnChime, unlockTurnChime } = await fresh();
    await unlockTurnChime();
    const ctx = FakeAudioContext.made[0];
    ctx.state = "interrupted";
    playTurnChime();
    expect(ctx.notes).toEqual([]);
    expect(await unlockTurnChime()).toBe(true);
    playTurnChime();
    expect(ctx.notes.length).toBeGreaterThan(0);
  });

  it("stays silent where the browser refuses to unlock", async () => {
    const { previewTurnChime } = await fresh();
    FakeAudioContext.refuses = true;
    await previewTurnChime();
    expect(FakeAudioContext.made[0].notes).toEqual([]);
  });

  it("stays silent where the browser rejects the unlock", async () => {
    const { previewTurnChime, unlockTurnChime } = await fresh();
    await unlockTurnChime();
    const ctx = FakeAudioContext.made[0];
    ctx.state = "suspended";
    ctx.resume.mockRejectedValue(new DOMException("no", "NotAllowedError"));
    await previewTurnChime();
    expect(ctx.notes).toEqual([]);
  });

  it("does not hide an unlock that fails some other way", async () => {
    const { unlockTurnChime } = await fresh();
    await unlockTurnChime();
    const ctx = FakeAudioContext.made[0];
    ctx.state = "suspended";
    ctx.resume.mockRejectedValue(new TypeError("broken"));
    await expect(unlockTurnChime()).rejects.toThrow(TypeError);
  });

  it("plays when turned on from a click, unlocking as it goes", async () => {
    const { previewTurnChime } = await fresh();
    await previewTurnChime();
    const ctx = FakeAudioContext.made[0];
    expect(ctx.resume).toHaveBeenCalledOnce();
    expect(ctx.notes.length).toBeGreaterThan(0);
  });

  it("uses one audio context however often it plays", async () => {
    const { playTurnChime, unlockTurnChime } = await fresh();
    await unlockTurnChime();
    playTurnChime();
    playTurnChime();
    expect(FakeAudioContext.made).toHaveLength(1);
  });

  it("does nothing where there is no Web Audio", async () => {
    vi.resetModules();
    vi.stubGlobal("window", {});
    const { playTurnChime, unlockTurnChime } = await import("./turnChime");
    expect(await unlockTurnChime()).toBe(false);
    expect(() => playTurnChime()).not.toThrow();
  });
});
