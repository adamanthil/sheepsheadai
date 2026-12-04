import { describe, expect, it } from "vitest";
import { offTheTable, sittingOutNext } from "./standing";
import { PLAYING } from "./testing/tableState";
import type { ViewerStanding } from "./types";

const you = (over: Partial<ViewerStanding>): ViewerStanding => ({
  ...PLAYING,
  ...over,
});

describe("offTheTable", () => {
  it("gives someone waiting their prospects, and a way out of the wait", () => {
    const told = (over: Partial<ViewerStanding>) =>
      offTheTable(you({ now: "waiting", ...over }), false);
    expect(told({})).toEqual({
      note: "You’re in next hand",
      choice: { label: "Just watch", out: true },
    });
    expect(told({ placeHeldFor: "Di" }).note).toBe(
      "In next hand unless Di is back",
    );
    expect(told({ next: null }).note).toBe("In line for a seat");
  });

  it("lets someone only watching ask to be dealt in", () => {
    expect(offTheTable(you({ now: "watching", next: null }), false)).toEqual({
      note: null,
      choice: { label: "Deal me in", out: false },
    });
  });

  it("says why you sit this hand out, then what comes next", () => {
    const dealing = you({ now: "dealing" });
    expect(offTheTable(dealing, false).note).toBe(
      "You’re dealing · sitting out",
    );
    expect(offTheTable(dealing, true).note).toBe("You’re in next hand");
    const again = you({ now: "sitting_out", next: "dealing" });
    expect(offTheTable(again, true).note).toBe("You deal next, sitting out");
  });

  it("offers one choice about the hands to come, whichever way it points", () => {
    const out = you({ now: "dealt_out", next: null, dealtOutNext: true });
    expect(offTheTable(out, false).choice?.label).toBe("Deal me back in");
    const back = you({ now: "dealt_out" });
    expect(offTheTable(back, false)).toEqual({
      note: "You’re in next hand",
      choice: { label: "Stay out", out: true },
    });
    // Asked out while sitting out in turn: the same words.
    const turn = you({ now: "sitting_out", next: null, dealtOutNext: true });
    expect(offTheTable(turn, false)).toEqual({
      note: "Dealt out",
      choice: { label: "Deal me back in", out: false },
    });
  });

  it("doesn't offer the last one in a way out", () => {
    const last = you({ now: "sitting_out", sitOut: "last_in" });
    expect(offTheTable(last, false).choice).toBeNull();
  });
});

describe("sittingOutNext", () => {
  it("speaks up only when the next hand leaves you out", () => {
    expect(sittingOutNext(PLAYING)).toBeNull();
    expect(sittingOutNext(you({ next: "dealing" }))).toBe(
      "You deal next, sitting out",
    );
    expect(sittingOutNext(you({ next: null, dealtOutNext: true }))).toBe(
      "Dealt out",
    );
  });
});
