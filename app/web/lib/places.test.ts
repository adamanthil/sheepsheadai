import { describe, expect, it } from "vitest";
import { playerCount } from "./places";
import { placesNamed } from "./testing/tableState";

describe("playerCount", () => {
  it("counts the players at the table, not AIs or anyone away", () => {
    const places = placesNamed(["Ann", "Bo", "Cy", "Di", "Ed"]);
    places[1] = { ...places[1], state: "dealt_out", seat: null };
    places[2] = { ...places[2], state: "away", seat: null };
    places[3] = { ...places[3], isAI: true, ownerId: null };
    expect(playerCount({ places })).toBe(3);
  });
});
