// Reading a table's places: every spot at the table, in deal order, and
// the seat (if any) each one plays this hand.
import type { TableView } from "./types";

export type PlaceView = TableView["places"][number];

type WithPlaces = Pick<TableView, "places"> | null | undefined;

/** The place playing `seat` this hand. */
export function placeAtSeat(
  table: WithPlaces,
  seat: number | null | undefined,
): PlaceView | undefined {
  if (!seat) return undefined;
  return table?.places.find((p) => p.seat === seat);
}

/** The place that belongs to `clientId`, whether or not they play it now. */
export function ownPlace(
  table: WithPlaces,
  clientId: string | null | undefined,
): PlaceView | undefined {
  if (!clientId) return undefined;
  return table?.places.find((p) => p.ownerId === clientId);
}

/** Who plays a place, in a sentence. On the table an AI playing for Ann
 * goes by Ann's name under an AI badge; where there is no badge, it is
 * "Ann's AI". */
export function spokenName(place: PlaceView): string {
  return place.ownerId && place.isAI ? `${place.name}’s AI` : place.name;
}

/** The places still at the table: not one whose player has left, which
 * only stays for the hand it is in. */
export function livePlaces(table: WithPlaces): PlaceView[] {
  return (table?.places ?? []).filter((p) => p.state !== "left");
}

/** How many players are at the table: those with a place, dealt in this
 * hand or not, but nobody who is away. */
export function playerCount(table: WithPlaces): number {
  return livePlaces(table).filter((p) => p.ownerId && p.state !== "away")
    .length;
}

/** "Ann", "Ann and Bo", "Ann, Bo and Cy". */
export function listNames(names: string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}
