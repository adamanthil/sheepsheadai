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

/** The place `occupantId` plays now. */
export function placeOf(
  table: WithPlaces,
  occupantId: string | null | undefined,
): PlaceView | undefined {
  if (!occupantId) return undefined;
  return table?.places.find((p) => p.occupantId === occupantId);
}

/** The places playing a seat this hand, in seat order. */
export function seatedPlaces(table: WithPlaces): PlaceView[] {
  return (table?.places ?? [])
    .filter((p) => p.seat != null)
    .sort((a, b) => (a.seat ?? 0) - (b.seat ?? 0));
}

/** The place that belongs to `clientId`, whether or not they play it now. */
export function ownPlace(
  table: WithPlaces,
  clientId: string | null | undefined,
): PlaceView | undefined {
  if (!clientId) return undefined;
  return table?.places.find((p) => p.ownerId === clientId);
}

/** The place numbered `n` in deal order. */
export function placeNumbered(
  table: WithPlaces,
  n: number | null | undefined,
): PlaceView | undefined {
  if (!n) return undefined;
  return table?.places.find((p) => p.place === n);
}

/** Who a place is: its player's name, or the AI's on an AI place. */
export function placeName(place: PlaceView): string {
  return place.ownerName ?? place.name;
}

/** The places sitting this hand out, in deal order. */
export function placesSittingOut(table: WithPlaces): PlaceView[] {
  return (table?.places ?? []).filter((p) => p.seat == null);
}

/** "Ann", "Ann and Bo", "Ann, Bo and Cy". */
export function listNames(names: string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}
