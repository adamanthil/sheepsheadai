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
