import type { TableView } from "../../../../lib/types";
import { placeAtSeat, spokenName } from "../../../../lib/places";

/** Who plays a seat, in a sentence. */
export function nameForSeat(
  seat: number | null | undefined,
  table: TableView | null | undefined,
): string {
  if (!seat) return "";
  const place = placeAtSeat(table, seat);
  return place ? spokenName(place) : `Seat ${seat}`;
}
