import { SEATS_PER_HAND } from "../../../../lib/seats";
import type { TableView } from "../../../../lib/types";
import type { SeatInfo } from "../components/Seat";

/** The waiting room's seats. At five they are the seats of the first hand,
 * in order; past five, every place in deal order, then the open ones. */
export function waitingSeats({
  table,
  clientId,
  openSeats,
  typistIds,
  removableId,
}: {
  table: TableView;
  clientId: string;
  openSeats: number[];
  typistIds: string[];
  removableId: (target: string | null | undefined) => string | null;
}): SeatInfo[] {
  const wide = Math.max(table.tableSize, table.places.length) > SEATS_PER_HAND;
  const places = wide
    ? table.places
    : [...table.places].sort((a, b) => (a.seat ?? 0) - (b.seat ?? 0));
  const seats: SeatInfo[] = places.map((place, i) => ({
    key: place.place,
    seat: place.seat ?? 0,
    label: wide ? `Place ${i + 1}` : `Seat ${place.seat}`,
    name: place.name,
    isAI: !place.ownerId,
    isYou: !!clientId && place.ownerId === clientId,
    away: place.state === "away",
    account: place.account ?? null,
    removableId: removableId(place.ownerId),
    takeable: !!place.seat && openSeats.includes(place.seat),
    typing: !!place.ownerId && typistIds.includes(place.ownerId),
  }));
  for (let i = places.length; wide && i < table.tableSize; i++) {
    seats.push({
      key: 100 + i,
      seat: 0,
      label: `Place ${i + 1}`,
      open: true,
      name: "Open",
      isAI: false,
      isYou: false,
      away: false,
      account: null,
      removableId: null,
      takeable: false,
    });
  }
  return seats;
}
