import type { TableView } from "../../../../lib/types";
import { placeAtSeat } from "../../../../lib/places";

// Get player name for a seat from table data
export function nameForSeat(
  seat: number | null | undefined,
  table: TableView | null | undefined,
): string {
  if (!seat) return "";
  return placeAtSeat(table, seat)?.name || `Seat ${seat}`;
}

// The seated human's verified account username, if any
export function accountForSeat(
  seat: number,
  table: TableView | null | undefined,
): string | null {
  return placeAtSeat(table, seat)?.account ?? null;
}

// Whether a spectator may take over a seat now: the AI holds it and, mid-
// hand, was also dealt it (a human's hand stays theirs to reclaim)
export function isTakeableSeat(
  seat: number,
  table: TableView | null | undefined,
): boolean {
  return Boolean(placeAtSeat(table, seat)?.takeable);
}

// Check if a seat is AI-controlled
export function isAiSeat(
  seat: number,
  table: TableView | null | undefined,
): boolean {
  return Boolean(placeAtSeat(table, seat)?.isAI);
}

// Who plays a seat now: a player's client id, or the AI's id
export function occupantOfSeat(
  seat: number,
  table: TableView | null | undefined,
): string | null {
  return placeAtSeat(table, seat)?.occupantId ?? null;
}
