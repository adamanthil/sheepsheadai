// The five game seats every hand is played at: seat 1 bids and leads first,
// seat 5 deals. Mirrors server/runtime/seats.py.

export const SEATS_PER_HAND = 5;
export const GAME_SEATS: readonly number[] = [1, 2, 3, 4, 5];

/** The seat `steps` places after `seat` in play order. */
export function seatAfter(seat: number, steps = 1): number {
  return ((seat - 1 + steps) % SEATS_PER_HAND) + 1;
}
