import React from "react";
import { PlayingCard, ds } from "../../../../lib/ds";
import type { HandSeat } from "../../../../lib/types";
import styles from "./handReview.module.css";
import { GAME_SEATS, seatAfter } from "../../../../lib/seats";

/** A trick a card was played to: the five seats in playing order, the
 * cards down, and a gap for each seat still to play. At the decision the
 * player's own gap is their turn; once the trick has been played out, the
 * player's card is ringed and the card that took it given a firmer edge.
 *
 * A seat carries its role only where the table knew it at the decision.
 * The picker is always known. The partner is known once the card that
 * names them has been played, and to the partner themselves from the
 * start. */
export default function TrickRow({
  plays,
  seat,
  seats,
  partnerKnown,
  winner = null,
}: {
  /** [seat, card] plays in the order they were made. */
  plays: [number, string][];
  seat: number;
  seats: HandSeat[];
  partnerKnown: boolean;
  /** The seat that took the trick, once it has been played out. */
  winner?: number | null;
}) {
  const played = new Map(plays);
  const lead = plays.length ? plays[0][0] : seat;
  const order = GAME_SEATS.map((_, i) => seatAfter(lead, i));

  const roleOf = (n: number): string | null => {
    const role = seats.find((s) => s.seat === n)?.role;
    if (role === "picker") return "Picker";
    if (role === "partner" && (partnerKnown || n === seat)) return "Partner";
    return null;
  };

  return (
    <ol className={styles.trick} aria-label="The trick, in playing order">
      {order.map((n) => {
        const card = played.get(n);
        const you = n === seat;
        const role = roleOf(n);
        const mark = you
          ? styles.trickMine
          : n === winner
            ? styles.trickWinner
            : undefined;
        return (
          <li key={n} className={you ? styles.trickYou : undefined}>
            {card ? (
              <PlayingCard code={card} largeIndex className={mark} />
            ) : (
              <span
                className={`${styles.trickEmpty} ${you ? styles.trickTurn : ""}`}
                aria-label={you ? "Your turn" : "Yet to play"}
              />
            )}
            <span className={styles.trickSeat}>
              {you ? "You" : `Seat ${n}`}
            </span>
            {role && (
              <span
                className={`${ds.badge} ${role === "Picker" ? ds.badgeInk : ds.badgeQuiet} ${styles.trickRole}`}
              >
                {role}
              </span>
            )}
          </li>
        );
      })}
    </ol>
  );
}
