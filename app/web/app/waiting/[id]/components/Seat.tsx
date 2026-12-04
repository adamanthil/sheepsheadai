import React from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import styles from "./Seat.module.css";

export interface SeatInfo {
  /** Stable across updates: the place's number, or an open slot's. */
  key: number;
  /** The seat it plays; 0 for one that sits the first hand out. */
  seat: number;
  /** "Seat 3", or past five, "Place 6" (in deal order). */
  label: string;
  /** A place nobody has taken yet, at a table of more than five. */
  open?: boolean;
  name: string;
  isAI: boolean;
  isYou: boolean;
  /** Not here right now; their place is kept for them. */
  away: boolean;
  /** The seated human's verified account username, or null. */
  account: string | null;
  /** The seated human's client id, when the viewer (the host) may remove
   * them; null otherwise. */
  removableId: string | null;
  /** Whether the viewer may move into this seat (an AI holds it). */
  takeable: boolean;
  /** Typing a chat message right now. */
  typing?: boolean;
}

interface SeatProps {
  seat: SeatInfo;
  onTake: (seat: number) => void;
  /** The viewer's move into this seat is on its way to the server. */
  taking?: boolean;
  /** Asks to remove the seat's player; the layout confirms it. */
  onRemove: (seat: SeatInfo) => void;
}

function avatar(seat: SeatInfo, size: number) {
  return (
    <SeatAvatar
      name={seat.name}
      isAI={seat.isAI}
      account={seat.account}
      size={size}
      typing={seat.typing}
      tone={seat.isYou ? "you" : "default"}
    />
  );
}

/** Desktop: one compact tile in the row of five. An AI seat offers Take
 * over; another player's seat offers the host Remove. */
export function SeatTile({ seat, onTake, taking, onRemove }: SeatProps) {
  if (seat.open) {
    return (
      <div className={`${styles.tile} ${styles.open}`} aria-label={seat.label}>
        <span className={styles.openMark} aria-hidden="true">
          +
        </span>
        <div className={styles.who}>
          <div className={styles.name}>Open</div>
          <div className={styles.sub}>{seat.label}</div>
        </div>
      </div>
    );
  }
  const sub = [
    seat.isYou ? "You" : null,
    seat.away ? "Away" : seat.label,
    seat.account ? `@${seat.account}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <div
      className={`${styles.tile} ${seat.isYou ? styles.yours : ""}`}
      role="group"
      aria-label={seat.label}
    >
      {avatar(seat, 40)}
      <div className={styles.who}>
        <div className={styles.name}>{seat.name}</div>
        <div className={styles.sub}>{sub}</div>
      </div>
      {seat.takeable && !seat.isYou && (
        <button
          type="button"
          className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm} ${taking ? ds.btnBusy : ""}`}
          onClick={() => onTake(seat.seat)}
          disabled={taking}
          aria-busy={taking}
        >
          Take over
        </button>
      )}
      {seat.removableId && (
        <button
          type="button"
          className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm} ${styles.remove}`}
          onClick={() => onRemove(seat)}
        >
          Remove
        </button>
      )}
    </div>
  );
}

/** Mobile: one seat in the strip of five. Tapping an AI seat sits there;
 * the host taps another player's seat to remove them. */
export function SeatChip({ seat, onTake, taking, onRemove }: SeatProps) {
  if (seat.open) {
    return (
      <div className={`${styles.chip} ${styles.open}`}>
        <span className={styles.openMark} aria-hidden="true">
          +
        </span>
        <span className={styles.chipName}>Open</span>
        <span className={styles.sub}>&nbsp;</span>
      </div>
    );
  }
  const body = (
    <>
      {avatar(seat, 42)}
      <span className={styles.chipName}>{seat.name}</span>
      <span className={`${styles.sub} ${seat.isYou ? styles.you : ""}`}>
        {seat.isYou ? "You" : seat.away ? "Away" : seat.label}
      </span>
    </>
  );
  if (seat.takeable && !seat.isYou) {
    return (
      <button
        type="button"
        className={`${styles.chip} ${taking ? ds.btnBusy : ""}`}
        onClick={() => onTake(seat.seat)}
        disabled={taking}
        aria-busy={taking}
        aria-label={`Sit in ${seat.name}’s seat, ${seat.label.toLowerCase()}`}
      >
        {body}
      </button>
    );
  }
  if (seat.removableId) {
    return (
      <button
        type="button"
        className={styles.chip}
        onClick={() => onRemove(seat)}
        aria-label={`Remove ${seat.name}`}
      >
        {body}
      </button>
    );
  }
  return <div className={styles.chip}>{body}</div>;
}
