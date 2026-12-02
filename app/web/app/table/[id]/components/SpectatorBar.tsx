import React, { useState } from "react";
import { ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { TableView } from "../../../../lib/types";
import { formatClock } from "../lib/tableSelectors";
import { isAiSeat, isTakeableSeat, nameForSeat } from "../utils/seatMath";
import styles from "./SpectatorBar.module.css";
import { GAME_SEATS } from "../../../../lib/seats";
import { placeOf, type PlaceView } from "../../../../lib/places";

/** Time left on the acting player's turn clock, red for the last 5s. */
function TurnClock({ secondsLeft }: { secondsLeft: number | null }) {
  if (secondsLeft === null) return null;
  return (
    <span
      className={`${styles.clock} ${secondsLeft <= 5 ? styles.clockUrgent : ""}`}
      aria-label={`${secondsLeft} seconds left to move`}
    >
      {formatClock(secondsLeft)}
    </span>
  );
}

interface SpectatorBarProps {
  table: TableView;
  actorName: string;
  /** Resolves false when the server refused the seat. */
  onTakeSeat: (seat: number) => Promise<boolean>;
  isMobile: boolean;
  secondsLeft: number | null;
  /** Set when the turn clock moved this spectator out of a seat. */
  homeOccupant?: string | null;
  /** Set for a newcomer who joined mid-hand: the AI they take over from
   * when the next hand is dealt. */
  queuedOccupant?: string | null;
  /** Your own place, while it sits this hand out or the AI plays it. */
  ownPlace?: PlaceView;
  /** Sit out from the next deal on, or be dealt back in; without a place,
   * give up the wait for a seat. Resolves false when refused. */
  onDealOut: (on: boolean) => Promise<boolean>;
  /** Between hands: what the table waits on, in place of "Watching". */
  waitingNote?: string;
  /** Between hands on mobile: the last-trick button, whose usual line
   * under the table is gone. */
  lastTrick?: React.ReactNode;
}

/** Stands in for the hand while you watch: one button per AI seat
 * that was dealt to the AI, each taking over that AI's hand where it
 * stands. A player the turn clock moved out is offered only their own seat
 * back while its AI still holds it (the server enforces both rules). A
 * newcomer who joined mid-hand is told whose seat they get at the next
 * deal, with Take seat now and Just watch as the quieter options. A
 * player sitting out is told why, with the way back in (or out). Between
 * hands it also says what the table waits on, standing in for the
 * hand-over bar. */
export default function SpectatorBar(props: SpectatorBarProps) {
  // Held on success: the bar goes away when the seat's state arrives.
  const taking = useBusy();
  const dealing = useBusy();
  const [pressed, setPressed] = useState<number | null>(null);
  const seatOf = (occ: string | null | undefined) =>
    placeOf(props.table, occ)?.seat ?? undefined;
  const homeSeat = seatOf(props.homeOccupant);
  const queuedSeat =
    homeSeat === undefined ? seatOf(props.queuedOccupant) : undefined;
  // An earmarked newcomer may sit down mid-hand; between hands the next
  // deal seats them anyway.
  const queuedSeats =
    queuedSeat === undefined || props.waitingNote !== undefined
      ? []
      : [queuedSeat].filter((s) => isTakeableSeat(s, props.table));
  // Your own place's AI stands in for you, or it sits the hand out.
  const own = homeSeat === undefined ? props.ownPlace : undefined;
  const aiSeats =
    homeSeat !== undefined
      ? [homeSeat]
      : own
        ? []
        : queuedSeat !== undefined
          ? queuedSeats
          : GAME_SEATS.filter(
              (s) => isAiSeat(s, props.table) && isTakeableSeat(s, props.table),
            );
  const sitting = own ? sittingOut(own) : null;
  // Watching with no place: a table with room deals you in next hand.
  const room =
    props.table.places.filter((p) => p.state !== "left").length <
    props.table.tableSize;
  const dealChoice =
    sitting?.choice ??
    (queuedSeat !== undefined
      ? { label: "Just watch", out: true }
      : !own && homeSeat === undefined && aiSeats.length === 0 && room
        ? { label: "Deal me in", out: false }
        : null);
  const dealButton = dealChoice && (
    <button
      className={`${ds.btn} ${dealChoice.out ? ds.btnGhost : ds.btnAccent} ${dealing.busy ? ds.btnBusy : ""}`}
      onClick={() => void dealing.run(() => props.onDealOut(dealChoice.out))}
      disabled={dealing.busy}
      aria-busy={dealing.busy}
    >
      {dealChoice.label}
    </button>
  );
  const queuedNote = queuedSeat !== undefined && (
    <span className={styles.helper}>
      You take over from {nameForSeat(queuedSeat, props.table)} next hand
    </span>
  );
  const status =
    props.waitingNote ??
    sitting?.status ??
    (props.actorName
      ? `Watching · waiting for ${props.actorName}…`
      : "Watching");

  const seatButtons = aiSeats.map((seat) => (
    <button
      key={seat}
      className={`${ds.btn} ${seat === queuedSeat ? ds.btnGhost : ds.btnAccent} ${taking.busy && seat === pressed ? ds.btnBusy : ""}`}
      onClick={() => {
        setPressed(seat);
        void taking.run(() => props.onTakeSeat(seat), { hold: true });
      }}
      disabled={taking.busy}
      aria-busy={taking.busy && seat === pressed}
    >
      {seat === homeSeat
        ? `Take back seat ${seat}`
        : seat === queuedSeat
          ? "Take seat now"
          : `Take seat ${seat} · ${nameForSeat(seat, props.table)}`}
    </button>
  ));
  if (props.isMobile) {
    return (
      <div className={styles.mob}>
        <div className={styles.mobHelper}>
          {props.lastTrick && (
            <span className={styles.lastTrick}>{props.lastTrick}</span>
          )}
          {status}
          <TurnClock secondsLeft={props.secondsLeft} />
        </div>
        <div className={styles.mobRow}>
          {queuedNote}
          {seatButtons}
          {dealButton}
        </div>
      </div>
    );
  }

  return (
    <div className={styles.desk}>
      <span className={styles.waiting}>
        {status}
        <TurnClock secondsLeft={props.secondsLeft} />
      </span>
      <div className={styles.deskRight}>
        {queuedNote}
        {seatButtons.length || queuedNote || dealButton ? (
          seatButtons
        ) : (
          <span className={styles.helper}>No seats to take over this hand</span>
        )}
        {dealButton}
      </div>
    </div>
  );
}

/** Why your own place is out of this hand, and the one choice to offer. */
function sittingOut(own: PlaceView): {
  status: string;
  choice: { label: string; out: boolean };
} {
  if (own.state === "joining") {
    return {
      status: "You're in next hand",
      choice: { label: "Just watch", out: true },
    };
  }
  if (own.dealtOutNext) {
    return {
      status:
        own.state === "ai_playing"
          ? "Watching · AI plays your seat"
          : "Watching",
      choice: { label: "Deal me back in", out: false },
    };
  }
  if (own.state === "watching" || own.state === "ai_playing") {
    return {
      status: "Back in next hand",
      choice: { label: "Stay out", out: true },
    };
  }
  return {
    status:
      own.state === "dealing" ? "You're dealing · sitting out" : "Sitting out",
    choice: { label: "Deal me out", out: true },
  };
}
