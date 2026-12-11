import type React from "react";
import { ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { ViewerStanding } from "../../../../lib/types";
import { offTheTable, type DealChoice } from "../../../../lib/standing";
import { formatClock } from "../lib/tableSelectors";
import styles from "./SpectatorBar.module.css";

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
  you: ViewerStanding;
  actorName: string;
  isMobile: boolean;
  secondsLeft: number | null;
  betweenHands: boolean;
  /** Between hands: what the table waits on. Null for the host, whose deal
   * it is. */
  waitingNote: string | null;
  /** Resolves false when the server refused the seat. */
  onTakeSeat: (seat: number) => Promise<boolean>;
  /** Sit out from the next deal on, or be dealt in. Resolves false when
   * refused. */
  onDealOut: (out: boolean) => Promise<boolean>;
  /** Between hands on mobile: the last-trick button, whose usual line
   * under the table is gone. */
  lastTrick?: React.ReactNode;
}

/** Stands in for the hand while you watch. On the left is the table's
 * business: who it waits on, with their turn clock. On the right is yours:
 * where you stand, and what you can do about it -- sit down early in the
 * seat you are due, take back your own, or sit out of the hands to come or
 * back into them. A watcher asks to be dealt in first; the server then
 * offers the one seat they are due, if its hand can be taken over now.
 * Kept apart, the clock is not read as counting down to your next hand. */
export default function SpectatorBar(props: SpectatorBarProps) {
  const { you, betweenHands } = props;
  // Held on success: the bar goes away when the seat's state arrives.
  const taking = useBusy();
  const dealing = useBusy();
  const { note, choice } = offTheTable(you, betweenHands);
  // The server offers at most one seat: yours, or the one you are due.
  const yourSeat = you.openSeats[0] ?? null;
  const parts: BarParts = {
    status: betweenHands
      ? (props.waitingNote ?? "")
      : props.actorName
        ? `Watching · waiting for ${props.actorName}…`
        : "Watching",
    // A seat of your own to go back to says enough.
    note: you.now === "away" && yourSeat !== null ? null : note,
    choice: you.now === "away" && yourSeat !== null ? null : choice,
    yourSeat,
    isHome: you.now === "away",
    busyTaking: taking.busy,
    take: () => {
      if (yourSeat !== null)
        void taking.run(() => props.onTakeSeat(yourSeat), { hold: true });
    },
    busyChoice: dealing.busy,
    choose: (out) => void dealing.run(() => props.onDealOut(out)),
  };
  if (props.isMobile) return <MobileBar {...props} {...parts} />;

  return (
    <div className={styles.desk}>
      <span className={styles.waiting}>
        {parts.status}
        <TurnClock secondsLeft={props.secondsLeft} />
      </span>
      <div className={styles.deskRight}>
        {parts.note && <span className={styles.helper}>{parts.note}</span>}
        {yourSeat !== null && (
          <SeatButton parts={parts}>
            {parts.isHome ? `Take back seat ${yourSeat}` : "Take seat now"}
          </SeatButton>
        )}
        {parts.choice && <ChoiceButton choice={parts.choice} parts={parts} />}
      </div>
    </div>
  );
}

interface BarParts {
  status: string;
  /** Where you stand, beside what you can do about it. */
  note: string | null;
  choice: DealChoice | null;
  /** The one seat that is yours to sit in: the one you were moved out of,
   * or the one you are due. */
  yourSeat: number | null;
  /** It is the seat you were moved out of. */
  isHome: boolean;
  busyTaking: boolean;
  /** Sit down in ``yourSeat``. */
  take: () => void;
  busyChoice: boolean;
  choose: (out: boolean) => void;
}

function SeatButton({
  parts,
  small,
  children,
}: {
  parts: BarParts;
  small?: boolean;
  children: React.ReactNode;
}) {
  const busy = parts.busyTaking;
  // Sitting down early, when the next hand is yours anyway, is the quiet
  // option.
  const quiet = !parts.isHome;
  return (
    <button
      className={`${ds.btn} ${small ? ds.btnSm : ""} ${quiet ? ds.btnGhost : ds.btnAccent} ${busy ? ds.btnBusy : ""}`}
      onClick={parts.take}
      disabled={busy}
      aria-busy={busy}
    >
      {children}
    </button>
  );
}

function ChoiceButton({
  choice,
  parts,
  small,
}: {
  choice: DealChoice;
  parts: BarParts;
  small?: boolean;
}) {
  return (
    <button
      className={`${ds.btn} ${small ? ds.btnSm : ""} ${choice.out ? ds.btnGhost : ds.btnAccent} ${parts.busyChoice ? ds.btnBusy : ""}`}
      onClick={() => parts.choose(choice.out)}
      disabled={parts.busyChoice}
      aria-busy={parts.busyChoice}
    >
      {choice.label}
    </button>
  );
}

/** The phone's bar: one line under the table, with at most one thing to
 * do. Just watch, for someone who could also sit down now, is in the table
 * menu. */
function MobileBar(props: SpectatorBarProps & BarParts) {
  const { choice, yourSeat } = props;
  let action: React.ReactNode = null;
  if (yourSeat !== null) {
    action = (
      <SeatButton parts={props} small>
        {props.isHome ? "Take back seat" : "Sit now"}
      </SeatButton>
    );
  } else if (choice) {
    action = <ChoiceButton choice={choice} parts={props} small />;
  }
  return (
    <div className={styles.mob}>
      {props.lastTrick && (
        <span className={styles.lastTrick}>{props.lastTrick}</span>
      )}
      <div className={styles.mobStatus}>
        <span className={styles.mobStatusText}>{props.status}</span>
        <TurnClock secondsLeft={props.secondsLeft} />
      </div>
      {props.note && <span className={styles.mobNote}>{props.note}</span>}
      {action}
    </div>
  );
}
