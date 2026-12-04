import React, { useState } from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { TableView, ViewerStanding } from "../../../../lib/types";
import { offTheTable, type DealChoice } from "../../../../lib/standing";
import { formatClock } from "../lib/tableSelectors";
import { nameForSeat } from "../utils/seatMath";
import styles from "./SpectatorBar.module.css";
import BottomSheet from "../../../components/BottomSheet";
import sheet from "../../../components/BottomSheet.module.css";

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
 * where you stand, and what you can do about it -- take a seat the AI has,
 * take back your own, or sit out of the hands to come or back into them.
 * Kept apart, the clock is not read as counting down to your next hand. */
export default function SpectatorBar(props: SpectatorBarProps) {
  const { table, you, betweenHands } = props;
  // Held on success: the bar goes away when the seat's state arrives.
  const taking = useBusy();
  const dealing = useBusy();
  const [pressed, setPressed] = useState<number | null>(null);
  const { note, choice } = offTheTable(you, betweenHands);
  const parts: BarParts = {
    status: betweenHands
      ? (props.waitingNote ?? "")
      : props.actorName
        ? `Watching · waiting for ${props.actorName}…`
        : "Watching",
    // A seat of your own to go back to says enough.
    note: you.now === "away" && you.openSeats.length ? null : note,
    choice: you.now === "away" && you.openSeats.length ? null : choice,
    yourSeat:
      you.now !== "watching" && you.openSeats.length === 1
        ? you.openSeats[0]
        : null,
    isHome: you.now === "away",
    busySeat: taking.busy ? pressed : null,
    take: (seat) => {
      setPressed(seat);
      void taking.run(() => props.onTakeSeat(seat), { hold: true });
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
        {you.openSeats.map((seat) => (
          <SeatButton key={seat} seat={seat} parts={parts}>
            {parts.isHome
              ? `Take back seat ${seat}`
              : parts.yourSeat === seat
                ? "Take seat now"
                : `Take seat ${seat} · ${nameForSeat(seat, table)}`}
          </SeatButton>
        ))}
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
  busySeat: number | null;
  take: (seat: number) => void;
  busyChoice: boolean;
  choose: (out: boolean) => void;
}

function SeatButton({
  seat,
  parts,
  small,
  label,
  children,
}: {
  seat: number;
  parts: BarParts;
  small?: boolean;
  label?: string;
  children: React.ReactNode;
}) {
  const busy = parts.busySeat === seat;
  // Sitting down early, when the next hand is yours anyway, is the quiet
  // option.
  const quiet = parts.yourSeat === seat && !parts.isHome;
  return (
    <button
      className={`${ds.btn} ${small ? ds.btnSm : ""} ${quiet ? ds.btnGhost : ds.btnAccent} ${busy ? ds.btnBusy : ""}`}
      onClick={() => parts.take(seat)}
      disabled={parts.busySeat !== null}
      aria-busy={busy}
      aria-label={label}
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
 * do. Choosing among free seats happens in a sheet; Just watch, for someone
 * who could also sit down now, is in the table menu. */
function MobileBar(props: SpectatorBarProps & BarParts) {
  const { table, you, choice, yourSeat } = props;
  const [choosing, setChoosing] = useState(false);
  let action: React.ReactNode = null;
  if (yourSeat !== null) {
    action = (
      <SeatButton seat={yourSeat} parts={props} small>
        {props.isHome ? "Take back seat" : "Sit now"}
      </SeatButton>
    );
  } else if (you.openSeats.length) {
    action = (
      <button
        className={`${ds.btn} ${ds.btnSm} ${ds.btnAccent}`}
        onClick={() => setChoosing(true)}
        aria-haspopup="dialog"
      >
        Take a seat
      </button>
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
      {choosing && you.openSeats.length > 0 && (
        <BottomSheet label="Take a seat" onClose={() => setChoosing(false)}>
          <div className={sheet.head}>
            <span className={sheet.title}>Take a seat</span>
            <span className={styles.sheetSub}>
              You take over the AI&rsquo;s hand where it stands.
            </span>
          </div>
          {you.openSeats.map((seat) => {
            const name = nameForSeat(seat, table);
            return (
              <div key={seat} className={sheet.row}>
                <SeatAvatar name={name} isAI size={30} />
                <span className={`${sheet.grow} ${styles.sheetWho}`}>
                  <span className={ds.nameClamp}>{name}</span>
                  <span className={ds.overline}>Seat {seat}</span>
                </span>
                <SeatButton
                  seat={seat}
                  parts={props}
                  label={`Sit in seat ${seat}, ${name}`}
                >
                  Sit
                </SeatButton>
              </div>
            );
          })}
          {choice && !choice.out && (
            <div className={sheet.row}>
              <span className={sheet.grow}>Or wait for the next hand</span>
              <ChoiceButton
                choice={choice}
                parts={{
                  ...props,
                  choose: (out) => {
                    setChoosing(false);
                    props.choose(out);
                  },
                }}
              />
            </div>
          )}
          <div className={sheet.rule} />
          <button
            type="button"
            className={`${sheet.row} ${sheet.cancel}`}
            onClick={() => setChoosing(false)}
          >
            <span className={sheet.grow}>Back to the table</span>
          </button>
        </BottomSheet>
      )}
    </div>
  );
}
