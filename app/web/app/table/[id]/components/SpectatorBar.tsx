import React, { useState } from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { TableView } from "../../../../lib/types";
import { formatClock } from "../lib/tableSelectors";
import { isAiSeat, isTakeableSeat, nameForSeat } from "../utils/seatMath";
import styles from "./SpectatorBar.module.css";
import { GAME_SEATS } from "../../../../lib/seats";
import { placeAtSeat, placeOf, type PlaceView } from "../../../../lib/places";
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
 * stands (on a phone, one button opening a sheet of them, the bar being
 * a single line there). A player the turn clock moved out is offered only their own seat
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
  const queuedText = (seat: number) =>
    `You take over from ${nameForSeat(seat, props.table)} next hand`;
  // What is yours sits beside your one choice, on the right; the left
  // is the table's: who it waits on, with their turn clock. Kept apart,
  // the clock is not read as counting down to your own next hand.
  const noteText =
    queuedSeat !== undefined ? queuedText(queuedSeat) : (sitting?.note ?? null);
  const note = noteText && <span className={styles.helper}>{noteText}</span>;
  const status =
    props.waitingNote ??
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
      <MobileBar
        {...props}
        status={status}
        // Between hands the next deal seats a newcomer: whose seat it is
        // matters less than that one is coming.
        note={
          queuedSeat !== undefined && props.waitingNote !== undefined
            ? "You're in next hand"
            : noteText
        }
        // Seats to choose between open a sheet; your own seat, held or
        // earmarked, is one tap.
        ownSeat={homeSeat ?? queuedSeats[0]}
        isHome={homeSeat !== undefined}
        freeSeats={
          homeSeat === undefined && queuedSeat === undefined ? aiSeats : []
        }
        // Just watch, for a newcomer, is in the table menu.
        dealChoice={queuedSeat === undefined ? dealChoice : null}
        dealing={dealing}
        taking={taking}
        pressed={pressed}
        onPress={setPressed}
      />
    );
  }

  return (
    <div className={styles.desk}>
      <span className={styles.waiting}>
        {status}
        <TurnClock secondsLeft={props.secondsLeft} />
      </span>
      <div className={styles.deskRight}>
        {note}
        {seatButtons.length || note || dealButton ? (
          seatButtons
        ) : (
          <span className={styles.helper}>No seats to take over this hand</span>
        )}
        {dealButton}
      </div>
    </div>
  );
}

type Busy = ReturnType<typeof useBusy>;

interface MobileBarProps extends SpectatorBarProps {
  status: string;
  /** What is yours this hand or the next, beside the action. */
  note: string | null;
  /** Your own seat to sit back down in now, if the AI holds one. */
  ownSeat: number | undefined;
  /** It is the seat the turn clock moved you out of. */
  isHome: boolean;
  /** AI seats anyone may take. */
  freeSeats: number[];
  dealChoice: { label: string; out: boolean } | null;
  dealing: Busy;
  taking: Busy;
  pressed: number | null;
  onPress: (seat: number) => void;
}

/** The phone's bar: one line under the table, what is happening on the
 * left (cut short before it crowds the rest) and on the right what is
 * yours, with at most one thing to do. Choosing among free seats happens in a sheet. */
function MobileBar(props: MobileBarProps) {
  const [choosing, setChoosing] = useState(false);
  const { taking, dealing, dealChoice, ownSeat, freeSeats } = props;
  const take = (seat: number) => {
    props.onPress(seat);
    void taking.run(() => props.onTakeSeat(seat), { hold: true });
  };
  let action: React.ReactNode = null;
  if (ownSeat !== undefined) {
    action = (
      <button
        className={`${ds.btn} ${ds.btnSm} ${props.isHome ? ds.btnAccent : ds.btnGhost} ${taking.busy ? ds.btnBusy : ""}`}
        onClick={() => take(ownSeat)}
        disabled={taking.busy}
        aria-busy={taking.busy}
      >
        {props.isHome ? "Take back seat" : "Sit now"}
      </button>
    );
  } else if (freeSeats.length) {
    action = (
      <button
        className={`${ds.btn} ${ds.btnSm} ${ds.btnAccent}`}
        onClick={() => setChoosing(true)}
        aria-haspopup="dialog"
      >
        Take a seat
      </button>
    );
  } else if (dealChoice) {
    action = (
      <button
        className={`${ds.btn} ${ds.btnSm} ${dealChoice.out ? ds.btnGhost : ds.btnAccent} ${dealing.busy ? ds.btnBusy : ""}`}
        onClick={() => void dealing.run(() => props.onDealOut(dealChoice.out))}
        disabled={dealing.busy}
        aria-busy={dealing.busy}
      >
        {dealChoice.label}
      </button>
    );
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
      {choosing && freeSeats.length > 0 && (
        <BottomSheet label="Take a seat" onClose={() => setChoosing(false)}>
          <div className={sheet.head}>
            <span className={sheet.title}>Take a seat</span>
            <span className={styles.sheetSub}>
              You take over the AI&rsquo;s hand where it stands.
            </span>
          </div>
          {freeSeats.map((seat) => {
            const place = placeAtSeat(props.table, seat);
            const name = nameForSeat(seat, props.table);
            const busy = taking.busy && seat === props.pressed;
            return (
              <div key={seat} className={sheet.row}>
                <SeatAvatar
                  name={name}
                  isAI
                  account={place?.account ?? null}
                  size={30}
                />
                <span className={`${sheet.grow} ${styles.sheetWho}`}>
                  <span className={ds.nameClamp}>{name}</span>
                  <span className={ds.overline}>Seat {seat}</span>
                </span>
                <button
                  className={`${ds.btn} ${ds.btnAccent} ${busy ? ds.btnBusy : ""}`}
                  onClick={() => take(seat)}
                  disabled={taking.busy}
                  aria-busy={busy}
                  aria-label={`Sit in seat ${seat}, ${name}`}
                >
                  Sit
                </button>
              </div>
            );
          })}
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

/** Why your own place is out of this hand, and the one choice to offer. */
function sittingOut(own: PlaceView): {
  note: string;
  choice: { label: string; out: boolean };
} {
  if (own.state === "joining") {
    return {
      note: "You're in next hand",
      choice: { label: "Just watch", out: true },
    };
  }
  if (own.dealtOutNext) {
    return {
      note: own.state === "ai_playing" ? "The AI plays your seat" : "Dealt out",
      choice: { label: "Deal me back in", out: false },
    };
  }
  if (own.state === "watching" || own.state === "ai_playing") {
    return {
      note: "Back in next hand",
      choice: { label: "Stay out", out: true },
    };
  }
  return {
    note:
      own.state === "dealing"
        ? "You're dealing · sitting out"
        : "Sitting out this hand",
    choice: { label: "Deal me out", out: true },
  };
}
