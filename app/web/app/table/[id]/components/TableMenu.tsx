import React, { useState } from "react";
import { ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { TurnChime } from "../../../../lib/hooks/useTurnChime";
import type {
  CloseControls,
  DealOutControls,
  LeaveControls,
} from "./TableHeader";
import BottomSheet, { SheetIcon } from "../../../components/BottomSheet";
import styles from "../../../components/BottomSheet.module.css";
import type { DealInfo } from "../lib/tableSelectors";
import { listNames } from "../../../../lib/places";
import { TableSizePicker } from "../../../components/Segmented";

interface TableMenuProps {
  roomName: string;
  rulesBadge: string | null;
  stakeBadge: string | null;
  onShowScores: () => void;
  /** The your-turn chime at this table. */
  chime: TurnChime;
  leave: LeaveControls;
  /** Host only. */
  close: CloseControls | null;
  /** Only while you play. */
  dealOut: DealOutControls | null;
  /** For a newcomer due a seat at the next deal: give the wait up. */
  justWatch: (() => void) | null;
  /** Who deals this hand, who sits it out, and who deals next. */
  deal: DealInfo | null;
  /** Host only: how many may sit at the table. */
  tableSize: {
    size: number;
    /** The places taken. */
    min: number;
    onChange: (size: number) => void;
  } | null;
  onClose: () => void;
}

const ICONS = {
  scores: "M4 16V9M10 16V4M16 16v-5",
  leave: "M8 4H4v12h4M12 6l4 4-4 4M16 10H8",
  close: "M7.5 7.5l5 5M12.5 7.5l-5 5",
  dealOut: "M6.5 3.5h7v13h-7z",
  watch:
    "M2.5 10s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5-7.5-5-7.5-5zM10 8a2 2 0 1 0 0 4 2 2 0 0 0 0-4z",
  size: "M4 6h12M4 10h12M4 14h12M7 4v4M13 8v4M9 12v4",
  chime:
    "M5.5 14.5h9l-1.2-2V9a3.3 3.3 0 0 0-6.6 0v3.5zM8.6 16.5a1.5 1.5 0 0 0 2.8 0",
};

/** Mobile table menu: a bottom sheet holding what the action bar and the
 * header's Leave used to: Scores, Leave, and the host's Close table, each
 * of which can wait for the hand to end. */
export default function TableMenu({
  roomName,
  rulesBadge,
  stakeBadge,
  onShowScores,
  chime,
  leave,
  close,
  dealOut,
  justWatch,
  deal,
  tableSize,
  onClose,
}: TableMenuProps) {
  const [open, setOpen] = useState<"leave" | "close" | "size" | null>(null);
  const closing = useBusy();

  let leaveRows: React.ReactNode;
  if (leave.canLeaveAfterHand && leave.leavingAfterHand) {
    leaveRows = (
      <div className={styles.row}>
        <SheetIcon d={ICONS.leave} />
        <span className={styles.armed}>Leaving after this hand</span>
        <button
          type="button"
          className={styles.inline}
          onClick={() => leave.onLeaveAfterHand(false)}
        >
          Undo
        </button>
      </div>
    );
  } else if (open === "leave") {
    leaveRows = (
      <>
        <button
          type="button"
          className={styles.row}
          onClick={() => {
            setOpen(null);
            leave.onLeaveAfterHand(true);
          }}
        >
          <SheetIcon d={ICONS.leave} />
          <span className={styles.grow}>Leave after this hand</span>
        </button>
        <button
          type="button"
          className={`${styles.row} ${styles.danger} ${styles.sub}`}
          onClick={leave.onLeave}
        >
          <span className={styles.grow}>Leave now</span>
          <span className={styles.note}>the AI plays your hand</span>
        </button>
      </>
    );
  } else {
    leaveRows = (
      <button
        type="button"
        className={styles.row}
        onClick={
          leave.canLeaveAfterHand ? () => setOpen("leave") : leave.onLeave
        }
      >
        <SheetIcon d={ICONS.leave} />
        <span className={styles.grow}>Leave table</span>
      </button>
    );
  }

  let dealOutRow: React.ReactNode = null;
  if (dealOut) {
    const { dealtOutNext, lastIn, onDealOut } = dealOut;
    dealOutRow = dealtOutNext ? (
      <div className={styles.row}>
        <SheetIcon d={ICONS.dealOut} />
        <span className={styles.armed}>Sitting out next hand</span>
        <button
          type="button"
          className={styles.inline}
          onClick={() => onDealOut(false)}
        >
          Undo
        </button>
      </div>
    ) : (
      <button
        type="button"
        className={styles.row}
        onClick={() => onDealOut(true)}
        disabled={lastIn}
      >
        <SheetIcon d={ICONS.dealOut} />
        <span className={styles.grow}>Deal me out</span>
        <span className={styles.note}>
          {lastIn ? "someone has to stay in" : "from the next hand"}
        </span>
      </button>
    );
  }

  let closeRows: React.ReactNode = null;
  if (close?.closingAfterHand) {
    closeRows = (
      <div className={`${styles.row} ${styles.danger}`}>
        <SheetIcon d={ICONS.close} ring />
        <span className={styles.armed}>Table ends after this hand</span>
        <button
          type="button"
          className={styles.inline}
          onClick={() => close.onCloseAfterHand(false)}
        >
          Undo
        </button>
      </div>
    );
  } else if (close && open === "close") {
    closeRows = (
      <>
        {close.handInPlay && (
          <button
            type="button"
            className={`${styles.row} ${styles.danger}`}
            onClick={() => {
              setOpen(null);
              close.onCloseAfterHand(true);
            }}
          >
            <SheetIcon d={ICONS.close} ring />
            <span className={styles.grow}>End after this hand</span>
          </button>
        )}
        <button
          type="button"
          className={`${styles.row} ${styles.danger} ${close.handInPlay ? styles.sub : ""} ${closing.busy ? ds.btnBusy : ""}`}
          onClick={() => closing.run(close.onCloseTable, { hold: true })}
          disabled={closing.busy}
          aria-busy={closing.busy}
        >
          {!close.handInPlay && <SheetIcon d={ICONS.close} ring />}
          <span className={styles.grow}>
            {close.handInPlay ? "Close now" : "Confirm close"}
          </span>
        </button>
      </>
    );
  } else if (close) {
    closeRows = (
      <button
        type="button"
        className={`${styles.row} ${styles.danger}`}
        onClick={() => setOpen("close")}
      >
        <SheetIcon d={ICONS.close} ring />
        <span className={styles.grow}>Close table</span>
        <span className={styles.note}>for everyone</span>
      </button>
    );
  }

  return (
    <BottomSheet label="Table menu" onClose={onClose}>
      <div className={styles.head}>
        <div className={styles.titleRow}>
          <span className={styles.title}>{roomName}</span>
          {stakeBadge && (
            <span className={`${ds.badge} ${ds.badgeAccent}`}>
              {stakeBadge}
            </span>
          )}
        </div>
        {rulesBadge && (
          <span className={`${ds.badge} ${ds.badgeQuiet} ${styles.rules}`}>
            {rulesBadge}
          </span>
        )}
      </div>
      {deal && (
        <div className={styles.info}>
          <div>
            <b>{deal.dealer}</b> deals.
            {deal.sittingOut.length > 0 &&
              ` Sitting out: ${listNames(deal.sittingOut)}.`}
          </div>
          <div>
            Next to deal: <b>{deal.nextDealer}</b>
          </div>
        </div>
      )}
      <button
        type="button"
        className={styles.row}
        onClick={() => {
          onClose();
          onShowScores();
        }}
      >
        <SheetIcon d={ICONS.scores} />
        <span className={styles.grow}>Scores</span>
      </button>
      <button
        type="button"
        className={styles.row}
        onClick={chime.toggle}
        aria-pressed={chime.on}
      >
        <SheetIcon d={ICONS.chime} />
        <span className={styles.grow}>Chime on your turn</span>
        <span className={styles.note} aria-hidden="true">
          {chime.on ? "on" : "off"}
        </span>
      </button>
      {dealOutRow}
      {justWatch && (
        <button
          type="button"
          className={styles.row}
          onClick={() => {
            onClose();
            justWatch();
          }}
        >
          <SheetIcon d={ICONS.watch} />
          <span className={styles.grow}>Just watch</span>
          <span className={styles.note}>no seat next hand</span>
        </button>
      )}
      {tableSize && (
        <>
          <button
            type="button"
            className={styles.row}
            onClick={() => setOpen(open === "size" ? null : "size")}
            aria-expanded={open === "size"}
          >
            <SheetIcon d={ICONS.size} />
            <span className={styles.grow}>Table size</span>
            <span className={styles.note}>{tableSize.size}</span>
          </button>
          {open === "size" && (
            <div className={styles.info}>
              <TableSizePicker
                size={tableSize.size}
                min={Math.max(5, tableSize.min)}
                onChange={tableSize.onChange}
              />
            </div>
          )}
        </>
      )}
      <div className={styles.rule} />
      {leaveRows}
      {closeRows}
      <button
        type="button"
        className={`${styles.row} ${styles.cancel}`}
        onClick={onClose}
      >
        <span className={styles.grow}>Back to the table</span>
      </button>
    </BottomSheet>
  );
}
