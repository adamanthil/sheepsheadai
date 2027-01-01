import React, { useState } from "react";
import { Wordmark, MiniCardMark, ds } from "../../../../lib/ds";
import { useBusy } from "../../../../lib/hooks/useBusy";
import type { TurnChime } from "../../../../lib/hooks/useTurnChime";
import styles from "./TableHeader.module.css";

/** Leaving the table: mid-hand, Leave first asks when. */
export interface LeaveControls {
  /** Seated with a hand in play: Leave offers to wait for the hand's end. */
  canLeaveAfterHand: boolean;
  leavingAfterHand: boolean;
  onLeave: () => void;
  onLeaveAfterHand: (on: boolean) => void;
}

/** Deal me out: while you play, sit out from the next deal on, keeping
 * your place. Out of the hand, the spectator bar has it instead. */
export interface DealOutControls {
  /** You sit out from the next deal on. */
  dealtOutNext: boolean;
  /** Nobody else is dealt in, so you may not sit out. */
  lastIn: boolean;
  onDealOut: (on: boolean) => void;
}

/** The host's Close table: mid-hand, it can wait for the hand's end. */
export interface CloseControls {
  /** A hand is being played, so the table can close once it ends. */
  handInPlay: boolean;
  closingAfterHand: boolean;
  onCloseAfterHand: (on: boolean) => void;
  /** Resolves false when the server refused; on success the table's close
   * takes everyone off the page. */
  onCloseTable: () => Promise<boolean>;
}

interface TableHeaderProps {
  roomName: string;
  rulesBadge: string | null;
  stakeBadge: string | null;
  handNumber: number;
  isMobile: boolean;
  leave: LeaveControls;
  /** Host only. */
  close: CloseControls | null;
  /** Only while you play. */
  dealOut: DealOutControls | null;
  onShowScores: () => void;
  onShowQuickReference: () => void;
  /** The your-turn chime. Desktop only. */
  chime: TurnChime;
  /** Mobile: chat and the menu live behind header buttons. */
  onShowChat: () => void;
  chatUnread: boolean;
  onShowMenu: () => void;
}

/** A serif "i" cut out of a grey disc. Drawn, not typed: a text "i" sits
 * off-centre by however the font sets its glyph. */
function InfoGlyph() {
  return (
    <svg viewBox="0 0 20 20" className={styles.info} aria-hidden="true">
      <circle className={styles.infoDisc} cx="10" cy="10" r="8.25" />
      <circle className={styles.infoDot} cx="10" cy="6.2" r="1.1" />
      <path d="M8.6 9h1.4v5M8.3 14h3.4" />
    </svg>
  );
}

function InfoButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      className={styles.iconBtn}
      onClick={onClick}
      aria-label="Quick reference: card power and points"
      title="Quick reference"
    >
      <InfoGlyph />
    </button>
  );
}

/** A bell, struck through and dimmed while the chime is off. */
function ChimeGlyph({ on }: { on: boolean }) {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path
        d="M5.5 13h9l-1.2-2V7.5a3.3 3.3 0 0 0-6.6 0V11zM8.6 15a1.5 1.5 0 0 0 2.8 0"
        opacity={on ? 1 : 0.45}
      />
      {!on && <path d="M3.75 3.75l12.5 12.5" />}
    </svg>
  );
}

function ChimeButton({ chime }: { chime: TurnChime }) {
  return (
    <button
      type="button"
      className={styles.iconBtn}
      onClick={chime.toggle}
      aria-pressed={chime.on}
      aria-label="Chime on your turn"
      title={chime.on ? "Chime on your turn: on" : "Chime on your turn: off"}
    >
      <ChimeGlyph on={chime.on} />
    </button>
  );
}

export default function TableHeader(props: TableHeaderProps) {
  if (props.isMobile) return <MobileHeader {...props} />;
  return <DesktopHeader {...props} />;
}

function MobileHeader({
  roomName,
  handNumber,
  leave,
  close,
  dealOut,
  onShowQuickReference,
  onShowChat,
  chatUnread,
  onShowMenu,
}: TableHeaderProps) {
  // Something set to happen when the hand ends is flagged on the menu.
  const armed =
    leave.leavingAfterHand ||
    !!close?.closingAfterHand ||
    !!dealOut?.dealtOutNext;
  return (
    <div className={styles.mob}>
      <div className={styles.mobLeft}>
        <MiniCardMark h={20} />
        <div className={styles.mobRoom}>{roomName}</div>
        <div className={styles.mobMeta}>H{handNumber}</div>
      </div>
      <div className={styles.mobRight}>
        <InfoButton onClick={onShowQuickReference} />
        <button
          type="button"
          className={`${styles.iconBtn} ${chatUnread ? styles.unread : ""}`}
          onClick={onShowChat}
          aria-label={chatUnread ? "Chat, new messages" : "Chat"}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M3.5 4.5h13v9h-7l-4 3v-3h-2z" />
          </svg>
        </button>
        <button
          type="button"
          className={`${styles.iconBtn} ${armed ? styles.dot : ""}`}
          onClick={onShowMenu}
          aria-label="Table menu"
          aria-haspopup="dialog"
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M3.5 6h13M3.5 10h13M3.5 14h13" />
          </svg>
        </button>
      </div>
    </div>
  );
}

function DesktopHeader({
  roomName,
  rulesBadge,
  stakeBadge,
  handNumber,
  leave,
  close,
  dealOut,
  onShowScores,
  onShowQuickReference,
  chime,
}: TableHeaderProps) {
  return (
    <header className={styles.desk}>
      <div className={styles.deskLeft}>
        <Wordmark size="sm" />
        <div className={styles.sep} />
        <div className={styles.room}>{roomName}</div>
        {rulesBadge && (
          <span className={`${ds.badge} ${ds.badgeQuiet}`}>{rulesBadge}</span>
        )}
        {stakeBadge && (
          <span className={`${ds.badge} ${ds.badgeAccent} ${styles.stake}`}>
            {stakeBadge}
          </span>
        )}
      </div>
      <div className={styles.deskRight}>
        <div className={styles.stat}>
          <span className={ds.overline}>Hand</span>
          <span className={styles.statNum}>{handNumber}</span>
        </div>
        <div className={styles.links}>
          <ChimeButton chime={chime} />
          <InfoButton onClick={onShowQuickReference} />
          <button type="button" className={styles.link} onClick={onShowScores}>
            Scores
          </button>
          {dealOut && <DesktopDealOut dealOut={dealOut} />}
          {close && <DesktopClose close={close} />}
          <DesktopLeave leave={leave} />
        </div>
      </div>
    </header>
  );
}

// Mid-hand, Leave first asks when: now forfeits the hand to the AI, after
// the hand waits for it to end. Once asked for, the wait can be undone.
function DesktopLeave({ leave }: { leave: LeaveControls }) {
  const [choosing, setChoosing] = useState(false);
  if (leave.canLeaveAfterHand && leave.leavingAfterHand) {
    return (
      <span className={styles.choiceRow}>
        <span className={styles.armed}>Leaving after this hand</span>
        <button
          type="button"
          className={styles.link}
          onClick={() => leave.onLeaveAfterHand(false)}
        >
          Undo
        </button>
      </span>
    );
  }
  if (leave.canLeaveAfterHand && choosing) {
    return (
      <span className={styles.choiceRow}>
        <button
          type="button"
          className={styles.link}
          onClick={() => {
            setChoosing(false);
            leave.onLeaveAfterHand(true);
          }}
        >
          After this hand
        </button>
        <button
          type="button"
          className={`${styles.link} ${styles.danger}`}
          onClick={leave.onLeave}
        >
          Leave now
        </button>
        <button
          type="button"
          className={styles.link}
          onClick={() => setChoosing(false)}
        >
          Cancel
        </button>
      </span>
    );
  }
  return (
    <button
      type="button"
      className={`${styles.link} ${styles.danger}`}
      onClick={
        leave.canLeaveAfterHand ? () => setChoosing(true) : leave.onLeave
      }
    >
      Leave
    </button>
  );
}

// Once asked for, sitting out can be undone until the next deal.
function DesktopDealOut({ dealOut }: { dealOut: DealOutControls }) {
  if (dealOut.dealtOutNext) {
    return (
      <span className={styles.choiceRow}>
        <span className={styles.armed}>Sitting out next hand</span>
        <button
          type="button"
          className={styles.link}
          onClick={() => dealOut.onDealOut(false)}
        >
          Undo
        </button>
      </span>
    );
  }
  return (
    <button
      type="button"
      className={styles.link}
      onClick={() => dealOut.onDealOut(true)}
      disabled={dealOut.lastIn}
      title={dealOut.lastIn ? "Someone has to stay in" : undefined}
    >
      Deal me out
    </button>
  );
}

function DesktopClose({ close }: { close: CloseControls }) {
  const [confirming, setConfirming] = useState(false);
  const closing = useBusy();
  if (close.closingAfterHand) {
    return (
      <span className={styles.choiceRow}>
        <span className={styles.armed}>Table ends after this hand</span>
        <button
          type="button"
          className={styles.link}
          onClick={() => close.onCloseAfterHand(false)}
        >
          Undo
        </button>
      </span>
    );
  }
  if (confirming) {
    return (
      <span className={styles.choiceRow}>
        {close.handInPlay && (
          <button
            type="button"
            className={styles.link}
            onClick={() => {
              setConfirming(false);
              close.onCloseAfterHand(true);
            }}
          >
            End after this hand
          </button>
        )}
        <button
          type="button"
          className={`${styles.link} ${styles.danger} ${closing.busy ? ds.btnBusy : ""}`}
          onClick={() => closing.run(close.onCloseTable, { hold: true })}
          disabled={closing.busy}
          aria-busy={closing.busy}
        >
          {close.handInPlay ? "Close now" : "Confirm close"}
        </button>
        <button
          type="button"
          className={styles.link}
          onClick={() => setConfirming(false)}
        >
          Cancel
        </button>
      </span>
    );
  }
  return (
    <button
      type="button"
      className={`${styles.link} ${styles.danger}`}
      onClick={() => setConfirming(true)}
    >
      Close table
    </button>
  );
}
