import React from "react";
import { ds } from "../../../../lib/ds";
import { ChatPanel, type ChatPanelProps } from "../../../components/chat";
import type { HeldChat } from "../hooks";
import DealNotice from "./DealNotice";
import styles from "../page.module.css";

export interface TableParts {
  header: React.ReactNode;
  stage: React.ReactNode;
  /** The line under the table: the hand's context and whose turn it is. */
  status: React.ReactNode;
  hand: React.ReactNode;
  /** Between hands: what to do next. */
  handOver: React.ReactNode;
  /** In the hand's place for someone watching. */
  spectatorBar: React.ReactNode;
  overlays: React.ReactNode;
  betweenHands: boolean;
}

interface MobileTableProps extends TableParts {
  watching: boolean;
  chat: ChatPanelProps;
  heldChat: HeldChat;
  /** The finished hand in one line, while the keyboard has the screen. */
  resultLine: string | null;
  dealNotice: string | null;
  handNumber: number;
  menu: React.ReactNode;
}

/** The table on a phone. Between hands the chat takes the hand's place,
 * open: the time between hands is when the table talks. */
export default function MobileTable(props: MobileTableProps) {
  const { chat, heldChat } = props;
  return (
    <div className={styles.root}>
      {props.header}
      {props.betweenHands || heldChat.held ? (
        <div className={`${styles.mobBody} ${styles.mobBetween}`}>
          <div
            className={`${styles.mobBetweenStage} ${props.watching ? styles.mobBetweenWatching : ""} ${heldChat.held ? styles.mobHeldStage : ""}`}
          >
            {props.stage}
          </div>
          {props.resultLine && (
            <div className={styles.mobResultLine}>{props.resultLine}</div>
          )}
          {/* No status line: the result on the table says what it said of
              the hand in play, and the phone needs the room. */}
          {props.handOver && (
            <div className={styles.mobHandOver}>{props.handOver}</div>
          )}
          {props.spectatorBar}
          {heldChat.held && (
            <div className={styles.mobHeld}>
              <span>The next hand is under way</span>
              <button
                type="button"
                className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
                // Keep the input's focus through the press: losing it
                // brings the table back and moves this button from under
                // the finger.
                onMouseDown={(e) => e.preventDefault()}
                onClick={heldChat.release}
              >
                Back to the table
              </button>
            </div>
          )}
          <div className={styles.mobChat} {...heldChat.focus}>
            <ChatPanel {...chat} />
          </div>
        </div>
      ) : (
        <div className={styles.mobBody}>
          {props.stage}
          <DealNotice text={props.dealNotice} dealKey={props.handNumber} />
          {props.status}
          {props.hand}
          {props.spectatorBar}
        </div>
      )}
      {props.menu}
      {props.overlays}
    </div>
  );
}
