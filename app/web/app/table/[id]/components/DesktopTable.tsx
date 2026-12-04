import React from "react";
import type { TableParts } from "./MobileTable";
import styles from "../page.module.css";

interface DesktopTableProps extends TableParts {
  connected: boolean;
  /** Scores and chat. */
  rail: React.ReactNode;
}

/** The table on a desktop: play on the left, scores and chat on the right. */
export default function DesktopTable(props: DesktopTableProps) {
  return (
    <div className={styles.root}>
      {props.header}
      <div className={styles.deskMain}>
        <div className={styles.deskPlay}>
          <span
            className={`${styles.connDot} ${props.connected ? styles.connOk : styles.connBad}`}
            role="status"
            aria-label={props.connected ? "Connected" : "Disconnected"}
          />
          {props.stage}
          {/* Between hands the result on the table says what the status
              line said of the hand in play. */}
          {props.betweenHands ? (
            <div className={styles.deskHandOver}>{props.handOver}</div>
          ) : (
            <>
              {props.status}
              {/* The stage is fixed-height and the hand fills the rest of
                  the column: a spacer does it for someone watching, keeping
                  their bar at the bottom. */}
              {props.hand ?? (
                <div className={styles.spectatorSpacer} aria-hidden="true" />
              )}
            </>
          )}
          {props.spectatorBar}
        </div>
        {props.rail}
      </div>
      {props.overlays}
    </div>
  );
}
