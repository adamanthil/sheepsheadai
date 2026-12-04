import React from "react";
import { useRouter } from "next/navigation";
import { ds } from "../../../../lib/ds";
import type { FinalState, TableView } from "../../../../lib/types";
import type {
  ConnectionState,
  Departure,
} from "../../../../lib/hooks/useTableSocket";
import QuickReference from "../../../how-to-play/QuickReference";
import ScoresOverlay from "./ScoresOverlay";
import styles from "../page.module.css";

interface TableOverlaysProps {
  table: TableView;
  connectionState: ConnectionState;
  departure: Departure | null;
  /** The hand on the table, if it is over. */
  lastHand?: FinalState;
  showScores: boolean;
  onCloseScores: () => void;
  showQuickReference: boolean;
  onCloseQuickReference: () => void;
}

/** What covers the table, on any screen: trouble with the connection, the
 * final scores once you are off it, and the cards opened over it. */
export default function TableOverlays(props: TableOverlaysProps) {
  const { table, connectionState, departure } = props;
  const router = useRouter();
  const failed = connectionState === "failed";
  return (
    <>
      {!departure && (failed || connectionState === "reconnecting") && (
        <div
          role="alert"
          className={`${styles.connection} ${failed ? styles.connectionFailed : ""}`}
        >
          {failed
            ? "Connection rejected — rejoin from the lobby"
            : "Connection lost — reconnecting…"}
        </div>
      )}
      {departure && (
        <ScoresOverlay
          table={table}
          title={
            departure === "left"
              ? `You left after hand ${table.resultsHistory.length}`
              : "The host ended the table"
          }
          lastHand={props.lastHand}
          onClose={() => router.push("/")}
          actions={
            <>
              {departure === "left" && (
                <button
                  className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
                  onClick={() =>
                    router.push(`/?rejoin=${encodeURIComponent(table.id)}`)
                  }
                >
                  Rejoin
                </button>
              )}
              <button
                className={`${ds.btn} ${ds.btnSm}`}
                onClick={() => router.push("/")}
              >
                Lobby
              </button>
            </>
          }
        />
      )}
      {props.showScores && (
        <ScoresOverlay table={table} onClose={props.onCloseScores} />
      )}
      {props.showQuickReference && (
        <QuickReference onClose={props.onCloseQuickReference} />
      )}
    </>
  );
}
