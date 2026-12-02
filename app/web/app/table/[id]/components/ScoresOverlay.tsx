import React from "react";
import type { FinalState, TableView } from "../../../../lib/types";
import { ds } from "../../../../lib/ds";
import HandSummary, { SeatGrid } from "./HandSummary";
import { scoreBlocks, type ScoreCell } from "../lib/tableSelectors";
import styles from "./ScoresOverlay.module.css";

interface ScoresOverlayProps {
  onClose: () => void;
  table: TableView;
  title?: string;
  /** Replace the Close button, for a card the player can't dismiss. */
  actions?: React.ReactNode;
  /** The hand just finished, summarized above the totals: the table has
   * ended, so the game-over banner that would show it never appears. */
  lastHand?: FinalState;
}

// A hand someone sat out, or wasn't at the table for, reads muted; one
// the AI played for them reads muted and in italics. Totals stay legible.
const CELL_CLASS: Record<ScoreCell["kind"], string> = {
  played: "",
  ai: `${styles.muted} ${styles.byAi}`,
  out: styles.muted,
  absent: styles.muted,
};

function cellTitle(kind: ScoreCell["kind"], delta: number): string {
  const signed = delta > 0 ? `+${delta}` : String(delta);
  if (kind === "out") return "Sat this hand out";
  if (kind === "absent") return "Not at the table";
  return `${kind === "ai" ? "AI played this hand. " : ""}This hand: ${signed}`;
}

export default function ScoresOverlay({
  onClose,
  table,
  title = "Running totals",
  actions,
  lastHand,
}: ScoresOverlayProps) {
  const blocks = scoreBlocks(table);
  const bodyRef = React.useRef<HTMLDivElement>(null);

  // Open on the latest hand: a long game's newest totals sit at the bottom.
  // A departure card leads with the last hand's summary, so it stays at the
  // top. Layout effect, so the first paint is already scrolled.
  React.useLayoutEffect(() => {
    const body = bodyRef.current;
    if (body && !lastHand) body.scrollTop = body.scrollHeight;
    // Only on open; later hands don't yank the view.
  }, []);

  return (
    <div className={styles.scoresOverlay}>
      <div className={styles.scoresBox}>
        <div className={styles.scoresHeader}>
          <div>
            <strong>{title}</strong>
          </div>
          <div className={`${styles.mlAuto} ${styles.actions}`}>
            {actions ?? (
              <button
                className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
                onClick={onClose}
              >
                Close
              </button>
            )}
          </div>
        </div>
        <div ref={bodyRef} className={styles.scoresBody}>
          {lastHand && (
            <div className={styles.lastHand}>
              <div className={styles.lastHandLabel}>
                {lastHand.mode === "leaster"
                  ? "Last hand · Leaster"
                  : "Last hand"}
              </div>
              <HandSummary final={lastHand} table={table} />
              {lastHand.mode === "leaster" && (
                <SeatGrid
                  table={table}
                  values={lastHand.points_taken}
                  label="Points taken"
                />
              )}
            </div>
          )}
          <div>
            {/* One block per set of players: each restarts its running
                totals from 0 under its own names. */}
            <table className={styles.scoresTable}>
              {blocks.map((block, b) => (
                <tbody key={b} className={styles.block}>
                  <tr className={styles.headRow}>
                    <th scope="col" className={styles.thLeft}>
                      Hand
                    </th>
                    {block.columns.map((c) => (
                      <th key={c.id} scope="col" className={styles.thRight}>
                        {/* Above the name, not beside it: the column
                            stays as narrow as the name. */}
                        {c.ai && (
                          <span className={styles.aiTag} aria-hidden="true">
                            AI
                          </span>
                        )}
                        <span
                          className={styles.thName}
                          title={c.ai ? `${c.name} (AI)` : c.name}
                        >
                          {c.name}
                          {c.ai && <span className={styles.srOnly}> (AI)</span>}
                        </span>
                      </th>
                    ))}
                  </tr>
                  {block.rows.map((r, idx) => (
                    <tr
                      key={r.hand}
                      className={[
                        r.set && styles.set,
                        b === blocks.length - 1 &&
                          idx === block.rows.length - 1 &&
                          styles.latest,
                      ]
                        .filter(Boolean)
                        .join(" ")}
                    >
                      <td className={styles.tdHand}>
                        {r.hand}
                        {r.multiplier > 1 && (
                          <span
                            className={styles.handStake}
                            title={`Doubler — scored at ${r.multiplier}x`}
                          >
                            {r.multiplier}×
                          </span>
                        )}
                      </td>
                      {r.cells.map(({ delta, total, kind }, i) => (
                        <td
                          key={i}
                          className={`${styles.tdRight} ${CELL_CLASS[kind]}`}
                          title={cellTitle(kind, delta)}
                        >
                          {kind === "absent" ? "-" : total}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              ))}
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
