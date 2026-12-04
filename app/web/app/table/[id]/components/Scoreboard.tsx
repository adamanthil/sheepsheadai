import React from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import type { TableView } from "../../../../lib/types";
import { handsInCurrentBlock } from "../lib/tableSelectors";
import { livePlaces, type PlaceView } from "../../../../lib/places";
import styles from "./Scoreboard.module.css";

export type RowControls = (clientId: string, name: string) => React.ReactNode;

interface ScoreboardProps {
  table: TableView;
  /** Your own place's owner id: your client id. */
  clientId: string;
  compact?: boolean;
  /** Extra controls on a player's row (the host's Remove), or null. */
  rowControls?: RowControls;
  /** Under the rows: who deals next, the host's table size. */
  footer?: React.ReactNode;
}

/** Where a place stands this hand, as a label beside its total; red for
 * what is about to change. Plain dealt-in places carry none, the dealer
 * among them: only past five, where the dealer sits the hand out, does
 * dealing set a place apart. What someone has asked for from the next
 * deal on is not said here: the row says how the hand stands now. */
export function placeLabel(place: PlaceView): Label | null {
  switch (place.state) {
    case "dealing":
      return place.seat == null ? { text: "Dealing", red: true } : null;
    case "sitting_out":
      return { text: "Sitting out" };
    case "dealt_out":
      return { text: "Dealt out" };
    case "ai_playing":
      return { text: "AI playing" };
    default:
      return null;
  }
}

interface Label {
  text: string;
  red?: boolean;
}

interface Row {
  key: string;
  clientId: string | null;
  name: string;
  account: string | null;
  isAI: boolean;
  /** Not playing this hand. */
  out: boolean;
  label: Label | null;
  /** Null for someone with no place yet. */
  total: number | null;
}

function scoreRows(table: TableView): Row[] {
  // A place held for someone who is away, and not in this hand, isn't shown.
  const shown = livePlaces(table).filter((p) => p.state !== "away");
  const places = shown.map((p) => ({
    key: `place ${p.place}`,
    clientId: p.ownerId ?? null,
    name: p.name,
    account: p.account ?? null,
    isAI: p.ownerId == null,
    out: p.seat == null || p.state === "ai_playing",
    label: placeLabel(p),
    total: p.total,
  }));
  const waiting = table.waiting.map((w) => ({
    key: w.clientId,
    clientId: w.clientId,
    name: w.name,
    account: w.account ?? null,
    isAI: false,
    out: true,
    label: w.placeDue ? { text: "Joining", red: true } : { text: "In line" },
    total: null,
  }));
  return [...places, ...waiting];
}

/** Running totals of everyone at the table, in deal order: the order
 * stays put as the deal goes round. Those waiting for a place follow,
 * then, in a line, those only watching. A name out of this hand is muted;
 * its total is not. */
export default function Scoreboard({
  table,
  clientId,
  compact,
  rowControls,
  footer,
}: ScoreboardProps) {
  // Running scores restart when a new player is dealt in.
  const handCount = handsInCurrentBlock(table);

  const rows = scoreRows(table);

  return (
    <div>
      <div
        className={ds.overline}
        style={{ marginBottom: 10, fontSize: compact ? 9 : 11 }}
      >
        Running Scores
        {handCount ? ` · ${handCount} hand${handCount === 1 ? "" : "s"}` : ""}
      </div>
      <div className={styles.rows}>
        {rows.map((r) => {
          const you = !!clientId && r.clientId === clientId;
          return (
            <div key={r.key} className={styles.row}>
              <div className={styles.who}>
                <span style={{ opacity: r.out ? 0.55 : 1, display: "flex" }}>
                  <SeatAvatar
                    name={r.name}
                    isAI={r.isAI}
                    account={r.account}
                    tone={you ? "you" : "default"}
                    size={compact ? 24 : 26}
                  />
                </span>
                <div
                  style={{
                    minWidth: 0,
                    display: "flex",
                    flexDirection: "column",
                  }}
                >
                  <div
                    className={ds.nameClamp}
                    title={r.name}
                    style={{
                      fontFamily: "var(--font-display)",
                      fontSize: 16,
                      lineHeight: "18px",
                      color: r.out
                        ? "var(--muted)"
                        : you
                          ? "var(--ink)"
                          : "var(--ink-soft)",
                      fontWeight: you ? 500 : 400,
                      ["--name-clamp" as string]: compact ? "12ch" : "14ch",
                    }}
                  >
                    {r.name}
                  </div>
                  {r.account && (
                    <div
                      className={ds.nameClamp}
                      style={{
                        fontFamily: "var(--font-ui)",
                        fontSize: 10,
                        lineHeight: "12px",
                        color: "var(--muted)",
                        ["--name-clamp" as string]: compact ? "12ch" : "14ch",
                      }}
                    >
                      @{r.account}
                    </div>
                  )}
                </div>
                {you && (
                  <span className={ds.badge} style={{ fontSize: 9 }}>
                    You
                  </span>
                )}
              </div>
              {r.label && (
                <span
                  className={`${ds.overline} ${styles.status}`}
                  style={{
                    color: r.label.red ? "var(--accent-2)" : "var(--muted)",
                  }}
                >
                  {r.label.text}
                </span>
              )}
              {r.clientId && rowControls?.(r.clientId, r.name)}
              <Total points={r.total} />
            </div>
          );
        })}
      </div>
      {table.watching.length > 0 && (
        <div className={styles.watching}>
          <span>Watching:</span>
          {table.watching.map((w, i) => (
            <React.Fragment key={w.clientId}>
              <span>
                {w.clientId === clientId ? "you" : w.name}
                {i < table.watching.length - 1 && ","}
              </span>
              {rowControls?.(w.clientId, w.name)}
            </React.Fragment>
          ))}
        </div>
      )}
      {footer}
    </div>
  );
}

function Total({ points }: { points: number | null }) {
  const tone =
    (points ?? 0) > 0
      ? "var(--accent)"
      : (points ?? 0) < 0
        ? "var(--accent-2)"
        : "var(--muted)";
  return (
    <div
      style={{
        fontFamily: "var(--font-mono)",
        fontVariantNumeric: "tabular-nums",
        fontSize: 16,
        fontWeight: 500,
        color: tone,
      }}
    >
      {(points ?? 0) > 0 ? "+" : ""}
      {points ?? "-"}
    </div>
  );
}
