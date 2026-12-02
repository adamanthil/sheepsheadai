import React from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import type { TableView } from "../../../../lib/types";
import { handsInCurrentBlock } from "../lib/tableSelectors";
import { placeName, type PlaceView } from "../../../../lib/places";

interface ScoreboardProps {
  table: TableView;
  /** Your own place's owner id: your client id. */
  clientId: string;
  compact?: boolean;
  /** Extra controls on a place's row (the host's Remove), or null. */
  placeControls?: (place: PlaceView) => React.ReactNode;
  /** Under the rows: who deals next, the host's table size. */
  footer?: React.ReactNode;
}

/** Where a place stands this hand, as a label under its name; red for
 * what is about to change. Plain dealt-in places carry none. */
export function placeLabel(place: PlaceView): { text: string; red: boolean } {
  const seated = place.seat != null && place.state !== "ai_playing";
  if (seated && place.dealtOutNext) return { text: "Out next hand", red: true };
  if (!seated && !place.dealtOutNext && place.ownerId) {
    if (place.state === "watching" || place.state === "ai_playing")
      return { text: "Back next hand", red: true };
  }
  switch (place.state) {
    case "dealing":
      return { text: "Dealing", red: true };
    case "sitting_out":
      return { text: "Sitting out", red: false };
    case "watching":
      return { text: "Watching", red: false };
    case "ai_playing":
      return { text: "AI playing", red: false };
    case "joining":
      return { text: "Joins next hand", red: true };
    default:
      return { text: "", red: false };
  }
}

/** Running totals of everyone at the table, in deal order: the order
 * stays put as the deal goes round. A name out of this hand is muted;
 * its total is not. */
export default function Scoreboard({
  table,
  clientId,
  compact,
  placeControls,
  footer,
}: ScoreboardProps) {
  // Running scores restart when a new player is dealt in.
  const handCount = handsInCurrentBlock(table);

  const rows = table.places
    .filter((p) => p.state !== "left")
    .map((p) => ({
      place: p,
      key: p.place,
      name: placeName(p),
      pts: p.total,
      // An AI place, or the AI playing a seat for its player.
      isAI: p.ownerId == null,
      account: p.account ?? null,
      you: !!clientId && p.ownerId === clientId,
      out: p.seat == null || p.state === "ai_playing",
      label: placeLabel(p),
    }));

  return (
    <div>
      <div
        className={ds.overline}
        style={{ marginBottom: 10, fontSize: compact ? 9 : 11 }}
      >
        Running Scores
        {handCount ? ` · ${handCount} hand${handCount === 1 ? "" : "s"}` : ""}
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {rows.map((r) => (
          <div
            key={r.key}
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: 6,
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                minWidth: 0,
              }}
            >
              <span style={{ opacity: r.out ? 0.55 : 1, display: "flex" }}>
                <SeatAvatar
                  name={r.name}
                  isAI={r.isAI}
                  account={r.account}
                  tone={r.you ? "you" : "default"}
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
                    fontSize: compact ? 16 : 16,
                    color: r.out
                      ? "var(--muted)"
                      : r.you
                        ? "var(--ink)"
                        : "var(--ink-soft)",
                    fontWeight: r.you ? 500 : 400,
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
                      color: "var(--muted)",
                      ["--name-clamp" as string]: compact ? "12ch" : "14ch",
                    }}
                  >
                    @{r.account}
                  </div>
                )}
                {r.label.text && (
                  <div
                    className={ds.overline}
                    style={{
                      fontSize: 9,
                      color: r.label.red ? "var(--accent-2)" : "var(--muted)",
                    }}
                  >
                    {r.label.text}
                  </div>
                )}
              </div>
              {r.you && (
                <span className={ds.badge} style={{ fontSize: 9 }}>
                  You
                </span>
              )}
            </div>
            {placeControls?.(r.place)}
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontVariantNumeric: "tabular-nums",
                fontSize: 16,
                fontWeight: 500,
                color:
                  r.pts > 0
                    ? "var(--accent)"
                    : r.pts < 0
                      ? "var(--accent-2)"
                      : "var(--muted)",
              }}
            >
              {r.pts > 0 ? "+" : ""}
              {r.pts}
            </div>
          </div>
        ))}
      </div>
      {footer}
    </div>
  );
}
