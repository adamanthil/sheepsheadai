import React from "react";
import { SeatAvatar, ds } from "../../../../lib/ds";
import type { TableView } from "../../../../lib/types";
import { handsInCurrentBlock } from "../lib/tableSelectors";
import { GAME_SEATS } from "../../../../lib/seats";

interface ScoreboardProps {
  table: TableView;
  yourSeat: number | null;
  compact?: boolean;
  /** Extra controls on a seat's row (the host's Remove), or null. */
  seatControls?: (seat: number) => React.ReactNode;
}

/** Running totals per seat, sourced from table.runningBySeat. */
export default function Scoreboard({
  table,
  yourSeat,
  compact,
  seatControls,
}: ScoreboardProps) {
  const running = (table.runningBySeat || {}) as Record<string, number>;
  const seatIsAI = (table.seatIsAI || {}) as Record<string, boolean>;
  const seatAccount = (table.seatAccount || {}) as Record<
    string,
    string | null
  >;
  // Running scores restart when a new player is dealt in.
  const handCount = handsInCurrentBlock(table);

  const rows = GAME_SEATS.map((seat) => ({
    seat,
    name: table.seats?.[String(seat)] || `Seat ${seat}`,
    pts: running[String(seat)] ?? 0,
    isAI: !!seatIsAI[String(seat)],
    account: seatAccount[String(seat)] ?? null,
    you: seat === yourSeat,
    seated: !!table.seats?.[String(seat)],
  })).filter((r) => r.seated);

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
            key={r.seat}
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
              <SeatAvatar
                name={r.name}
                isAI={r.isAI}
                account={r.account}
                tone={r.you ? "you" : "default"}
                size={compact ? 24 : 26}
              />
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
                    color: r.you ? "var(--ink)" : "var(--ink-soft)",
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
              </div>
              {r.you && (
                <span className={ds.badge} style={{ fontSize: 9 }}>
                  You
                </span>
              )}
            </div>
            {seatControls?.(r.seat)}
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
    </div>
  );
}
