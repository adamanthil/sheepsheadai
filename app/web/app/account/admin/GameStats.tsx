"use client";

import React, { useEffect, useId, useState } from "react";
import { accountErrorMessage, fetchGameStats } from "../../../lib/account";
import { signed } from "../../../lib/format";
import type { Tone } from "../../../lib/review";
import type {
  GameStats,
  GameStatsDay,
  GameStatsWindow,
} from "../../../lib/types";
import SectionHead from "../components/SectionHead";
import { niceTicks } from "../components/StatsCharts";
import { count } from "../components/statsFormat";
import accountStyles from "../account.module.css";
import styles from "./GameStats.module.css";

/* Hand-drawn like the account charts; no chart library. The account and
   guest colours are validated as a pair on the page surface (CVD ΔE 10.2
   protan, contrast ≥ 3:1 each), and the legend, tooltip and table name
   them too, so colour is never the only cue. */

// Minutes between refreshes while the page is open: the numbers move
// slowly, and the query reads a month of hands.
const REFRESH_MINUTES = 5;

const WINDOW_LABEL: Record<GameStatsWindow["key"], string> = {
  "24h": "Last 24 hours",
  "7d": "Last 7 days",
  "30d": "Last 30 days",
};

const DAY_SHORT = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
});
const DAY_LONG = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  month: "short",
  day: "numeric",
});
const TIME = new Intl.DateTimeFormat("en-US", {
  hour: "numeric",
  minute: "2-digit",
});

/** A "YYYY-MM-DD" calendar day as a local Date at midnight, so it formats
 * as the same day whatever the reader's zone. */
function calendarDay(day: string): Date {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d);
}

const percent = (part: number, whole: number) =>
  Math.round((part / whole) * 100);

/** "1 hand", "1,570 hands". */
const counted = (n: number, one: string, many: string) =>
  `${count(n)} ${n === 1 ? one : many}`;

/** The dashboard's top: the three windows side by side, then hands per
 * day over the month. */
export default function GameStatsSection() {
  const [stats, setStats] = useState<GameStats | null>(null);
  const [loaded, setLoaded] = useState<Date | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = () =>
      fetchGameStats().then(
        (data) => {
          setStats(data);
          setLoaded(new Date());
          setError(null);
        },
        (err) => setError(accountErrorMessage(err)),
      );
    void load();
    const timer = window.setInterval(load, REFRESH_MINUTES * 60 * 1000);
    return () => window.clearInterval(timer);
  }, []);

  if (!stats) {
    return (
      <p className={error ? accountStyles.error : accountStyles.note}>
        {error ?? "Loading…"}
      </p>
    );
  }

  return (
    <section aria-label="Games" className={styles.section}>
      {error && <p className={accountStyles.error}>{error}</p>}
      <SectionHead
        title="Games"
        aside={loaded ? `As of ${TIME.format(loaded)}` : undefined}
      />
      <Periods windows={stats.windows} />
      <h2 className={styles.chartHead}>Hands played per day</h2>
      <DailyChart days={stats.days} />
      <p className={accountStyles.footnote}>
        Finished hands with a person at the table; pass-outs aren’t counted.
        Days run midnight to midnight, {zoneName(stats.timezone)}. In the chart,
        a hand counts once for each person in it. A session is one player’s
        hands at one table.
      </p>
    </section>
  );
}

/** "Central Time" for "America/Chicago": the zone's generic name. */
function zoneName(zone: string): string {
  return (
    new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      timeZoneName: "longGeneric",
    })
      .formatToParts()
      .find((p) => p.type === "timeZoneName")?.value ?? zone
  );
}

/** Coloured only when the whole 95% range is on one side of zero. */
function scoreTone(score: GameStatsWindow["vs_ai"]): Tone {
  if (score.sph == null || score.sph_margin == null) return "plain";
  if (score.sph + score.sph_margin < 0) return "cost";
  if (score.sph - score.sph_margin > 0) return "gain";
  return "plain";
}

/* ---------------------------------------------------------------------- */
/* The three windows                                                       */
/* ---------------------------------------------------------------------- */

function Periods({ windows }: { windows: GameStatsWindow[] }) {
  const row = (
    label: string,
    legend: React.ReactNode,
    cell: (w: GameStatsWindow) => React.ReactNode,
  ) => (
    <div className={styles.metric} role="row">
      <div className={styles.metricHead} role="rowheader">
        <span>{label}</span>
        {legend}
      </div>
      {windows.map((w) => (
        <div key={w.key} className={styles.cell} role="cell">
          {cell(w)}
        </div>
      ))}
    </div>
  );

  return (
    <div role="table" aria-label="By period">
      <div className={styles.periodCols} role="row">
        <span role="columnheader" className={styles.srOnly}>
          Measure
        </span>
        {windows.map((w) => (
          <span key={w.key} role="columnheader">
            {WINDOW_LABEL[w.key]}
          </span>
        ))}
      </div>

      {row("Hands played", null, (w) => (
        <>
          <span className={styles.big}>{count(w.hands)}</span>
          <span className={styles.sub}>
            {counted(w.players, "person", "people")} ·{" "}
            {count(w.account_players)} with accounts
          </span>
        </>
      ))}

      {row("People per hand", null, (w) => (
        <>
          <span className={styles.big}>
            {w.people_per_hand == null ? "—" : w.people_per_hand.toFixed(2)}
          </span>
          <span className={styles.sub}>
            {w.max_people_per_hand == null
              ? "no hands"
              : `at most ${w.max_people_per_hand} in ${counted(w.max_people_hands, "hand", "hands")}`}
          </span>
        </>
      ))}

      {row("Score per hand vs the AI", null, (w) => (
        <>
          <span className={styles.big} data-tone={scoreTone(w.vs_ai)}>
            {w.vs_ai.sph == null ? "—" : signed(w.vs_ai.sph, 2)}
          </span>
          <span className={styles.sub}>
            {w.vs_ai.sph_margin != null
              ? `± ${w.vs_ai.sph_margin.toFixed(2)} · `
              : ""}
            {counted(w.vs_ai.hands, "hand", "hands")} alone with the AI
          </span>
          <span className={styles.sub}>
            With people:{" "}
            {w.with_people.sph == null ? "—" : signed(w.with_people.sph, 2)}{" "}
            over {counted(w.with_people.hands, "seat", "seats")}
          </span>
          <span className={styles.sub}>
            As if alone:{" "}
            {w.with_people_alone_equivalent.sph == null
              ? "—"
              : signed(w.with_people_alone_equivalent.sph, 2)}
            {w.with_people_alone_equivalent.sph_margin != null
              ? ` ± ${w.with_people_alone_equivalent.sph_margin.toFixed(2)}`
              : ""}{" "}
            over{" "}
            {counted(w.with_people_alone_equivalent.hands, "hand", "hands")}
          </span>
        </>
      ))}

      {row("Partner rule", <Legend a="Called ace" b="J♦" />, (w) => (
        <Split
          a={w.called_ace_hands}
          b={w.jd_hands}
          aLabel="Called ace"
          bLabel="J♦"
        />
      ))}

      {row("When all pass", <Legend a="Leasters" b="Doublers" />, (w) => (
        <>
          <Split
            a={w.leasters_hands}
            b={w.doublers_hands}
            aLabel="Leasters"
            bLabel="Doublers"
          />
          <span className={styles.sub}>
            {counted(w.leasters_played, "leaster", "leasters")} played ·{" "}
            {counted(w.doubled_hands, "doubled hand", "doubled hands")}
          </span>
        </>
      ))}

      {row("Hands per session", null, (w) => (
        <>
          <span className={styles.big}>
            {w.hands_per_session == null ? "—" : w.hands_per_session.toFixed(1)}
          </span>
          <span className={styles.sub}>
            {w.median_hands_per_session == null
              ? "no sessions"
              : `median ${w.median_hands_per_session.toFixed(1).replace(/\.0$/, "")} · ${counted(w.sessions, "session", "sessions")}`}
          </span>
        </>
      ))}
    </div>
  );
}

function Legend({ a, b }: { a: string; b: string }) {
  return (
    <span className={styles.splitLegend} aria-hidden="true">
      <span>
        <i className={styles.swatchA} />
        {a}
      </span>
      <span>
        <i className={styles.swatchB} />
        {b}
      </span>
    </span>
  );
}

/** Two shares of a whole as one bar, the first from the left, with both
 * percentages under it. */
function Split({
  a,
  b,
  aLabel,
  bLabel,
}: {
  a: number;
  b: number;
  aLabel: string;
  bLabel: string;
}) {
  const total = a + b;
  if (!total) return <span className={styles.sub}>no hands</span>;
  const pa = percent(a, total);
  const pb = percent(b, total);
  return (
    <div
      className={styles.split}
      role="img"
      aria-label={`${aLabel} ${pa}% (${a}), ${bLabel} ${pb}% (${b})`}
    >
      <div className={styles.splitBar}>
        {a > 0 && <div className={styles.splitA} style={{ flexGrow: a }} />}
        {b > 0 && <div className={styles.splitB} style={{ flexGrow: b }} />}
      </div>
      <div className={styles.splitValues}>
        <span>
          <strong>{pa}%</strong>{" "}
          <span className={styles.splitCount}>{count(a)}</span>
        </span>
        <span>
          <span className={styles.splitCount}>{count(b)}</span>{" "}
          <strong>{pb}%</strong>
        </span>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------------- */
/* Hands per day, stacked by accounts and guests                           */
/* ---------------------------------------------------------------------- */

function DailyChart({ days }: { days: GameStatsDay[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [showTable, setShowTable] = useState(false);
  const tableId = useId();
  const n = days.length;
  const max = Math.max(1, ...days.map((d) => d.account_seats + d.guest_seats));
  const ticks = niceTicks(0, max, 4);
  const top = ticks[ticks.length - 1];
  const y = (v: number) => (v / top) * 100;
  const total = days.reduce(
    (t, d) => ({
      accounts: t.accounts + d.account_seats,
      guests: t.guests + d.guest_seats,
    }),
    { accounts: 0, guests: 0 },
  );

  const key = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft") setHover(Math.max(0, (hover ?? n) - 1));
    else if (e.key === "ArrowRight")
      setHover(Math.min(n - 1, (hover ?? -1) + 1));
    else return;
    e.preventDefault();
  };
  const move = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const i = Math.floor(((e.clientX - box.left) / box.width) * n);
    setHover(Math.min(n - 1, Math.max(0, i)));
  };

  const at = hover != null ? days[hover] : null;

  return (
    <figure className={styles.daily}>
      <div className={styles.dailyLegend}>
        <span>
          <i className={styles.swatchAccount} />
          With an account <strong>{count(total.accounts)}</strong>
        </span>
        <span>
          <i className={styles.swatchGuest} />
          Guests <strong>{count(total.guests)}</strong>
        </span>
        <button
          type="button"
          className={styles.tableToggle}
          aria-expanded={showTable}
          aria-controls={tableId}
          onClick={() => setShowTable((s) => !s)}
        >
          {showTable ? "Hide table" : "Show as table"}
        </button>
      </div>

      <div className={styles.dailyFrame}>
        <div className={styles.dailyTicks} aria-hidden="true">
          {ticks.map((t) => (
            <span key={t} style={{ bottom: `${y(t)}%` }}>
              {count(t)}
            </span>
          ))}
        </div>
        <div className={styles.dailyPlot}>
          {ticks.map((t) => (
            <div
              key={t}
              className={t === 0 ? styles.baseline : styles.gridline}
              style={{ bottom: `${y(t)}%` }}
            />
          ))}
          <div className={styles.bars}>
            {days.map((d, i) => (
              <div
                key={d.day}
                className={styles.bar}
                data-dim={(hover != null && hover !== i) || undefined}
              >
                {d.account_seats > 0 && (
                  <div
                    className={styles.segAccount}
                    style={{ height: `${y(d.account_seats)}%` }}
                  />
                )}
                {d.guest_seats > 0 && (
                  <div
                    className={styles.segGuest}
                    style={{ height: `${y(d.guest_seats)}%` }}
                  />
                )}
              </div>
            ))}
          </div>
          {at && hover != null && (
            <div
              className={styles.tip}
              data-side={hover > n * 0.62 ? "left" : "right"}
              style={{
                left: `${((hover + 0.5) / n) * 100}%`,
                bottom: `${Math.min(y(at.account_seats + at.guest_seats), 72)}%`,
              }}
            >
              <strong>{DAY_LONG.format(calendarDay(at.day))}</strong>
              <span>
                <i className={styles.swatchAccount} />
                With an account {count(at.account_seats)}
              </span>
              <span>
                <i className={styles.swatchGuest} />
                Guests {count(at.guest_seats)}
              </span>
              <span className={styles.tipNote}>
                {counted(at.hands, "hand", "hands")}
                {hover === n - 1 ? " so far today" : ""}
              </span>
            </div>
          )}
          <div
            className={styles.hit}
            tabIndex={0}
            role="img"
            aria-label={`Hands played per day over the last ${n} days: ${count(total.accounts)} by people with accounts, ${count(total.guests)} by guests. Use the arrow keys to step through days.`}
            onPointerMove={move}
            // A tap shows the day under it; on touch the pointer "leaves"
            // as the finger lifts, so the tip stays until a tap elsewhere
            // blurs the chart.
            onPointerDown={move}
            onPointerLeave={(e) => {
              if (e.pointerType !== "touch") setHover(null);
            }}
            onBlur={() => setHover(null)}
            onKeyDown={key}
          />
        </div>
        <div className={styles.dailyAxis} aria-hidden="true">
          {days.map((d, i) =>
            (n - 1 - i) % 7 === 0 ? (
              <span key={d.day} style={{ left: `${((i + 0.5) / n) * 100}%` }}>
                {i === n - 1 ? "Today" : DAY_SHORT.format(calendarDay(d.day))}
              </span>
            ) : null,
          )}
        </div>
      </div>

      {showTable && (
        <table id={tableId} className={styles.dailyTable}>
          <thead>
            <tr>
              <th scope="col">Day</th>
              <th scope="col">With an account</th>
              <th scope="col">Guests</th>
              <th scope="col">Hands</th>
            </tr>
          </thead>
          <tbody>
            {[...days].reverse().map((d) => (
              <tr key={d.day}>
                <th scope="row">{DAY_LONG.format(calendarDay(d.day))}</th>
                <td>{count(d.account_seats)}</td>
                <td>{count(d.guest_seats)}</td>
                <td>{count(d.hands)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </figure>
  );
}
