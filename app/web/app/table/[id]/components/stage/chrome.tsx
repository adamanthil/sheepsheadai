import React from "react";
import { SeatAvatar, ds } from "../../../../../lib/ds";
import type { SeatRole } from "../../lib/phase";
import type { SeatView, StageProps } from "./types";
import styles from "../Stage.module.css";

/** Display name for the picker/partner roles; null for the rest. */
export function roleName(role: SeatRole): string | null {
  if (role === "PICKER") return "Picker";
  if (role === "PARTNER") return "Partner";
  return null;
}

export function roleBadge(role: SeatRole, small?: boolean, fontSize?: number) {
  const fs = small
    ? { fontSize: 8, padding: "1px 5px" }
    : fontSize != null
      ? { fontSize }
      : undefined;
  if (role === "PICKER")
    return (
      <span className={`${ds.badge} ${ds.badgeAccent}`} style={fs}>
        {roleName(role)}
      </span>
    );
  if (role === "PARTNER")
    return (
      <span className={`${ds.badge} ${ds.badgeGold}`} style={fs}>
        {roleName(role)}
      </span>
    );
  if (role === "PASS")
    return (
      <span className={`${ds.badge} ${ds.badgeQuiet}`} style={fs}>
        Pass
      </span>
    );
  if (role === "PENDING")
    return (
      <span
        className={`${ds.badge} ${ds.badgeQuiet}`}
        style={{ ...fs, animation: "ssPulse 1.4s ease-in-out infinite" }}
      >
        Deciding
      </span>
    );
  return null;
}

export function tone(role: SeatRole): "default" | "picker" | "partner" {
  return role === "PICKER"
    ? "picker"
    : role === "PARTNER"
      ? "partner"
      : "default";
}

// Compact name-plate that floats off a seat's played card toward the table rim,
// always reading on the outside of the ellipse: outer seats below their card,
// inner top seats out to the side. `compact` trims it for the tighter mobile
// ring (smaller avatar, no seat number).
export function RingChip({
  seat,
  plate,
  compact,
  badgeSide,
}: {
  seat: SeatView;
  plate: "above" | "below" | "left" | "right";
  compact?: boolean;
  // When set, the role badge floats to this side of the name block (absolutely
  // positioned) instead of stacking below it, so its presence never shifts the
  // name's vertical position. Used for the inner mobile seats.
  badgeSide?: "left" | "right";
}) {
  const plateClass =
    plate === "above"
      ? styles.chipAbove
      : plate === "left"
        ? styles.chipLeft
        : plate === "right"
          ? styles.chipRight
          : styles.chipBelow;
  const badge = roleBadge(seat.role, compact);
  const badgeSideClass = badgeSide
    ? badgeSide === "left"
      ? styles.chipBadgesLeft
      : styles.chipBadgesRight
    : "";
  return (
    <div
      className={`${styles.chip} ${plateClass} ${compact ? styles.chipCompact : ""}`}
    >
      <SeatAvatar
        name={seat.name}
        isAI={seat.isAI}
        standIn={seat.standIn}
        account={seat.account}
        dealer={seat.dealer}
        typing={seat.typing}
        tone={tone(seat.role)}
        size={compact ? 26 : 32}
      />
      <div className={styles.chipText}>
        <div
          className={`${styles.chipName} ${compact ? styles.chipNameSm : ""} ${seat.standIn ? styles.chipNameAway : ""}`}
          title={[
            seat.standIn ? `The AI plays for ${seat.name}` : seat.name,
            seat.leaving && "leaving after this hand",
          ]
            .filter(Boolean)
            .join(" · ")}
        >
          {seat.name}
        </div>
        {!compact && (
          <div className={ds.overline} style={{ fontSize: 9 }}>
            Seat {seat.absSeat}
            {seat.leaving && " · leaving"}
          </div>
        )}
      </div>
      {badge && (
        <div className={`${styles.chipBadges} ${badgeSideClass}`}>{badge}</div>
      )}
    </div>
  );
}

/** The last-trick button shows once a trick has been taken, and not while
 * a trick is being swept off the table. */
export function showLastTrick(
  props: Pick<StageProps, "hasLastTrick" | "phase" | "animTrick">,
): boolean {
  return (
    props.hasLastTrick &&
    (props.phase === "play" || props.phase === "done") &&
    !props.animTrick
  );
}

// Shows the trick just taken, in place of the one in play; again to go back.
// A faint arrow at the bottom left of the play area, for the players who
// want it: in the table's corner on desktop, with the label it has room for,
// and at the left end of the context line on mobile, where the bottom-left
// seat's name-plate can't reach it. While the last trick is open the arrow
// turns to point forward and the label names where a click goes, the
// current trick.
export function LastTrickButton({
  open,
  onToggle,
  withLabel,
}: {
  open: boolean;
  onToggle: () => void;
  withLabel?: boolean;
}) {
  const label = open ? "Current trick" : "Last trick";
  return (
    <button
      type="button"
      className={`${styles.lastTrick} ${withLabel ? styles.lastTrickWide : ""} ${open ? styles.lastTrickOn : ""}`}
      onClick={onToggle}
      aria-label={withLabel ? undefined : label}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path d="M6 3.5L2.5 7 6 10.5" />
        <path d="M2.5 7h7a3.5 3.5 0 0 1 0 7H8" />
      </svg>
      {withLabel && <span>{label}</span>}
    </button>
  );
}
