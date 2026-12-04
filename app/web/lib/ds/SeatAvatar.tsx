import React from "react";
import AccountSeal from "./AccountSeal";
import { TypingBubble } from "./TypingDots";

export type SeatTone = "default" | "picker" | "partner" | "you";

interface SeatAvatarProps {
  name?: string;
  isAI?: boolean;
  /** The AI is playing for `name`, who is away: an outlined badge, where an
   * AI in its own seat has a solid one. */
  standIn?: boolean;
  /** Verified account username; draws the account seal in the AI badge's
   * corner (the two never coexist: an AI seat has no account). */
  account?: string | null;
  /** Draws the dealer button in the top-left corner, clear of the AI badge
   * and account seal. */
  dealer?: boolean;
  size?: number;
  tone?: SeatTone;
  /** Draws a typing bubble in the top-right corner. */
  typing?: boolean;
}

const TONES: Record<SeatTone, { bg: string; border: string; fg: string }> = {
  default: {
    bg: "var(--bg-page-deep)",
    border: "var(--rule-strong)",
    fg: "var(--ink)",
  },
  picker: {
    bg: "var(--accent)",
    border: "var(--accent)",
    fg: "var(--card-paper)",
  },
  partner: {
    bg: "var(--gold)",
    border: "var(--gold)",
    fg: "var(--card-paper)",
  },
  you: { bg: "var(--card-paper)", border: "var(--ink)", fg: "var(--ink)" },
};

/** Initial-in-a-disc avatar, toned by role, with an optional AI or
 * account corner badge and dealer button. */
export default function SeatAvatar({
  name,
  isAI,
  standIn,
  account,
  dealer,
  size = 44,
  tone = "default",
  typing,
}: SeatAvatarProps) {
  const initial = (name || "?").slice(0, 1).toUpperCase();
  const s = TONES[tone] ?? TONES.default;
  return (
    <div
      style={{
        width: size,
        height: size,
        borderRadius: "50%",
        background: s.bg,
        border: "1px solid " + s.border,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontFamily: "var(--font-display)",
        fontSize: size * 0.5,
        color: s.fg,
        position: "relative",
        flexShrink: 0,
      }}
    >
      {initial}
      {isAI && (
        <span
          style={{
            position: "absolute",
            bottom: -3,
            right: -4,
            fontFamily: "var(--font-ui)",
            fontSize: 9,
            fontWeight: 600,
            letterSpacing: "0.12em",
            background: standIn ? "var(--bg-page)" : "var(--ink)",
            color: standIn ? "var(--ink)" : "var(--bg-page)",
            boxShadow: standIn ? "inset 0 0 0 1px var(--ink)" : undefined,
            padding: "1px 4px",
            borderRadius: 2,
          }}
        >
          AI
        </span>
      )}
      {!isAI && account && <CornerSeal username={account} size={size} />}
      {dealer && <DealerButton size={size} />}
      {typing && <TypingBubble name={name} />}
    </div>
  );
}

/** Small grey "D" button marking the hand's dealer. Kept quieter than the
 * role badges: it is context for the pick decision, not a side in the hand. */
function DealerButton({ size }: { size: number }) {
  const d = Math.max(12, Math.round(size * 0.4));
  return (
    <span
      role="img"
      aria-label="Dealer"
      title="Dealer"
      style={{
        position: "absolute",
        top: -3,
        left: -4,
        width: d,
        height: d,
        boxSizing: "border-box",
        borderRadius: "50%",
        background: "var(--muted)",
        border: "1.5px solid var(--bg-page)",
        color: "var(--card-paper)",
        fontFamily: "var(--font-ui)",
        fontSize: Math.round(d * 0.6),
        fontWeight: 600,
        lineHeight: 1,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      D
    </span>
  );
}

/** The account seal on the avatar's corner, ringed in the page colour. */
function CornerSeal({ username, size }: { username: string; size: number }) {
  return (
    <AccountSeal
      username={username}
      size={Math.max(12, Math.round(size * 0.4))}
      style={{
        position: "absolute",
        bottom: -3,
        right: -4,
        border: "1.5px solid var(--bg-page)",
      }}
    />
  );
}
