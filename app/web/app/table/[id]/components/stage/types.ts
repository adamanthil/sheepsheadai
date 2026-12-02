import React from "react";
import type {
  TablePhase,
  SeatRole,
  InterludeMode,
  YourRole,
} from "../../lib/phase";
import type { FinalState } from "../../../../../lib/types";
import type { AnimTrick } from "../../hooks/useTrickAnimation";
import type { StagedActions } from "../../hooks/useStagedActions";

export interface SeatView {
  absSeat: number;
  rel: number;
  name: string;
  isAI: boolean;
  /** Verified account username, shown as the avatar's seal. */
  account: string | null;
  role: SeatRole;
  you: boolean;
  /** The player asked to leave once this hand ends. */
  leaving: boolean;
  /** Dealt this hand (see DEALER_SEAT). */
  dealer: boolean;
  /** Typing a chat message right now. */
  typing: boolean;
  /** The AI plays this seat for a player sitting out or away: their name. */
  standingInFor: string | null;
}

export interface CallOption {
  actionId: number;
  label: string; // raw action label, e.g. "CALL AC" / "ALONE"
  code: string | null; // card to draw (the called card, or JD); null for ALONE
  display: string; // human label
}

export interface StageProps {
  seats: SeatView[];
  yourSeat: number;
  phase: TablePhase;
  yourMode: InterludeMode;
  trickIndex: number;
  totalTricks: number;
  displayCards: string[]; // current_trick, or last_trick when showing prev
  winnerSeat: number | null;
  showPrev: boolean;
  /** The player opened the last trick, as opposed to it being held on the
   * table after it was taken. */
  lastTrickOpen: boolean;
  /** A trick has been played, so the last one can be shown. */
  hasLastTrick: boolean;
  onTogglePrev: () => void;
  /** A finger went down on (true) or lifted from (false) the table, which
   * holds a taken trick there until it lifts. */
  onHoldTable: (held: boolean) => void;
  callOptions: CallOption[];
  selectedCall: string | null;
  onAction: (actionId: number) => void;
  // Bury/under staging state + handlers, consumed by CenterContent.
  staging: StagedActions;
  calledCardDisplay: string | null;
  // Your own role from private info (e.g. you hold the called card) — shown on
  // your seat plate. Ring seats use the public per-seat role instead.
  yourRole: YourRole;
  // Pick-phase decision: action ids for the centered Pick (the blind) / Pass
  // buttons, or null when it isn't your decision (the blind then shows as
  // context only, not as a button).
  pickActionId?: number | null;
  passActionId?: number | null;
  isMobile: boolean;
  // Desktop card/size multiplier (1 = base, >1 on large desktops). Ignored on
  // mobile, which has its own fixed compact sizing.
  uiScale?: number;
  trickBoxRef: React.RefObject<HTMLDivElement | null>;
  animTrick: AnimTrick | null;
  callout: string | null;
  /** The hand just finished, while its result is on the table between
   * hands: each seat shows its points and score, the center the outcome. */
  result: FinalState | null;
}
