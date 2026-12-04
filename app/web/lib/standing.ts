// How you stand at the table, in words: what the server works out
// (ViewerStanding), said the same way wherever it is shown.
import type { ViewerStanding } from "./types";

/** Sitting out, or coming back in, from the next deal on. */
export interface DealChoice {
  label: string;
  out: boolean;
}

/** What the next deal does with you. */
function nextHand(you: ViewerStanding): string {
  if (you.placeHeldFor)
    return `In next hand unless ${you.placeHeldFor} is back`;
  switch (you.next) {
    case "playing":
      return "You’re in next hand";
    case "dealing":
      return "You deal next, sitting out";
    case "sitting_out":
      return "You sit out next hand";
    default:
      return you.now === "waiting" ? "In line for a seat" : "Dealt out";
  }
}

/** While you aren't playing: where that leaves you, beside your one choice
 * about the hands to come. Between hands, the hand just played no longer
 * matters: it is about the next. */
export function offTheTable(
  you: ViewerStanding,
  betweenHands: boolean,
): { note: string | null; choice: DealChoice | null } {
  const out = (label: string) =>
    you.sitOut === "allowed" ? { label, out: true } : null;
  switch (you.now) {
    case "watching":
      return { note: null, choice: { label: "Deal me in", out: false } };
    case "waiting":
      return {
        note: nextHand(you),
        choice: { label: "Just watch", out: true },
      };
    case "dealing":
    case "sitting_out":
      if (you.dealtOutNext) break;
      if (betweenHands) {
        return { note: nextHand(you), choice: out("Deal me out") };
      }
      return {
        note:
          you.now === "dealing"
            ? "You’re dealing · sitting out"
            : "Sitting out this hand",
        choice: out("Deal me out"),
      };
    default:
      if (!you.dealtOutNext) {
        return { note: nextHand(you), choice: out("Stay out") };
      }
  }
  return {
    note: you.aiPlays && !betweenHands ? "The AI plays your seat" : "Dealt out",
    choice: { label: "Deal me back in", out: false },
  };
}

/** For someone who just played: worth saying between hands only when the
 * next one leaves them out. */
export function sittingOutNext(you: ViewerStanding): string | null {
  return you.now === "playing" && you.next !== "playing" ? nextHand(you) : null;
}
