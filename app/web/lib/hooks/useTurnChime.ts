import { useCallback, useEffect, useRef, useState } from "react";
import { playTurnChime, previewTurnChime, unlockTurnChime } from "../turnChime";
import { saveTurnChime, turnChimeSetting } from "../turnChimeSetting";

export interface TurnChime {
  on: boolean;
  toggle: () => void;
}

/** Whether the turn has just become yours. A page that loads during your
 * turn starts from ``was`` true, so it does not chime. */
export function turnStarted(was: boolean, now: boolean): boolean {
  return now && !was;
}

// A tap unlocks audio as it lifts, a mouse as it presses.
const UNLOCKING = ["pointerdown", "pointerup", "click", "keydown"] as const;

/** Plays the chime each time it becomes your turn, while it is on and
 * ``audible``: the phone layout has no control for it, so it stays silent
 * there. Turning it on plays it once, so the player hears that it works. */
export function useTurnChime(isYourTurn: boolean, audible: boolean): TurnChime {
  const [on, setOn] = useState(turnChimeSetting);
  const wasYourTurn = useRef(isYourTurn);

  useEffect(() => {
    if (!on || !audible) return;
    const unlock = () => void unlockTurnChime();
    for (const type of UNLOCKING) window.addEventListener(type, unlock);
    return () => {
      for (const type of UNLOCKING) window.removeEventListener(type, unlock);
    };
  }, [on, audible]);

  useEffect(() => {
    if (turnStarted(wasYourTurn.current, isYourTurn) && on && audible)
      playTurnChime();
    wasYourTurn.current = isYourTurn;
  }, [isYourTurn, on, audible]);

  const toggle = useCallback(() => {
    const next = !on;
    setOn(next);
    saveTurnChime(next);
    if (next) void previewTurnChime();
  }, [on]);

  return { on, toggle };
}
