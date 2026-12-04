import { useState } from "react";

export interface HeldChat {
  /** The chat stays open past the deal. */
  held: boolean;
  /** Back to the table. */
  release: () => void;
  /** For the chat's container: whether someone is in it. */
  focus: { onFocus: () => void; onBlur: () => void };
}

/** On a phone, someone writing in the chat between hands who is not in the
 * next one keeps the chat when it is dealt, to finish the message; the
 * table is a tap away. Anyone dealt in goes to their hand. */
export function useHeldChat({
  betweenHands,
  mayHold,
  writing,
}: {
  betweenHands: boolean;
  /** A phone, with no hand to go to. */
  mayHold: boolean;
  /** There is an unsent message. */
  writing: boolean;
}): HeldChat {
  const [focused, setFocused] = useState(false);
  const [held, setHeld] = useState(false);
  const [wasBetween, setWasBetween] = useState(false);
  if (betweenHands !== wasBetween) {
    setWasBetween(betweenHands);
    setHeld(!betweenHands && mayHold && (focused || writing));
  }
  return {
    held: held && !betweenHands && mayHold,
    release: () => setHeld(false),
    focus: { onFocus: () => setFocused(true), onBlur: () => setFocused(false) },
  };
}
