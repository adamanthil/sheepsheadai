import { useCallback, useEffect, useRef } from "react";

/** Plays a card, one at a time. `onlyCard` is the action id of a card
 * there is no choice about -- the last trick's: it is played for the player
 * after a beat, exactly as if they had tapped it (it is their move, sent
 * from here, not an AI move). */
export function usePlayCard(
  takeAction: (actionId: number) => Promise<boolean>,
  onlyCard: number | undefined,
): (actionId: number) => Promise<void> {
  // A tap on the last card and the auto-play racing it would otherwise
  // both post, and the loser is refused as not_your_turn.
  const pending = useRef(false);
  const playCard = useCallback(
    async (actionId: number) => {
      if (pending.current) return;
      pending.current = true;
      try {
        await takeAction(actionId);
      } finally {
        pending.current = false;
      }
    },
    [takeAction],
  );
  useEffect(() => {
    if (onlyCard === undefined) return;
    const timer = setTimeout(() => void playCard(onlyCard), 400);
    return () => clearTimeout(timer);
  }, [onlyCard, playCard]);
  return playCard;
}
