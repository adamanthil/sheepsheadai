import { useMemo } from "react";
import type { TableStateMsg } from "../../../../lib/types";
import { getYourRole, interludeMode } from "../lib/phase";
import {
  computeActionIdByString,
  computeIsYourTurn,
  computeValidActionStrings,
} from "../lib/tableSelectors";
import { usePlayCard } from "./usePlayCard";
import { useStagedActions } from "./useStagedActions";

const TOTAL_TRICKS = 6;

export type YourMoves = ReturnType<typeof useYourMoves>;

/** What you may do now, and doing it. */
export function useYourMoves({
  state,
  actionLookup,
  takeAction,
  trickOnShow,
}: {
  state: TableStateMsg;
  actionLookup: Record<string, string>;
  takeAction: (actionId: number) => Promise<boolean>;
  /** The trick just taken is still on the table. */
  trickOnShow: boolean;
}) {
  const { view } = state;
  const isYourTurn = computeIsYourTurn(state);
  const valid = useMemo(
    () => computeValidActionStrings(state, actionLookup),
    [state, actionLookup],
  );
  const actionIds = useMemo(
    () => computeActionIdByString(actionLookup),
    [actionLookup],
  );

  // Bury/under staging: card taps only stage a local selection (shown face-up
  // in the center, tappable to put back); nothing is sent to the server until
  // the player confirms. PLAY stays a direct send.
  const { staging, stagedCards, stageCard } = useStagedActions({
    serverBury: view.bury ?? [],
    validActionStrings: valid,
    actionIdByString: actionIds,
    takeAction,
  });

  // The last trick leaves one card and no choice. It waits until the
  // previous trick has been shown and collected, so the table can be read.
  const lastCard =
    isYourTurn &&
    !trickOnShow &&
    view.current_trick_index === TOTAL_TRICKS - 1 &&
    valid.size === 1
      ? [...valid].find((a) => a.startsWith("PLAY "))
      : undefined;
  const playCard = usePlayCard(
    takeAction,
    lastCard ? actionIds[lastCard] : undefined,
  );
  const onCardClick = (card: string) => {
    if (!isYourTurn || !card || stageCard(card)) return;
    const id = actionIds[`PLAY ${card}`];
    if (valid.has(`PLAY ${card}`) && id !== undefined) void playCard(id);
  };

  return {
    isYourTurn,
    valid,
    mode: interludeMode(valid),
    role: getYourRole(state),
    staging,
    stagedCards,
    onCardClick,
    takeAction,
    /** The id of an action you may take now, else null. */
    actionId: (label: string) => (valid.has(label) ? actionIds[label] : null),
  };
}
