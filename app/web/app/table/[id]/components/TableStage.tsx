import React, { useRef } from "react";
import type { FinalState, TableStateMsg } from "../../../../lib/types";
import { ownPlace } from "../../../../lib/places";
import type { UseTrickAnimationReturn, YourMoves } from "../hooks";
import { derivePhase, playStarted } from "../lib/phase";
import {
  buildCallOptions,
  buildSeats,
  computeDisplayCards,
  computeHasLastTrick,
  computeWinnerSeat,
} from "../lib/tableSelectors";
import Stage from "./Stage";

interface TableStageProps {
  state: TableStateMsg;
  clientId: string;
  moves: YourMoves;
  tricks: UseTrickAnimationReturn;
  actionLookup: Record<string, string>;
  /** Client ids of those typing, shown at their seats. */
  typing: string[];
  callout: string | null;
  /** The hand just finished, while its result is on the table. */
  result: FinalState | null;
  isMobile: boolean;
  uiScale: number;
}

/** The ring and what is on it, from the table's state. */
export default function TableStage({
  state,
  clientId,
  moves,
  tricks,
  actionLookup,
  typing,
  callout,
  result,
  isMobile,
  uiScale,
}: TableStageProps) {
  const { table, view, yourSeat } = state;
  const { showPrev, lastTrickOpen, setLastTrickOpen } = tricks;
  const trickBoxRef = useRef<HTMLDivElement>(null);
  // Out of the hand, you watch from your own seat while the AI plays it;
  // with no seat at the table, from seat 1's point of view.
  const viewSeat = yourSeat ?? ownPlace(table, clientId)?.seat ?? 1;
  return (
    <Stage
      seats={buildSeats(
        state,
        table,
        yourSeat,
        viewSeat,
        playStarted(state),
        typing,
      )}
      yourSeat={viewSeat}
      phase={derivePhase(state).phase}
      yourMode={moves.mode}
      trickIndex={view.current_trick_index}
      totalTricks={6}
      displayCards={computeDisplayCards(showPrev, view)}
      winnerSeat={computeWinnerSeat(showPrev, view)}
      showPrev={showPrev}
      lastTrickOpen={lastTrickOpen}
      hasLastTrick={computeHasLastTrick(view)}
      onTogglePrev={() => setLastTrickOpen(!lastTrickOpen)}
      onHoldTable={tricks.setCollectHeld}
      callOptions={buildCallOptions(state.valid_actions, actionLookup)}
      selectedCall={null}
      onAction={moves.takeAction}
      staging={moves.staging}
      calledCardDisplay={view.called_card_display}
      yourRole={moves.role}
      pickActionId={moves.actionId("PICK")}
      passActionId={moves.actionId("PASS")}
      isMobile={isMobile}
      uiScale={uiScale}
      trickBoxRef={trickBoxRef}
      animTrick={tricks.animTrick}
      callout={callout}
      result={showPrev ? null : result}
    />
  );
}
