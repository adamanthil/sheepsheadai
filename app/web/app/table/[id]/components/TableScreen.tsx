import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useCountdown } from "../../../../lib/hooks/useCountdown";
import { useTurnChime } from "../../../../lib/hooks/useTurnChime";
import { useChatUnread } from "../../../../lib/hooks/useChatUnread";
import { useIsMobile, useMediaQuery } from "../../../../lib/ds";
import { livePlaces, ownPlace } from "../../../../lib/places";
import { sittingOutNext } from "../../../../lib/standing";
import type { TableStateMsg } from "../../../../lib/types";
import { useChatPanel } from "../../../components/chat";
import { RemovePlayerButton } from "../../../components/RemovePlayerButton";
import {
  useAfterHandChoice,
  useHeldChat,
  useYourMoves,
  type UseTableSocketReturn,
  type UseTrickAnimationReturn,
} from "../hooks";
import { derivePhase } from "../lib/phase";
import {
  computeContext,
  computeHandNumber,
  computeHasLastTrick,
  computeIsYourTurn,
  computeKind,
  dealInfo,
  dealNoticeText,
  dealsAt,
  resultLine,
  rulesBadgeText,
  stakeBadgeText,
} from "../lib/tableSelectors";
import { nameForSeat } from "../utils/seatMath";
import DesktopTable from "./DesktopTable";
import HandOverBar, { waitingForDeal } from "./HandOverBar";
import MobileLogScreen from "./MobileLogScreen";
import MobileTable, { type TableParts } from "./MobileTable";
import PlayerHand from "./PlayerHand";
import RightRail from "./RightRail";
import ScoresFooter from "./ScoresFooter";
import SpectatorBar from "./SpectatorBar";
import TableHeader from "./TableHeader";
import TableMenu from "./TableMenu";
import TableOverlays from "./TableOverlays";
import TableStage from "./TableStage";
import TableStatus from "./TableStatus";
import { LastTrickButton, showLastTrick } from "./stage/chrome";
import styles from "../page.module.css";

// The turn line's word for what your turn asks of you.
const TURN_LABEL = {
  pick: "Your pick",
  bury: "Bury 2 cards",
  call: "Your call",
  under: "Choose the under",
  play: "Your play",
  setup: "Your move",
  done: "Your move",
} as const;

/** Scales the table and hand up on large desktops, so the play area fills
 * the extra space instead of leaving a big gap above the hand. Gated on
 * height too, so short, wide screens (where vertical room is the constraint)
 * stay at the base size. Matches the .deskStage height breakpoints in
 * Stage.module.css. */
function useUiScale(): number {
  const wide = useMediaQuery("(min-width: 1600px) and (min-height: 900px)");
  const xWide = useMediaQuery("(min-width: 1920px) and (min-height: 1024px)");
  return xWide ? 1.3 : wide ? 1.15 : 1;
}

interface TableScreenProps {
  state: TableStateMsg;
  socket: UseTableSocketReturn;
  clientId: string;
  tricks: UseTrickAnimationReturn;
  callout: string | null;
}

/** The table, from its state: works out the moment the hand is in and puts
 * together the parts MobileTable or DesktopTable lays out. */
export default function TableScreen({
  state,
  socket,
  clientId,
  tricks,
  callout,
}: TableScreenProps) {
  const { table, view, yourSeat, you, isHost, actorSeat } = state;
  const { departure } = socket;
  const { showPrev, lastTrickOpen, animTrick, setLastTrickOpen } = tricks;
  const router = useRouter();
  const isMobile = useIsMobile();
  const uiScale = useUiScale();
  const secondsLeft = useCountdown(socket.turnDeadline);
  const [showScores, setShowScores] = useState(false);
  const [showMobileLog, setShowMobileLog] = useState(false);
  const [showMenu, setShowMenu] = useState(false);
  const [showQuickReference, setShowQuickReference] = useState(false);

  // --- The moment the hand is in ---

  const { phase } = derivePhase(state);
  const handInPlay = table.status === "playing" && !view.is_done;
  const handNumber = computeHandNumber(table);
  // The last trick stays on show a while, then is collected.
  const trickOnShow = showPrev || animTrick !== null;
  // Between hands the result is on the table once the last trick has been
  // shown and collected; the player can still open the last trick, which
  // shows in the result's place without leaving the between-hands layout.
  const final = (view.is_done && view.final) || null;
  const resultShown =
    !!final && animTrick === null && (!showPrev || lastTrickOpen);
  const betweenHands = resultShown && !departure;

  const moves = useYourMoves({
    state,
    actionLookup: socket.actionLookup,
    takeAction: socket.takeAction,
    trickOnShow,
  });
  const chime = useTurnChime(
    !!socket.serverState && computeIsYourTurn(socket.serverState),
    !isMobile,
  );

  // --- Chat ---

  // Host-only Remove for another player, on their row in the scores and on
  // what they write in the chat.
  const removeControl = (target: string, name: string, compact = false) =>
    isHost && target !== clientId ? (
      <RemovePlayerButton
        name={name}
        onRemove={() => socket.kickPlayer(target)}
        compact={compact}
      />
    ) : null;
  const rowControls = (target: string, name: string) =>
    removeControl(target, name, true);
  const { panel, typistIds } = useChatPanel({
    tableId: table.id,
    clientId,
    messages: socket.chatMessages,
    typists: socket.typists,
    sendMessage: socket.sendChatMessage,
    sendTyping: socket.sendTyping,
    removeControl,
  });
  const heldChat = useHeldChat({
    betweenHands,
    mayHold: isMobile && yourSeat === null && !departure,
    writing: !!panel.draft?.trim(),
  });
  // Sending the message you stayed in the chat to finish takes you back to
  // the table.
  const chat = {
    ...panel,
    onSendMessage: (message: string) => {
      heldChat.release();
      panel.onSendMessage(message);
    },
  };
  // On a phone the chat is on screen between hands, so it is read there too.
  const chatDocked = isMobile && (resultShown || heldChat.held);
  const chatUnread = useChatUnread(
    panel.messages,
    clientId,
    showMobileLog || chatDocked,
  );

  // --- Your place at the table ---

  const [leavingAfterHand, setLeavingAfterHand] = useAfterHandChoice(
    !!ownPlace(table, clientId)?.leavingAfterHand,
    socket.setLeaveAfterHand,
  );
  const [closingAfterHand, setClosingAfterHand] = useAfterHandChoice(
    table.closingAfterHand,
    socket.setCloseAfterHand,
  );
  // Said out loud, so the AI takes the seat now rather than holding it for
  // a return; home either way, the server falling back to the hold if the
  // request doesn't land.
  const leaveNow = () =>
    void socket.leaveTable().finally(() => router.push("/"));
  const leave = {
    canLeaveAfterHand: handInPlay && yourSeat !== null && !departure,
    leavingAfterHand,
    onLeave: leaveNow,
    onLeaveAfterHand: setLeavingAfterHand,
  };
  const close = isHost
    ? {
        handInPlay,
        closingAfterHand,
        onCloseAfterHand: setClosingAfterHand,
        onCloseTable: socket.closeTable,
      }
    : null;
  const dealOut =
    yourSeat !== null && (you.sitOut || you.dealtOutNext)
      ? {
          dealtOutNext: you.dealtOutNext,
          lastIn: you.sitOut === "last_in",
          onDealOut: (on: boolean) => void socket.setDealOut(on),
        }
      : null;
  const deal = dealInfo(table);
  const tableSize = isHost
    ? {
        size: table.tableSize,
        min: livePlaces(table).length,
        onChange: (size: number) => void socket.setTableSize(size),
      }
    : null;

  // --- The parts ---

  const badges = {
    rulesBadge: rulesBadgeText(table.rules),
    stakeBadge: stakeBadgeText(table.scoreMultiplier),
  };
  const hasLastTrick = computeHasLastTrick(view);
  // A new deal has no last trick: close one left open at the end of the
  // hand before, so the new hand doesn't open on "Last trick".
  useEffect(() => {
    if (!hasLastTrick) setLastTrickOpen(false);
  }, [hasLastTrick, setLastTrickOpen]);
  // On mobile the last-trick button rides on the line under the table: the
  // status line in play, the hand-over bar between hands.
  const mobLastTrick = isMobile &&
    showLastTrick({ hasLastTrick, phase, animTrick }) && (
      <LastTrickButton
        open={lastTrickOpen}
        onToggle={() => setLastTrickOpen(!lastTrickOpen)}
      />
    );
  // Between hands, what to do next takes the hand's place; someone watching
  // has the SpectatorBar for that, unless it is theirs to deal.
  const watching = yourSeat === null;
  const hasHandOver = betweenHands && (!watching || isHost);

  const parts: TableParts = {
    betweenHands,
    header: (
      <TableHeader
        roomName={table.name}
        {...badges}
        handNumber={handNumber}
        isMobile={isMobile}
        leave={leave}
        close={close}
        dealOut={dealOut}
        onShowScores={() => setShowScores(true)}
        onShowQuickReference={() => setShowQuickReference(true)}
        chime={chime}
        onShowChat={() => setShowMobileLog(true)}
        chatUnread={chatUnread}
        onShowMenu={() => setShowMenu(true)}
      />
    ),
    stage: (
      <TableStage
        state={state}
        moves={moves}
        tricks={tricks}
        actionLookup={socket.actionLookup}
        // With the chat on screen on a phone, it says who is typing; the
        // seats don't repeat it.
        typing={chatDocked ? [] : typistIds}
        callout={callout}
        result={resultShown ? final : null}
        isMobile={isMobile}
        uiScale={uiScale}
      />
    ),
    status: (
      <TableStatus
        context={computeContext(state, phase, lastTrickOpen, trickOnShow)}
        clock={
          socket.turnDeadline !== null && socket.turnSeconds !== null
            ? {
                deadline: socket.turnDeadline,
                totalSeconds: socket.turnSeconds,
              }
            : null
        }
        secondsLeft={secondsLeft}
        isMobile={isMobile}
        lastTrick={mobLastTrick}
        turn={
          yourSeat === null
            ? null
            : {
                isYourTurn: moves.isYourTurn,
                yourLabel: TURN_LABEL[computeKind(phase, moves.mode)],
                actorName:
                  actorSeat && !moves.isYourTurn
                    ? nameForSeat(actorSeat, table)
                    : null,
                role: moves.role,
                isDealer: dealsAt(table, yourSeat),
              }
        }
      />
    ),
    hand: watching ? null : (
      <PlayerHand
        hand={view.hand}
        hasUnder={!!view.under_card}
        isYourTurn={moves.isYourTurn}
        validActionStrings={moves.valid}
        onCardClick={moves.onCardClick}
        stagedCards={moves.stagedCards}
        isMobile={isMobile}
        uiScale={uiScale}
      />
    ),
    handOver: hasHandOver && (
      <HandOverBar
        table={table}
        onNextHand={socket.nextHand}
        onShowScores={() => setShowScores(true)}
        isHost={isHost}
        onCloseTable={socket.closeTable}
        onLeave={leaveNow}
        lastTrick={mobLastTrick}
        note={sittingOutNext(you)}
        typing={isMobile ? [] : panel.typing}
      />
    ),
    spectatorBar: watching && (
      <SpectatorBar
        you={you}
        actorName={nameForSeat(actorSeat, table)}
        isMobile={isMobile}
        secondsLeft={secondsLeft}
        betweenHands={betweenHands}
        waitingNote={hasHandOver ? null : waitingForDeal(table)}
        onTakeSeat={socket.takeSeat}
        onDealOut={socket.setDealOut}
        lastTrick={betweenHands && !hasHandOver ? mobLastTrick : undefined}
      />
    ),
    overlays: (
      <TableOverlays
        table={table}
        connectionState={socket.connectionState}
        departure={departure}
        lastHand={final ?? undefined}
        showScores={showScores}
        onCloseScores={() => setShowScores(false)}
        showQuickReference={showQuickReference}
        onCloseQuickReference={() => setShowQuickReference(false)}
      />
    ),
  };

  if (!isMobile) {
    return (
      <DesktopTable
        {...parts}
        connected={socket.connected}
        rail={
          <RightRail
            table={table}
            clientId={clientId}
            chat={chat}
            rowControls={rowControls}
            scoresFooter={<ScoresFooter deal={deal} tableSize={tableSize} />}
          />
        }
      />
    );
  }
  if (showMobileLog) {
    return (
      <div className={styles.root}>
        <MobileLogScreen
          table={table}
          clientId={clientId}
          chat={chat}
          rowControls={rowControls}
          onClose={() => setShowMobileLog(false)}
        />
        {parts.overlays}
      </div>
    );
  }
  return (
    <MobileTable
      {...parts}
      watching={watching}
      chat={chat}
      heldChat={heldChat}
      resultLine={final && resultLine(final, table, yourSeat)}
      dealNotice={dealNoticeText(deal)}
      handNumber={handNumber}
      menu={
        showMenu && (
          <TableMenu
            roomName={table.name}
            {...badges}
            onShowScores={() => setShowScores(true)}
            leave={leave}
            close={close}
            dealOut={dealOut}
            justWatch={
              you.now === "waiting" && you.openSeats.length
                ? () => void socket.setDealOut(true)
                : null
            }
            deal={deal}
            tableSize={tableSize}
            onClose={() => setShowMenu(false)}
          />
        )
      }
    />
  );
}
