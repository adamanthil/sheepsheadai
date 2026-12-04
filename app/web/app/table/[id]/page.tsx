"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import { STORAGE_KEYS, localStore } from "../../../lib/storage";
import { useCountdown } from "../../../lib/hooks/useCountdown";
import { useChatDraft } from "../../../lib/hooks/useChatDraft";
import { useChatMutes } from "../../../lib/hooks/useChatMutes";
import { useTypingSignal } from "../../../lib/hooks/useTypingSignal";
import { useChatUnread } from "../../../lib/hooks/useChatUnread";
import { ds, useIsMobile, useMediaQuery } from "../../../lib/ds";
import styles from "./page.module.css";
import { nameForSeat } from "./utils/seatMath";
import { RemovePlayerButton } from "../../components/RemovePlayerButton";
import type { ChatMessage } from "../../../lib/types";
import {
  derivePhase,
  playStarted as playStartedFn,
  interludeMode,
  getYourRole,
} from "./lib/phase";
import {
  rulesBadgeText,
  stakeBadgeText,
  buildCallOptions,
  computeIsYourTurn,
  computeIsHost,
  computeValidActionStrings,
  computeActionIdByString,
  computeKind,
  buildSeats,
  dealsAt,
  computeDisplayCards,
  computeWinnerSeat,
  computeHandNumber,
  computeHasLastTrick,
  computeContext,
  resultLine,
} from "./lib/tableSelectors";
import {
  useTableSocket,
  useTrickAnimation,
  useCallout,
  useStagedActions,
} from "./hooks";
import HandOverBar, { waitingForDeal } from "./components/HandOverBar";
import ScoresOverlay from "./components/ScoresOverlay";
import QuickReference from "../../how-to-play/QuickReference";
import TableHeader from "./components/TableHeader";
import TableMenu from "./components/TableMenu";
import TableSizeControl from "./components/TableSizeControl";
import DealNotice from "./components/DealNotice";
import Stage from "./components/Stage";
import PlayerHand from "./components/PlayerHand";
import TableStatus from "./components/TableStatus";
import { LastTrickButton, showLastTrick } from "./components/stage/chrome";
import SpectatorBar from "./components/SpectatorBar";
import RightRail from "./components/RightRail";
import { ChatPanel } from "../../components/chat";
import MobileLogScreen from "./components/MobileLogScreen";
import {
  type PlaceView,
  ownPlace,
  placeAtSeat,
  placeName,
  placeNumbered,
  placeOf,
  placesSittingOut,
  listNames,
} from "../../../lib/places";

const TOTAL_TRICKS = 6;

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

export default function TablePage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const isMobile = useIsMobile();
  // Scale table + hand cards up on large desktops so the play area fills the
  // extra space instead of leaving a big gap above the hand. Gated on height
  // too, so short/wide screens (where vertical room is the constraint) stay at
  // the base size. Matches the .deskStage height breakpoints in Stage.module.css.
  const isWideDesk = useMediaQuery(
    "(min-width: 1600px) and (min-height: 900px)",
  );
  const isXWideDesk = useMediaQuery(
    "(min-width: 1920px) and (min-height: 1024px)",
  );
  const uiScale = isXWideDesk ? 1.3 : isWideDesk ? 1.15 : 1;
  const trickBoxRef = useRef<HTMLDivElement>(null);
  const [clientId, setClientId] = useState<string>("");

  useEffect(() => {
    if (typeof window === "undefined" || !params?.id) return;
    const stored = localStore.getItem(STORAGE_KEYS.clientId(params.id));
    if (stored) setClientId(stored);
    else router.replace("/");
  }, [params?.id, router]);

  const {
    showPrev,
    lastTrickOpen,
    animTrick,
    triggerCollect,
    setLastTrickOpen,
    setCollectHeld,
  } = useTrickAnimation();
  const { callout, showCallout } = useCallout();

  const {
    connected,
    connectionState,
    departure,
    lastState,
    turnDeadline,
    turnSeconds,
    actionLookup,
    chatMessages,
    takeAction,
    closeTable,
    setCloseAfterHand,
    setLeaveAfterHand,
    setDealOut,
    setTableSize,
    leaveTable,
    nextHand,
    takeSeat,
    kickPlayer,
    sendChatMessage,
    sendTyping,
    typists,
  } = useTableSocket(params?.id, clientId, {
    onTrickComplete: triggerCollect,
    onPickerAnnounced: (name) => showCallout("PICK", `${name} picked`),
    onLeaster: () => showCallout("LEASTER", "All passed · Leaster"),
    onDoubler: (multiplier, capped) =>
      showCallout(
        "DOUBLER",
        capped
          ? `All passed · Already at the ${multiplier}× maximum · Redealing`
          : `All passed · Redealing at ${multiplier}×`,
        2600,
      ),
    onAlone: (name) => showCallout("ALONE", `${name} goes alone`),
    onCall: (name, cardDisplay, under) =>
      showCallout(
        "CALL",
        `${name} calls ${cardDisplay}${under ? " under" : ""}`,
      ),
    onTableClosed: () => showCallout("PICK", "Table closed", 1200),
    onLobbyEvent: (msg) => showCallout("PICK", msg),
    onError: (msg) => showCallout("PICK", msg, 2500),
  });

  const secondsLeft = useCountdown(turnDeadline);
  const mutes = useChatMutes(params?.id);
  const [chatDraft, setChatDraft] = useChatDraft(params?.id);
  const signalTyping = useTypingSignal(sendTyping);
  const shownTypists = mutes.visibleTypists(typists);
  const typingNames = shownTypists.map((t) => t.name);
  const [showScores, setShowScores] = useState(false);
  const [showMobileLog, setShowMobileLog] = useState(false);
  const [showMenu, setShowMenu] = useState(false);
  const [showQuickReference, setShowQuickReference] = useState(false);

  // The after-hand choices (leave, or as host close) show the moment they
  // are made, ahead of the server's table_update; a refusal puts the
  // server's value back, with the reason shown. A choice is dropped once
  // the server agrees, so later changes from the server show as they come.
  const serverLeaving = !!placeAtSeat(lastState?.table, lastState?.yourSeat)
    ?.leavingAfterHand;
  const serverClosing = !!lastState?.table.closingAfterHand;
  const [leaveChoice, setLeaveChoice] = useState<boolean | null>(null);
  const [closeChoice, setCloseChoice] = useState<boolean | null>(null);
  useEffect(() => {
    setLeaveChoice((c) => (c === serverLeaving ? null : c));
  }, [serverLeaving]);
  useEffect(() => {
    setCloseChoice((c) => (c === serverClosing ? null : c));
  }, [serverClosing]);
  const chooseAfterHand =
    (
      setChoice: (on: boolean | null) => void,
      request: (on: boolean) => Promise<boolean>,
    ) =>
    (on: boolean) => {
      setChoice(on);
      void request(on).then((ok) => {
        if (!ok) setChoice(null);
      });
    };

  const isYourTurn = !!lastState && computeIsYourTurn(lastState);
  const isHost = lastState ? computeIsHost(lastState) : false;

  const validActionStrings = useMemo(
    () => computeValidActionStrings(lastState, actionLookup),
    [lastState, actionLookup],
  );

  const actionIdByString = useMemo(
    () => computeActionIdByString(actionLookup),
    [actionLookup],
  );

  // Bury/under staging: card taps only stage a local selection (shown face-up
  // in the center, tappable to put back); nothing is sent to the server until
  // the player confirms. PLAY stays a direct send.
  const { staging, stagedCards, stageCard } = useStagedActions({
    serverBury: lastState?.view.bury ?? [],
    validActionStrings,
    actionIdByString,
    takeAction,
  });

  // The last trick leaves one card and no choice: play it for the player
  // after a beat, exactly as if they had tapped it (it is their move, sent
  // from here, not an AI move). The beat starts once the previous trick has
  // been shown and collected, so the table can still be read.
  const trickOnShow = showPrev || animTrick !== null;
  // Between hands the result is on the table once the last trick has been
  // shown and collected; the player can still open the last trick, which
  // shows in the result's place without leaving the between-hands layout.
  const final = (lastState?.view.is_done && lastState.view.final) || null;
  const betweenHands =
    !!final && animTrick === null && (!showPrev || lastTrickOpen);

  // On a phone, someone writing in the chat between hands who is not in
  // the next one keeps the chat when it is dealt, to finish the message;
  // the table is a tap away. Anyone dealt in goes to their hand.
  const between = betweenHands && !departure;
  const [chatFocused, setChatFocused] = useState(false);
  const [chatHeld, setChatHeld] = useState(false);
  const [wasBetween, setWasBetween] = useState(false);
  if (between !== wasBetween) {
    setWasBetween(between);
    setChatHeld(
      !between &&
        isMobile &&
        !departure &&
        lastState?.yourSeat === null &&
        (chatFocused || chatDraft.trim() !== ""),
    );
  }
  const holdingChat = chatHeld && !between && lastState?.yourSeat === null;
  // On a phone the chat is on screen between hands, so it is read there too.
  const chatDocked = isMobile && (betweenHands || holdingChat);
  const chatUnread = useChatUnread(
    mutes.visible(chatMessages),
    clientId,
    showMobileLog || chatDocked,
  );
  const lastTrickPlay =
    isYourTurn &&
    !trickOnShow &&
    lastState?.view.current_trick_index === TOTAL_TRICKS - 1
      ? [...validActionStrings].filter((a) => a.startsWith("PLAY "))
      : [];
  const autoPlayId =
    lastTrickPlay.length === 1 && validActionStrings.size === 1
      ? actionIdByString[lastTrickPlay[0]]
      : undefined;
  // One card play in flight at a time: a tap on the last card and the
  // auto-play racing it would otherwise both post, and the loser is
  // refused as not_your_turn.
  const playPending = useRef(false);
  const playCard = useCallback(
    async (actionId: number) => {
      if (playPending.current) return;
      playPending.current = true;
      try {
        await takeAction(actionId);
      } finally {
        playPending.current = false;
      }
    },
    [takeAction],
  );
  useEffect(() => {
    if (autoPlayId === undefined) return;
    const timer = setTimeout(() => void playCard(autoPlayId), 400);
    return () => clearTimeout(timer);
  }, [autoPlayId, playCard]);

  const handleCardClick = (card: string) => {
    if (!isYourTurn || !card) return;
    if (stageCard(card)) return;
    if (validActionStrings.has(`PLAY ${card}`)) {
      const id = actionIdByString[`PLAY ${card}`];
      if (id !== undefined) void playCard(id);
    }
  };

  if (!lastState) {
    return (
      <div className={styles.root}>
        <div className={styles.waiting}>Waiting for state…</div>
      </div>
    );
  }

  const view = lastState.view;
  const table = lastState.table;
  const yourSeat = lastState.yourSeat;
  const myPlace = ownPlace(table, clientId);
  // Out of the hand, you watch from your own seat while the AI plays it;
  // with no seat at the table, from seat 1's point of view.
  const viewSeat = yourSeat ?? myPlace?.seat ?? 1;
  const started = playStartedFn(lastState);
  const { phase } = derivePhase(lastState);
  const yourMode = interludeMode(validActionStrings);

  // What your turn asks of you, for the turn line.
  const kind = computeKind(phase, yourMode);

  // With the chat on screen on a phone, it says who is typing; the seats
  // don't repeat it.
  const seats = buildSeats(
    lastState,
    table,
    yourSeat,
    viewSeat,
    started,
    chatDocked ? [] : shownTypists.map((t) => t.clientId),
  );
  const yourRole = getYourRole(lastState);

  const displayCards = computeDisplayCards(showPrev, view);
  const winnerSeat = computeWinnerSeat(showPrev, view);
  const callOptions = buildCallOptions(lastState.valid_actions, actionLookup);
  const handNumber = computeHandNumber(table);
  const rulesBadge = rulesBadgeText(table.rules);
  const stakeBadge = stakeBadgeText(table.scoreMultiplier);
  const hasLastTrick = computeHasLastTrick(view);
  const handInPlay = table.status === "playing" && !view.is_done;
  const context = computeContext(lastState, phase, lastTrickOpen, trickOnShow);

  const shownChat = mutes.visible(chatMessages);

  // Host-only Remove for another human, offered on scoreboard rows and on
  // chat authors (the only place an unseated spectator shows up).
  const removeControl = (
    target: string | null | undefined,
    name: string,
    compact = false,
  ) =>
    isHost && target && target !== clientId ? (
      <RemovePlayerButton
        name={name}
        onRemove={() => kickPlayer(target)}
        compact={compact}
      />
    ) : null;
  const placeControls = (place: PlaceView) =>
    place.ownerId ? removeControl(place.ownerId, placeName(place), true) : null;
  // Anyone can mute another player's chat for themselves; the host can
  // also remove them.
  const authorActions = (msg: ChatMessage) => {
    const author = msg.author_id;
    if (!author || author === clientId) return null;
    const name = msg.author ?? "this player";
    return (
      <>
        <button
          type="button"
          className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
          onClick={() => mutes.mute(author, name)}
        >
          Mute
        </button>
        {removeControl(author, name)}
      </>
    );
  };
  const chat = {
    messages: shownChat,
    // Sending the message you stayed in the chat to finish takes you back
    // to the table.
    onSendMessage: (message: string) => {
      setChatHeld(false);
      return sendChatMessage(message);
    },
    authorActions,
    muted: mutes.muted,
    onUnmute: mutes.unmute,
    draft: chatDraft,
    onDraftChange: (draft: string) => {
      setChatDraft(draft);
      signalTyping(draft);
    },
    typing: typingNames,
  };

  const stage = (
    <Stage
      seats={seats}
      yourSeat={viewSeat}
      phase={phase}
      yourMode={yourMode}
      trickIndex={view.current_trick_index}
      totalTricks={TOTAL_TRICKS}
      displayCards={displayCards}
      winnerSeat={winnerSeat}
      showPrev={showPrev}
      lastTrickOpen={lastTrickOpen}
      hasLastTrick={hasLastTrick}
      onTogglePrev={() => setLastTrickOpen(!lastTrickOpen)}
      onHoldTable={setCollectHeld}
      callOptions={callOptions}
      selectedCall={null}
      onAction={takeAction}
      staging={staging}
      calledCardDisplay={view.called_card_display}
      yourRole={yourRole}
      pickActionId={
        validActionStrings.has("PICK") ? actionIdByString["PICK"] : null
      }
      passActionId={
        validActionStrings.has("PASS") ? actionIdByString["PASS"] : null
      }
      isMobile={isMobile}
      uiScale={uiScale}
      trickBoxRef={trickBoxRef}
      animTrick={animTrick}
      callout={callout?.message ?? null}
      result={betweenHands && !showPrev ? final : null}
    />
  );

  // A spectator has no hand. On desktop the stage is fixed-height and the
  // hand fills the rest of the column, so a spacer takes its place to keep
  // the SpectatorBar at the bottom; on mobile the stage absorbs the space.
  const hand =
    yourSeat === null ? (
      !isMobile && <div className={styles.spectatorSpacer} aria-hidden="true" />
    ) : (
      <PlayerHand
        hand={view.hand}
        hasUnder={!!view.under_card}
        isYourTurn={isYourTurn}
        validActionStrings={validActionStrings}
        onCardClick={handleCardClick}
        stagedCards={stagedCards}
        isMobile={isMobile}
        uiScale={uiScale}
      />
    );

  const actorSeat = lastState.actorSeat;
  // On mobile the last-trick button rides on the line under the table: the
  // status line in play, the hand-over bar between hands.
  const mobLastTrick = isMobile &&
    showLastTrick({ hasLastTrick, phase, animTrick }) && (
      <LastTrickButton
        open={lastTrickOpen}
        onToggle={() => setLastTrickOpen(!lastTrickOpen)}
      />
    );
  const status = (
    <TableStatus
      context={context}
      clock={
        turnDeadline !== null && turnSeconds !== null
          ? { deadline: turnDeadline, totalSeconds: turnSeconds }
          : null
      }
      secondsLeft={secondsLeft}
      isMobile={isMobile}
      lastTrick={mobLastTrick}
      turn={
        yourSeat === null
          ? null
          : {
              isYourTurn,
              yourLabel: TURN_LABEL[kind],
              actorName:
                actorSeat && !isYourTurn ? nameForSeat(actorSeat, table) : null,
              role: yourRole,
              isDealer: dealsAt(table, yourSeat),
            }
      }
    />
  );

  // Said out loud, so the AI takes the seat now rather than holding it for
  // a return; home either way, the server falling back to the hold if the
  // request doesn't land.
  const leaveNow = () => void leaveTable().finally(() => router.push("/"));

  // Between hands, the next step takes the hand's place; for a spectator
  // the SpectatorBar says what the table waits on instead, unless they
  // are the host and it is theirs to deal.
  const watchingBetween = between && yourSeat === null && !isHost;
  const handOver = between && !watchingBetween && (
    <HandOverBar
      table={table}
      onNextHand={nextHand}
      onShowScores={() => setShowScores(true)}
      isHost={isHost}
      onCloseTable={closeTable}
      onLeave={leaveNow}
      lastTrick={mobLastTrick}
      typing={isMobile ? [] : typingNames}
    />
  );

  const spectatorBar = yourSeat === null && (
    <SpectatorBar
      table={table}
      actorName={nameForSeat(actorSeat, table)}
      onTakeSeat={takeSeat}
      isMobile={isMobile}
      secondsLeft={secondsLeft}
      homeOccupant={lastState.homeOccupant}
      queuedOccupant={lastState.queuedOccupant}
      ownPlace={myPlace}
      onDealOut={setDealOut}
      waitingNote={watchingBetween ? waitingForDeal(table) : undefined}
      lastTrick={watchingBetween ? mobLastTrick : undefined}
    />
  );

  const overlays = (
    <>
      {!departure &&
        (connectionState === "reconnecting" ||
          connectionState === "failed") && (
          <div
            role="alert"
            style={{
              position: "fixed",
              top: 0,
              left: 0,
              right: 0,
              zIndex: 1000,
              textAlign: "center",
              padding: "6px 12px",
              fontSize: 13,
              fontWeight: 600,
              color: "#fff",
              background: connectionState === "failed" ? "#7f1d1d" : "#92400e",
            }}
          >
            {connectionState === "failed"
              ? "Connection rejected — rejoin from the lobby"
              : "Connection lost — reconnecting…"}
          </div>
        )}
      {departure && (
        <ScoresOverlay
          table={table}
          title={
            departure === "left"
              ? `You left after hand ${table.resultsHistory.length}`
              : "The host ended the table"
          }
          lastHand={(view.is_done && view.final) || undefined}
          onClose={() => router.push("/")}
          actions={
            <>
              {departure === "left" && (
                <button
                  className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
                  onClick={() =>
                    router.push(`/?rejoin=${encodeURIComponent(table.id)}`)
                  }
                >
                  Rejoin
                </button>
              )}
              <button
                className={`${ds.btn} ${ds.btnSm}`}
                onClick={() => router.push("/")}
              >
                Lobby
              </button>
            </>
          }
        />
      )}
      {showScores && (
        <ScoresOverlay table={table} onClose={() => setShowScores(false)} />
      )}
      {showQuickReference && (
        <QuickReference onClose={() => setShowQuickReference(false)} />
      )}
    </>
  );

  const leave = {
    canLeaveAfterHand: handInPlay && yourSeat !== null && !departure,
    leavingAfterHand: leaveChoice ?? serverLeaving,
    onLeave: leaveNow,
    onLeaveAfterHand: chooseAfterHand(setLeaveChoice, setLeaveAfterHand),
  };
  // Your own place, if you have one: you may sit out from the next deal
  // on while someone else is still dealt in.
  // Alone at the table there is nobody to sit out for: no offer at all.
  const othersAtTable = table.places.some((p) => p !== myPlace && p.ownerId);
  const dealOut =
    myPlace && (othersAtTable || myPlace.dealtOutNext)
      ? {
          seated:
            (yourSeat !== null && myPlace.state !== "ai_playing") ||
            myPlace.state === "sitting_out" ||
            myPlace.state === "dealing",
          dealtOutNext: myPlace.dealtOutNext,
          lastIn: !table.places.some(
            (p) => p !== myPlace && p.ownerId && !p.dealtOutNext,
          ),
          onDealOut: (on: boolean) => void setDealOut(on),
        }
      : null;
  // A newcomer waiting on a seat at the next deal may give the wait up.
  const justWatch =
    !myPlace &&
    !lastState.homeOccupant &&
    placeOf(table, lastState.queuedOccupant)
      ? () => void setDealOut(true)
      : null;
  const placesTaken = table.places.filter((p) => p.state !== "left").length;
  const dealerPlace = placeNumbered(table, table.dealer);
  const nextDealerPlace = placeNumbered(table, table.nextDealer);
  // Who deals only matters past five, where the dealer sits the hand
  // out; at five the dealer button on the table says it all.
  const dealerSitsOut = placesTaken > 5;
  const thisHand =
    dealerSitsOut && table.status !== "open" && dealerPlace && nextDealerPlace
      ? {
          dealer: placeName(dealerPlace),
          sittingOut: placesSittingOut(table)
            .filter((p) => p !== dealerPlace)
            .map(placeName),
          nextDealer: placeName(nextDealerPlace),
        }
      : null;
  // At each deal on a phone: who deals, and who sits the hand out.
  const dealNotice =
    thisHand &&
    table.status === "playing" &&
    (thisHand.sittingOut.length > 0 || !dealerPlace?.seat)
      ? `${thisHand.dealer} deals${
          thisHand.sittingOut.length
            ? ` · ${listNames(thisHand.sittingOut)} sitting out`
            : ""
        }`
      : null;
  const close = isHost
    ? {
        handInPlay,
        closingAfterHand: closeChoice ?? serverClosing,
        onCloseAfterHand: chooseAfterHand(setCloseChoice, setCloseAfterHand),
        onCloseTable: closeTable,
      }
    : null;

  const header = (
    <TableHeader
      roomName={table.name}
      rulesBadge={rulesBadge}
      stakeBadge={stakeBadge}
      handNumber={handNumber}
      isMobile={isMobile}
      leave={leave}
      close={close}
      dealOut={dealOut}
      onShowScores={() => setShowScores(true)}
      onShowQuickReference={() => setShowQuickReference(true)}
      onShowChat={() => setShowMobileLog(true)}
      chatUnread={chatUnread}
      onShowMenu={() => setShowMenu(true)}
    />
  );

  // ---------- Mobile ----------
  if (isMobile) {
    if (showMobileLog) {
      return (
        <div className={styles.root}>
          <MobileLogScreen
            table={table}
            clientId={clientId}
            chat={chat}
            placeControls={placeControls}
            onClose={() => setShowMobileLog(false)}
          />
          {overlays}
        </div>
      );
    }
    return (
      <div className={styles.root}>
        {header}
        {between || holdingChat ? (
          // Between hands the chat takes the hand's place, open: the time
          // between hands is when the table talks.
          <div className={`${styles.mobBody} ${styles.mobBetween}`}>
            <div
              className={`${styles.mobBetweenStage} ${yourSeat === null ? styles.mobBetweenWatching : ""} ${holdingChat ? styles.mobHeldStage : ""}`}
            >
              {stage}
            </div>
            {final && (
              <div className={styles.mobResultLine}>
                {resultLine(final, table, yourSeat)}
              </div>
            )}
            {/* No status line: the result on the table says what it said
                of the hand in play, and the phone needs the room. */}
            {handOver && <div className={styles.mobHandOver}>{handOver}</div>}
            {spectatorBar}
            {holdingChat && (
              <div className={styles.mobHeld}>
                <span>The next hand is under way</span>
                <button
                  type="button"
                  className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
                  // Keep the input's focus through the press: losing it
                  // brings the table back and moves this button from
                  // under the finger.
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setChatHeld(false)}
                >
                  Back to the table
                </button>
              </div>
            )}
            <div
              className={styles.mobChat}
              onFocus={() => setChatFocused(true)}
              onBlur={() => setChatFocused(false)}
            >
              <ChatPanel {...chat} />
            </div>
          </div>
        ) : (
          <div className={styles.mobBody}>
            {stage}
            <DealNotice text={dealNotice} dealKey={handNumber} />
            {status}
            {hand}
            {spectatorBar}
          </div>
        )}
        {showMenu && (
          <TableMenu
            roomName={table.name}
            rulesBadge={rulesBadge}
            stakeBadge={stakeBadge}
            onShowScores={() => setShowScores(true)}
            leave={leave}
            close={close}
            dealOut={dealOut}
            justWatch={justWatch}
            thisHand={thisHand}
            tableSize={
              isHost
                ? {
                    size: table.tableSize,
                    min: placesTaken,
                    onChange: (size) => void setTableSize(size),
                  }
                : null
            }
            onClose={() => setShowMenu(false)}
          />
        )}
        {overlays}
      </div>
    );
  }

  // ---------- Desktop ----------
  return (
    <div className={styles.root}>
      {header}
      <div className={styles.deskMain}>
        <div className={styles.deskPlay}>
          <span
            className={`${styles.connDot} ${connected ? styles.connOk : styles.connBad}`}
            role="status"
            aria-label={connected ? "Connected" : "Disconnected"}
          />
          {stage}
          {/* Between hands the result on the table says what the status
              line said of the hand in play. */}
          {between ? (
            <div className={styles.deskHandOver}>{handOver}</div>
          ) : (
            <>
              {status}
              {hand}
            </>
          )}
          {spectatorBar}
        </div>
        <RightRail
          table={table}
          clientId={clientId}
          chat={chat}
          placeControls={placeControls}
          scoresFooter={
            (thisHand || isHost) && (
              <div className={styles.railFoot}>
                {thisHand && (
                  <div>
                    Next to deal: <b>{thisHand.nextDealer}</b>
                  </div>
                )}
                {isHost && (
                  <TableSizeControl
                    size={table.tableSize}
                    min={placesTaken}
                    onChange={(size) => void setTableSize(size)}
                  />
                )}
              </div>
            )
          }
        />
      </div>
      {overlays}
    </div>
  );
}
