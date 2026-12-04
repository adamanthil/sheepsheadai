"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import type { Rules, TableSummary } from "../../../lib/types";
import { apiFetch } from "../../../lib/api";
import { reportCaught } from "../../../lib/reportCaught";
import { useTableSocket } from "../../../lib/hooks/useTableSocket";
import { useBusy } from "../../../lib/hooks/useBusy";
import { useChatDraft } from "../../../lib/hooks/useChatDraft";
import { useChatMutes } from "../../../lib/hooks/useChatMutes";
import { useTypingSignal } from "../../../lib/hooks/useTypingSignal";
import { useChatUnread } from "../../../lib/hooks/useChatUnread";
import { STORAGE_KEYS, localStore } from "../../../lib/storage";
import { refusalText } from "../../../lib/refusals";
import { tableRoute } from "../../../lib/tableRoute";
import styles from "./page.module.css";
import { ChatPanel } from "../../components/chat";
import { RemovePlayerButton } from "../../components/RemovePlayerButton";
import type { SeatInfo } from "./components/Seat";
import { ds, useIsMobile } from "../../../lib/ds";
import {
  DesktopWaitingLayout,
  MobileWaitingLayout,
} from "./components/WaitingLayouts";
import RulesPanel, { type AllPassMode } from "./components/RulesPanel";
import { seatedPlaces } from "../../../lib/places";

type TableInfo = TableSummary & {
  seats: Record<string, string | null>;
};

export default function WaitingRoom() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const [clientId, setClientId] = useState<string>("");

  // Hydrate client_id from localStorage (Phase 2: no more ?client_id in URLs).
  useEffect(() => {
    if (typeof window === "undefined" || !params?.id) return;
    const stored = localStore.getItem(STORAGE_KEYS.clientId(params.id));
    if (stored) {
      setClientId(stored);
    } else {
      // No session for this table — send them back to the lobby.
      router.replace("/");
    }
  }, [params?.id, router]);

  const [table, setTable] = useState<TableInfo | null>(null);
  const [isHost, setIsHost] = useState(false);
  // Set during load() but never rendered; kept so the fetch path stays
  // ready for a spinner without reintroducing an unused binding.
  const [, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Not an error: what only the host may do, told to someone who tried.
  const [notice, setNotice] = useState<string | null>(null);
  const [partnerMode, setPartnerMode] = useState<number>(1); // 1 = Called Ace (default), 0 = Jack of Diamonds
  const [allPassMode, setAllPassMode] = useState<AllPassMode>("leasters"); // "leasters" (default) or "doublers"
  const [scoringMode, setScoringMode] = useState<number>(1); // 1 = Double on the Bump (default), 0 = Symmetric
  const [callout, setCallout] = useState<string | null>(null);
  const showCallout = useCallback((message: string, ms = 2500) => {
    setCallout(message);
    setTimeout(() => setCallout(null), ms);
  }, []);
  // Mobile only: the chat is a full screen opened from the menu.
  const [chatOpen, setChatOpen] = useState(false);

  // Whether the socket has delivered the table. It sends the whole table
  // on connect and on every change, so it is always the newer word: a
  // fetch that started before someone joined but answers after the socket
  // must not put back the old seating, which nothing would then correct.
  const socketHasTable = useRef(false);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch("/api/tables");
      const list: TableInfo[] = await res.json();
      const t = list.find((t) => t.id === params?.id);
      if (t && !socketHasTable.current) {
        setTable(t);
        // Initialize modes from table rules
        const rules = t.rules ?? {};
        const pMode = rules.partnerMode !== undefined ? rules.partnerMode : 1; // Default to Called Ace
        setPartnerMode(pMode);
        setAllPassMode(
          rules.allPassMode === "doublers" ? "doublers" : "leasters",
        );
        const sMode =
          rules.doubleOnTheBump !== undefined
            ? rules.doubleOnTheBump
              ? 1
              : 0
            : 1; // Default to Double on the Bump
        setScoringMode(sMode);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [params?.id]);

  // Shared socket hook: lobby updates, chat, auto-navigation on game start,
  // and reconnect-with-backoff all come from useTableSocket.
  const {
    lastState,
    chatMessages,
    sendChatMessage,
    kickPlayer,
    sendTyping,
    typists,
  } = useTableSocket(params?.id, clientId, {
    onTableUpdate: (t, hostFlag) => {
      socketHasTable.current = true;
      setTable(t as TableInfo);
      if (typeof hostFlag === "boolean") setIsHost(hostFlag);
      const rules = t.rules ?? {};
      if (rules.partnerMode !== undefined) setPartnerMode(rules.partnerMode);
      if (rules.allPassMode !== undefined) setAllPassMode(rules.allPassMode);
      if (rules.doubleOnTheBump !== undefined)
        setScoringMode(rules.doubleOnTheBump ? 1 : 0);
    },
    onLobbyEvent: (msg) => showCallout(msg, 1800),
    // "Server restarting…" before a deploy, or a refused action; held as
    // long as the table page holds it.
    onError: showCallout,
    onTableClosed: () => setCallout("Table closed"),
  });

  // Once the first hand is dealt, the table page is where this table is
  // played -- between hands too, where only it offers the next deal. The
  // status may come from the first fetch, a table update or a state
  // message, so a player who lands here late is sent on at once. Replaced,
  // not pushed: Back shouldn't return to a waiting room that is over.
  const status = lastState?.table?.status ?? table?.status;
  useEffect(() => {
    if (!params?.id) return;
    const route = tableRoute(params.id, status);
    if (route !== `/waiting/${params.id}`) router.replace(route);
  }, [status, params?.id, router]);

  // The table page's code is fetched now, so Deal cards waits only on the
  // server, not also on the next page.
  useEffect(() => {
    if (params?.id) router.prefetch(`/table/${params.id}`);
  }, [params?.id, router]);

  /** POST a table request: the response when it succeeded, null (with the
   * error shown) when the server refused or never answered. */
  async function postTable(
    path: string,
    body: object,
    failed: string,
  ): Promise<Response | null> {
    try {
      const res = await apiFetch(`/api/tables/${params?.id}/${path}`, {
        method: "POST",
        body: JSON.stringify({ client_id: clientId, ...body }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        showCallout(refusalText(j?.detail, failed));
        return null;
      }
      return res;
    } catch (err) {
      reportCaught(err, `${path} post`);
      showCallout(`${failed}. Check your connection`);
      return null;
    }
  }

  const seating = useBusy();
  const [seatPressed, setSeatPressed] = useState<number | null>(null);
  function chooseSeat(seat: number) {
    setSeatPressed(seat);
    void seating.run(async () => {
      const res = await postTable("seat", { seat }, "Couldn’t take that seat");
      if (!res) return false;
      setTable(await res.json());
      return true;
    });
  }

  /** PATCH some of the table's rules; false (with the error shown) when the
   * server refused. */
  async function patchRules(
    rules: Partial<Rules>,
    what: string,
  ): Promise<boolean> {
    setNotice(null);
    // Said calmly, without asking the server: it is not an error to try.
    const hostOnly = `Only the host can change the ${
      "tableSize" in rules ? "table size" : "house rules"
    }.`;
    if (!isHost) {
      setNotice(hostOnly);
      return false;
    }
    try {
      const res = await apiFetch(`/api/tables/${params?.id}/rules`, {
        method: "PATCH",
        body: JSON.stringify({ client_id: clientId, rules }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        if (j?.detail === "not_host") {
          setNotice(hostOnly);
        } else {
          showCallout(refusalText(j?.detail, `Couldn’t change the ${what}`));
        }
        return false;
      }
      return true;
    } catch {
      showCallout(`Couldn’t change the ${what}. Check your connection`);
      return false;
    }
  }

  // A rule switches the moment it is pressed and switches back if the
  // server refuses. Nothing is sent before the session has loaded.
  function updatePartnerMode(newMode: number) {
    if (!clientId) return;
    const previous = partnerMode;
    setPartnerMode(newMode);
    void patchRules(
      { partnerMode: newMode as Rules["partnerMode"] },
      "partner mode",
    ).then((ok) => ok || setPartnerMode(previous));
  }

  function updateAllPassMode(newMode: AllPassMode) {
    if (!clientId) return;
    const previous = allPassMode;
    setAllPassMode(newMode);
    void patchRules({ allPassMode: newMode }, "all-pass mode").then(
      (ok) => ok || setAllPassMode(previous),
    );
  }

  function updateScoringMode(newMode: number) {
    if (!clientId) return;
    const previous = scoringMode;
    setScoringMode(newMode);
    void patchRules({ doubleOnTheBump: newMode === 1 }, "scoring mode").then(
      (ok) => ok || setScoringMode(previous),
    );
  }

  function updateTableSize(size: number) {
    if (!clientId) return;
    void patchRules({ tableSize: size as 5 | 6 | 7 | 8 }, "table size");
  }

  // Held busy on success: the table page replaces this one.
  const starting = useBusy();
  function startGame() {
    void starting.run(
      async () => {
        if (!(await postTable("start", {}, "Couldn’t deal the cards")))
          return false;
        router.push(`/table/${params?.id}`);
        return true;
      },
      { hold: true },
    );
  }

  // Held busy on success: the table's close sends everyone to the lobby.
  const closing = useBusy();
  function closeTable() {
    if (!params?.id || !clientId) return;
    void closing.run(
      async () =>
        (await postTable("close", {}, "Couldn’t close the table")) !== null,
      { hold: true },
    );
  }

  // Host-only Remove for another human: on their seat, and on their chat
  // messages (the only place an unseated spectator shows up).
  const removableId = useCallback(
    (target: string | null | undefined) =>
      isHost && target && target !== clientId ? target : null,
    [isHost, clientId],
  );

  const mutes = useChatMutes(params?.id);
  const signalTyping = useTypingSignal(sendTyping);
  const { visibleTypists } = mutes;
  const shownTypists = useMemo(
    () => visibleTypists(typists),
    [visibleTypists, typists],
  );
  const typingNames = shownTypists.map((t) => t.name);

  const seatItems = useMemo(() => {
    if (!table) return [] as SeatInfo[];
    const out: SeatInfo[] = [];
    // Past five, every place in deal order and the open ones after them;
    // at five, the seats in order.
    const places = table.places.filter((p) => p.state !== "left");
    const wide = table.tableSize > 5 || places.length > 5;
    for (const [i, place] of (wide ? places : seatedPlaces(table)).entries()) {
      const occupant = place.occupantId;
      out.push({
        key: place.place,
        seat: place.seat ?? 0,
        label: wide ? `Place ${i + 1}` : `Seat ${place.seat}`,
        name: place.name,
        isAI: place.isAI,
        isYou: !!clientId && occupant === clientId,
        account: place.account ?? null,
        removableId: place.isAI ? null : removableId(occupant),
        takeable: place.takeable,
        typing: shownTypists.some((t) => t.clientId === occupant),
      });
    }
    for (let i = places.length; wide && i < table.tableSize; i++) {
      out.push({
        key: 100 + i,
        seat: 0,
        label: `Place ${i + 1}`,
        open: true,
        name: "Open",
        isAI: false,
        isYou: false,
        account: null,
        removableId: null,
        takeable: false,
      });
    }
    return out;
  }, [table, removableId, clientId, shownTypists]);

  const isMobile = useIsMobile();
  const shortId = `#${String(params?.id || "")
    .slice(0, 4)
    .toUpperCase()}`;
  const roomName = table?.name || params?.id || "Table";
  const hostName = table?.host || null;
  const humanCount = seatItems.filter((s) => !s.isAI && !s.open).length;
  const tableSize = table?.tableSize ?? 5;
  const visibleChat = mutes.visible(chatMessages);
  const chatUnread = useChatUnread(visibleChat, clientId, chatOpen);
  const [chatDraft, setChatDraft] = useChatDraft(params?.id);

  // Anyone can mute another player's chat for themselves; the host can
  // also remove them.
  const chat = (
    <ChatPanel
      messages={visibleChat}
      onSendMessage={sendChatMessage}
      muted={mutes.muted}
      onUnmute={mutes.unmute}
      draft={chatDraft}
      onDraftChange={(draft) => {
        setChatDraft(draft);
        signalTyping(draft);
      }}
      typing={typingNames}
      authorActions={(msg) => {
        const author = msg.author_id;
        if (!author || author === clientId) return null;
        const name = msg.author ?? "this player";
        const target = removableId(author);
        return (
          <>
            <button
              type="button"
              className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
              onClick={() => mutes.mute(author, name)}
            >
              Mute
            </button>
            {target && (
              <RemovePlayerButton
                name={name}
                onRemove={() => kickPlayer(target)}
              />
            )}
          </>
        );
      }}
    />
  );
  const rules = (
    <RulesPanel
      partnerMode={partnerMode}
      allPassMode={allPassMode}
      scoringMode={scoringMode}
      onPartnerMode={updatePartnerMode}
      onAllPassMode={updateAllPassMode}
      onScoringMode={updateScoringMode}
      tableSize={tableSize}
      minTableSize={Math.max(5, seatItems.filter((s) => !s.open).length)}
      onTableSize={updateTableSize}
      variant={isMobile ? "inline" : "panel"}
    />
  );

  const layoutProps = {
    roomName,
    shortId,
    hostName,
    seatItems,
    humanCount,
    tableSize,
    error,
    notice,
    isHost,
    chooseSeat,
    takingSeat: seating.busy ? seatPressed : null,
    removePlayer: kickPlayer,
    startGame,
    starting: starting.busy,
    closeTable,
    closing: closing.busy,
    onLeave: () => router.push("/"),
    chat,
    rules,
    typing: typingNames,
  };

  return (
    <div className={styles.root}>
      {callout && <div className={styles.callout}>{callout}</div>}
      {isMobile ? (
        <MobileWaitingLayout
          {...layoutProps}
          chatOpen={chatOpen}
          setChatOpen={setChatOpen}
          chatUnread={chatUnread}
        />
      ) : (
        <DesktopWaitingLayout {...layoutProps} />
      )}
    </div>
  );
}
