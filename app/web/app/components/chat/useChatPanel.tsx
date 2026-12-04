import React, { useMemo } from "react";
import { ds } from "../../../lib/ds";
import type { ChatMessage } from "../../../lib/types";
import type { Typist } from "../../../lib/typing";
import { useChatDraft } from "../../../lib/hooks/useChatDraft";
import { useChatMutes } from "../../../lib/hooks/useChatMutes";
import { useTypingSignal } from "../../../lib/hooks/useTypingSignal";
import type { ChatPanelProps } from "./ChatPanel";

interface UseChatPanelArgs {
  tableId: string | undefined;
  clientId: string;
  messages: ChatMessage[];
  typists: Typist[];
  sendMessage: (message: string) => void;
  sendTyping: (typing: boolean) => boolean;
  /** The host's Remove for a player, or null. */
  removeControl: (clientId: string, name: string) => React.ReactNode;
}

/** A table's chat for one viewer, in the waiting room and at the table
 * alike: without those they muted, their draft kept, and the controls on
 * each author. */
export function useChatPanel({
  tableId,
  clientId,
  messages,
  typists,
  sendMessage,
  sendTyping,
  removeControl,
}: UseChatPanelArgs): { panel: ChatPanelProps; typistIds: string[] } {
  const mutes = useChatMutes(tableId);
  const [draft, setDraft] = useChatDraft(tableId);
  const signalTyping = useTypingSignal(sendTyping);
  const { visibleTypists } = mutes;
  const shown = useMemo(
    () => visibleTypists(typists),
    [visibleTypists, typists],
  );
  const typistIds = useMemo(() => shown.map((t) => t.clientId), [shown]);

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

  const panel = {
    messages: mutes.visible(messages),
    onSendMessage: sendMessage,
    authorActions,
    muted: mutes.muted,
    onUnmute: mutes.unmute,
    draft,
    onDraftChange: (text: string) => {
      setDraft(text);
      signalTyping(text);
    },
    typing: shown.map((t) => t.name),
  };
  return { panel, typistIds };
}
