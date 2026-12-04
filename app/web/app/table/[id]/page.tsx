"use client";

import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import { STORAGE_KEYS, localStore } from "../../../lib/storage";
import { useCallout, useTableSocket, useTrickAnimation } from "./hooks";
import TableScreen from "./components/TableScreen";
import styles from "./page.module.css";

/** Connects to the table; TableScreen draws it once its state arrives. */
export default function TablePage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const [clientId, setClientId] = useState<string>("");

  useEffect(() => {
    if (typeof window === "undefined" || !params?.id) return;
    const stored = localStore.getItem(STORAGE_KEYS.clientId(params.id));
    if (stored) setClientId(stored);
    else router.replace("/");
  }, [params?.id, router]);

  const tricks = useTrickAnimation();
  const { callout, showCallout } = useCallout();
  const socket = useTableSocket(params?.id, clientId, {
    onTrickComplete: tricks.triggerCollect,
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

  if (!socket.lastState) {
    return (
      <div className={styles.root}>
        <div className={styles.waiting}>Waiting for state…</div>
      </div>
    );
  }
  return (
    <TableScreen
      state={socket.lastState}
      socket={socket}
      clientId={clientId}
      tricks={tricks}
      callout={callout?.message ?? null}
    />
  );
}
