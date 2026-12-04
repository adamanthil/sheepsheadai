"use client";

import { useState } from "react";
import { ds } from "../../lib/ds";
import { useBusy } from "../../lib/hooks/useBusy";
import styles from "./RemovePlayerButton.module.css";

/** Host control to remove a player from the table. Two steps, like
 * "Close table": the first click only asks for confirmation. In a row
 * with no room for the word, `compact` makes the first step a quiet ⋯
 * that stays put while the question is asked beside it. */
export function RemovePlayerButton({
  name,
  onRemove,
  compact,
}: {
  name: string;
  compact?: boolean;
  /** Resolves false when the server refused; on success the player's row
   * goes away with the server's update. */
  onRemove: () => Promise<boolean>;
}) {
  const [confirming, setConfirming] = useState(false);
  const removing = useBusy();
  const more = compact && (
    <button
      type="button"
      className={styles.more}
      onClick={() => setConfirming(!confirming)}
      aria-label={`Remove ${name}`}
      aria-expanded={confirming}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="3" cy="8" r="1.25" />
        <circle cx="8" cy="8" r="1.25" />
        <circle cx="13" cy="8" r="1.25" />
      </svg>
    </button>
  );
  if (!confirming) {
    if (more) return more;
    return (
      <button
        type="button"
        className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm} ${styles.danger}`}
        onClick={() => setConfirming(true)}
      >
        Remove
      </button>
    );
  }
  return (
    <>
      {more}
      <span className={styles.confirm} data-confirming>
        <span className={styles.prompt}>Remove {name}?</span>
        <button
          type="button"
          className={`${ds.btn} ${ds.btnSm} ${removing.busy ? ds.btnBusy : ""}`}
          onClick={() =>
            removing.run(
              async () => {
                const ok = await onRemove();
                if (!ok) setConfirming(false);
                return ok;
              },
              { hold: true },
            )
          }
          disabled={removing.busy}
          aria-busy={removing.busy}
        >
          Remove
        </button>
        <button
          type="button"
          className={`${ds.btn} ${ds.btnGhost} ${ds.btnSm}`}
          onClick={() => setConfirming(false)}
        >
          Cancel
        </button>
      </span>
    </>
  );
}
