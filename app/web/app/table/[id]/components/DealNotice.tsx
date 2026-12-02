import React, { useEffect, useState } from "react";
import styles from "./DealNotice.module.css";

const SHOW_MS = 4000;

/** Phone only: who deals and who sits out, over the top of the table for
 * a few seconds at each deal. An overlay, so it never takes room from the
 * cards; the table menu says the same for as long as the hand lasts. */
export default function DealNotice({
  text,
  dealKey,
}: {
  /** Null when there is nothing to say (everyone is dealt in). */
  text: string | null;
  /** Changes with each deal. */
  dealKey: number;
}) {
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => {
    if (!text) return;
    setShown(dealKey);
    const timer = window.setTimeout(() => setShown(null), SHOW_MS);
    return () => window.clearTimeout(timer);
  }, [dealKey, text]);
  if (!text || shown !== dealKey) return null;
  return (
    <div className={styles.notice} role="status">
      {text}
    </div>
  );
}
