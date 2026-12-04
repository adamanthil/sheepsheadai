import React from "react";
import TableSizeControl from "./TableSizeControl";
import styles from "../page.module.css";

interface ScoresFooterProps {
  thisHand: { nextDealer: string } | null;
  /** Host only: how many may sit at the table. */
  tableSize: {
    size: number;
    min: number;
    onChange: (n: number) => void;
  } | null;
}

/** Under the scores on a desktop: who deals next, and the host's table
 * size. */
export default function ScoresFooter({
  thisHand,
  tableSize,
}: ScoresFooterProps) {
  if (!thisHand && !tableSize) return null;
  return (
    <div className={styles.railFoot}>
      {thisHand && (
        <div>
          Next to deal: <b>{thisHand.nextDealer}</b>
        </div>
      )}
      {tableSize && <TableSizeControl {...tableSize} />}
    </div>
  );
}
