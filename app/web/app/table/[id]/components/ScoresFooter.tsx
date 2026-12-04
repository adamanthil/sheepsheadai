import React from "react";
import type { DealInfo } from "../lib/tableSelectors";
import TableSizeControl from "./TableSizeControl";
import styles from "../page.module.css";

interface ScoresFooterProps {
  deal: DealInfo | null;
  /** Host only: how many may sit at the table. */
  tableSize: {
    size: number;
    min: number;
    onChange: (n: number) => void;
  } | null;
}

/** Under the scores on a desktop: who deals next, and the host's table
 * size. */
export default function ScoresFooter({ deal, tableSize }: ScoresFooterProps) {
  if (!deal && !tableSize) return null;
  return (
    <div className={styles.railFoot}>
      {deal && (
        <div>
          Next to deal: <b>{deal.nextDealer}</b>
        </div>
      )}
      {tableSize && <TableSizeControl {...tableSize} />}
    </div>
  );
}
