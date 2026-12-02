import React, { useState } from "react";
import { TableSizePicker } from "../../../components/Segmented";
import styles from "./TableSizeControl.module.css";

interface TableSizeControlProps {
  size: number;
  /** The places taken: the size can't go below them. */
  min: number;
  onChange: (size: number) => void;
}

/** The host's table size in the scores rail: the size, and Change to
 * pick another. */
export default function TableSizeControl({
  size,
  min,
  onChange,
}: TableSizeControlProps) {
  const [open, setOpen] = useState(false);
  return (
    <div className={styles.control}>
      <div className={styles.row}>
        <span>Table size {size}</span>
        <button
          type="button"
          className={styles.link}
          onClick={() => setOpen(!open)}
          aria-expanded={open}
        >
          {open ? "Done" : "Change"}
        </button>
      </div>
      {open && (
        <TableSizePicker
          size={size}
          min={Math.max(5, min)}
          onChange={onChange}
        />
      )}
    </div>
  );
}
