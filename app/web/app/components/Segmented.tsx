import React from "react";
import styles from "./Segmented.module.css";

interface SegmentedProps {
  options: string[];
  value: number;
  onChange: (index: number) => void;
  /** Options before this index can't be chosen. */
  disabledBelow?: number;
  label?: string;
}

/** A row of mutually exclusive choices, the chosen one filled. */
export default function Segmented({
  options,
  value,
  onChange,
  disabledBelow = 0,
  label,
}: SegmentedProps) {
  return (
    <div
      className={styles.segmented}
      style={{ gridTemplateColumns: `repeat(${options.length}, 1fr)` }}
      role="group"
      aria-label={label}
    >
      {options.map((o, i) => (
        <button
          key={o}
          type="button"
          className={`${styles.segBtn} ${i === value ? styles.segActive : ""}`}
          aria-pressed={i === value}
          disabled={i < disabledBelow}
          onClick={() => onChange(i)}
        >
          {o}
        </button>
      ))}
    </div>
  );
}

export const MIN_TABLE_SIZE = 5;
export const MAX_TABLE_SIZE = 8;

/** What a table size means for play, in a line. */
export function tableSizeDescription(size: number): string {
  if (size <= MIN_TABLE_SIZE) return "5 players, everyone plays every hand.";
  if (size === 6) return "5 handed. Dealer sits out.";
  return `5 handed. ${size - 5} sit out each hand.`;
}

/** Table size, 5-8, with what it means; sizes below `min` can't be chosen
 * (never fewer places than are taken). */
export function TableSizePicker({
  size,
  min = MIN_TABLE_SIZE,
  onChange,
}: {
  size: number;
  min?: number;
  onChange: (size: number) => void;
}) {
  const sizes = Array.from(
    { length: MAX_TABLE_SIZE - MIN_TABLE_SIZE + 1 },
    (_, i) => MIN_TABLE_SIZE + i,
  );
  return (
    <div>
      <Segmented
        label="Table size"
        options={sizes.map(String)}
        value={size - MIN_TABLE_SIZE}
        disabledBelow={min - MIN_TABLE_SIZE}
        onChange={(i) => onChange(MIN_TABLE_SIZE + i)}
      />
      <div className={styles.desc}>{tableSizeDescription(size)}</div>
    </div>
  );
}
