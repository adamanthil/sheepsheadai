import React, { useState } from "react";
import { ds } from "../../../../lib/ds";
import styles from "./RulesPanel.module.css";
import Segmented, { TableSizePicker } from "../../../components/Segmented";

export type AllPassMode = "leasters" | "doublers";

interface RulesPanelProps {
  partnerMode: number; // 1 = Called Ace, 0 = Jack of Diamonds
  allPassMode: AllPassMode;
  scoringMode: number; // 1 = Double on the Bump, 0 = Symmetric
  onPartnerMode: (mode: number) => void;
  onAllPassMode: (mode: AllPassMode) => void;
  onScoringMode: (mode: number) => void;
  /** How many may sit at the table, and the fewest it may be set to. */
  tableSize: number;
  minTableSize: number;
  onTableSize: (size: number) => void;
  variant?: "panel" | "inline";
}

/**
 * House-rules controls bound to the table's partner, all-pass and scoring
 * modes. For the two numeric modes the segmented option order is
 * [secondary, primary] to match the prototype, so the stored mode
 * (1 = primary) maps to segmented index `mode === 1 ? 0 : 1`.
 */
export default function RulesPanel({
  partnerMode,
  allPassMode,
  scoringMode,
  onPartnerMode,
  onAllPassMode,
  onScoringMode,
  tableSize,
  minTableSize,
  onTableSize,
  variant = "panel",
}: RulesPanelProps) {
  const inline = variant === "inline";
  // Open once opened: going back to five doesn't fold it away under the
  // host's thumb. A table already past five shows its size from the start.
  const [moreOpen, setMoreOpen] = useState(false);
  const partnerIndex = partnerMode === 1 ? 0 : 1;
  const allPassIndex = allPassMode === "doublers" ? 1 : 0;
  const scoringIndex = scoringMode === 1 ? 0 : 1;

  return (
    <div
      className={inline ? styles.inline : `${ds.panel} ${styles.panel}`}
      role="group"
      aria-label="Game rules"
    >
      {!inline && (
        <div>
          <div className={ds.overline} style={{ marginBottom: 4 }}>
            House Rules · Host decides
          </div>
          <div className={styles.title}>Game Mode</div>
        </div>
      )}

      <div className={styles.group}>
        <div className={styles.groupLabel}>
          {inline ? "Partner" : "Partner selection"}
        </div>
        <Segmented
          options={["Called Ace", "Jack of Diamonds"]}
          value={partnerIndex}
          onChange={(i) => onPartnerMode(i === 0 ? 1 : 0)}
        />
        {!inline && (
          <div className={styles.desc}>
            {partnerMode === 1
              ? "The picker names a fail‑suit ace they don’t hold (a 10 if they hold all three, a King if they hold every ace and 10); whoever holds it is their secret partner until the card is played."
              : "The player holding the Jack of Diamonds is the picker’s partner."}
          </div>
        )}
      </div>

      <div className={styles.group}>
        <div className={styles.groupLabel}>When everyone passes</div>
        <Segmented
          options={["Leasters", "Doublers"]}
          value={allPassIndex}
          onChange={(i) => onAllPassMode(i === 1 ? "doublers" : "leasters")}
        />
        {!inline && (
          <div className={styles.desc}>
            {allPassMode === "doublers"
              ? "The hand is thrown in and redealt and every score counts double."
              : "The hand is played with no picker. Take the fewest points. Blind goes on the first trick. A tie goes to the tied player who took a trick earliest."}
          </div>
        )}
      </div>

      <div className={styles.group}>
        <div className={styles.groupLabel}>Scoring</div>
        <Segmented
          options={["Double on Bump", "Symmetric"]}
          value={scoringIndex}
          onChange={(i) => onScoringMode(i === 0 ? 1 : 0)}
        />
        {!inline && (
          <div className={styles.desc}>
            {scoringMode === 1
              ? "The picking team loses double when they fail to take 60. Wins are scored normally."
              : "Wins and losses are scored symmetrically — no double on the bump."}
          </div>
        )}
      </div>

      {/* Tucked away: most tables are five, and the setting is the host's. */}
      <details
        className={styles.more}
        open={moreOpen || tableSize > 5}
        onToggle={(e) => setMoreOpen(e.currentTarget.open)}
      >
        <summary className={styles.moreSummary}>
          <span className={styles.chev} aria-hidden="true">
            ›
          </span>
          {inline ? "More options" : "Advanced"}
          {(tableSize > 5 || !inline) && (
            <span className={styles.moreSet}>· {tableSize} players</span>
          )}
        </summary>
        <div className={styles.group}>
          <div className={styles.groupLabel}>Table size</div>
          <TableSizePicker
            size={tableSize}
            min={minTableSize}
            onChange={onTableSize}
          />
        </div>
      </details>
    </div>
  );
}
