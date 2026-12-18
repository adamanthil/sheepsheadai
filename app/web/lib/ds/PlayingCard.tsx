import React from "react";
import { parseCard, suitSymbol, isRedSuit } from "./cardUtils";
import styles from "./PlayingCard.module.css";

export interface PlayingCardProps {
  /** Card code: "QC", "10H", "AD", "__" (face down), "UNDER" (the picker's
   * face-down under, drawn as a back labelled "under"). */
  code: string;
  /**
   * Card width in px; height is derived as w * 1.45. Omit to size the card
   * from CSS instead: it follows the inherited --pc-w custom property
   * (default 64px), so an ancestor rule can drive the size responsively.
   */
  w?: number;
  playable?: boolean;
  dim?: boolean;
  /**
   * Jumbo-index face: the rank and suit large in the top-left corner and
   * nothing else. For cards drawn too small for the classic face to read,
   * such as the quick reference on a phone.
   */
  largeIndex?: boolean;
  /** Face-down cards only: a word printed on the back. "UNDER" defaults to
   * "under". */
  label?: string;
  ariaHidden?: boolean;
  className?: string;
}

export default function PlayingCard({
  code,
  w,
  playable,
  dim,
  largeIndex,
  label,
  ariaHidden,
  className,
}: PlayingCardProps) {
  const { rank, suit, faceDown, special } = parseCard(code);
  const backLabel = label ?? (special === "UNDER" ? "under" : undefined);
  const cssVars =
    w != null
      ? ({ ["--pc-w" as string]: `${w}px` } as React.CSSProperties)
      : undefined;

  if (faceDown) {
    return (
      <div
        className={`${styles.pc} ${styles.back} ${playable ? styles.playable : ""} ${dim ? styles.dim : ""} ${className ?? ""}`}
        style={cssVars}
        aria-hidden={ariaHidden}
      >
        {backLabel && <span className={styles.backLabel}>{backLabel}</span>}
      </div>
    );
  }

  const sym = suitSymbol(suit);
  const classNames = [
    styles.pc,
    isRedSuit(suit) ? styles.red : "",
    playable ? styles.playable : "",
    dim ? styles.dim : "",
    largeIndex ? styles.largeIndex : "",
    className ?? "",
  ]
    .filter(Boolean)
    .join(" ");
  const centerClass = `${styles.center} ${suit === "H" ? styles.centerHeart : suit === "D" ? styles.centerDiamond : ""}`;

  return (
    <div className={classNames} style={cssVars} aria-hidden={ariaHidden}>
      <div className={styles.corner}>
        <div className={styles.rank}>{rank}</div>
        <div className={styles.suitSm}>{sym}</div>
      </div>
      <div className={centerClass}>{sym}</div>
      <div className={`${styles.corner} ${styles.cornerBr}`}>
        <div className={styles.rank}>{rank}</div>
        <div className={styles.suitSm}>{sym}</div>
      </div>
    </div>
  );
}
