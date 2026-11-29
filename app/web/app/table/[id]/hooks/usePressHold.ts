import type React from "react";
import { useCallback, useEffect, useRef } from "react";

export interface PressHoldHandlers {
  onPointerDown: (e: React.PointerEvent) => void;
  onContextMenu: (e: React.MouseEvent) => void;
}

/**
 * Reports whether any finger (or the primary mouse button) is down on an
 * element: `onHeld(true)` on the first press, `onHeld(false)` once the last
 * one lifts. The lift is watched on the window, not the element, so a finger
 * that slides off still ends the hold; so do the page losing focus or being
 * hidden, which can swallow the pointerup. Nothing is captured or prevented,
 * so taps on buttons inside the element still click as usual.
 */
export function usePressHold(
  onHeld: (held: boolean) => void,
): PressHoldHandlers {
  const pointers = useRef(new Set<number>());
  const onHeldRef = useRef(onHeld);
  useEffect(() => {
    onHeldRef.current = onHeld;
  });

  const releaseAll = useCallback(() => {
    if (pointers.current.size === 0) return;
    pointers.current.clear();
    onHeldRef.current(false);
  }, []);

  const onLift = useCallback((e: PointerEvent) => {
    if (!pointers.current.delete(e.pointerId)) return;
    if (pointers.current.size === 0) onHeldRef.current(false);
  }, []);

  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) releaseAll();
    };
    window.addEventListener("pointerup", onLift);
    window.addEventListener("pointercancel", onLift);
    window.addEventListener("blur", releaseAll);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("pointerup", onLift);
      window.removeEventListener("pointercancel", onLift);
      window.removeEventListener("blur", releaseAll);
      document.removeEventListener("visibilitychange", onVisibility);
      releaseAll();
    };
  }, [onLift, releaseAll]);

  const onPointerDown = useCallback((e: React.PointerEvent) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const first = pointers.current.size === 0;
    pointers.current.add(e.pointerId);
    if (first) onHeldRef.current(true);
  }, []);

  // A long press would otherwise open the context menu (Android). Only
  // while held, so a right-click on desktop still gets its menu.
  const onContextMenu = useCallback((e: React.MouseEvent) => {
    if (pointers.current.size > 0) e.preventDefault();
  }, []);

  return { onPointerDown, onContextMenu };
}
