import { STORAGE_KEYS, localStore } from "./storage";

/** Whether the chime sounds in this browser, at every table. Off until the
 * player turns it on. */
export function turnChimeSetting(): boolean {
  try {
    return localStore.getItem(STORAGE_KEYS.turnChime) === "on";
  } catch {
    return false;
  }
}

export function saveTurnChime(on: boolean): void {
  try {
    localStore.setItem(STORAGE_KEYS.turnChime, on ? "on" : "off");
  } catch {
    // Storage unavailable: the choice still holds for this page view.
  }
}
