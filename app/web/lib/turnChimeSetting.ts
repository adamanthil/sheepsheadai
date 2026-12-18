import { STORAGE_KEYS, localStore } from "./storage";

function read(key: string): boolean | null {
  try {
    const raw = localStore.getItem(key);
    return raw === null ? null : raw === "on";
  } catch {
    return null;
  }
}

/** Whether the chime sounds at ``tableId``: the table's own setting if it
 * has one, else the viewer's last choice at any table, else off. */
export function turnChimeSetting(tableId: string): boolean {
  return (
    read(STORAGE_KEYS.turnChimeAt(tableId)) ??
    read(STORAGE_KEYS.turnChime) ??
    false
  );
}

/** Keep the choice for this table, and as what a table with no setting of
 * its own starts from. */
export function saveTurnChime(tableId: string, on: boolean): void {
  const value = on ? "on" : "off";
  try {
    localStore.setItem(STORAGE_KEYS.turnChimeAt(tableId), value);
    localStore.setItem(STORAGE_KEYS.turnChime, value);
  } catch {
    // Storage unavailable: the choice still holds for this page view.
  }
}
