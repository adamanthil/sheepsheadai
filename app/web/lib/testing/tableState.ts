import type { PlaceView } from "../places";
import type {
  GameView,
  TableStateMsg,
  TableView,
  ViewerStanding,
} from "../types";

/** Someone playing this hand and the next, with others at the table. */
export const PLAYING: ViewerStanding = {
  now: "playing",
  seat: 1,
  next: "playing",
  aiPlays: false,
  dealtOutNext: false,
  sitOut: "allowed",
  placeHeldFor: null,
  openSeats: [],
};

/** Five human places, the one named `names[i]` in seat i + 1. */
export function placesNamed(names: string[]): PlaceView[] {
  return names.map((name, i) => ({
    place: i + 1,
    occupantId: `c${i + 1}`,
    name,
    isAI: false,
    ownerId: `c${i + 1}`,
    state: i === 4 ? "dealing" : "dealt",
    account: null,
    seat: i + 1,
    leavingAfterHand: false,
    total: 0,
  }));
}

type Overrides = Partial<Omit<TableStateMsg, "view" | "table">> & {
  view?: Partial<GameView>;
  table?: Partial<TableView>;
};

/**
 * A table state message for unit tests: seat 1's view of a called-ace
 * leasters table, at the first pick decision, with the overrides applied.
 */
export function tableState(overrides: Overrides = {}): TableStateMsg {
  const { view, table, ...rest } = overrides;
  return {
    type: "state",
    yourSeat: 1,
    actorSeat: 1,
    moveSeq: 0,
    isHost: true,
    state: {},
    valid_actions: [],
    you: PLAYING,
    ...rest,
    table: {
      id: "t1",
      status: "playing",
      name: "Test table",
      host: "c1",
      resultsHistory: [],
      scoreSegments: [],
      rules: {
        allPassMode: "leasters",
        doubleOnTheBump: true,
        partnerMode: 1,
        tableSize: 5,
      },
      scoreMultiplier: 1,
      passOutCount: 0,
      closingAfterHand: false,
      tableSize: 5,
      waiting: [],
      watching: [],
      places: placesNamed(["You", "Ann", "Bo", "Cy", "Di"]),
      ...table,
    },
    view: {
      hand: ["QC", "JD", "AH", "10S", "9C", "7D"],
      picker: 0,
      partner: 0,
      is_leaster: false,
      current_trick: ["", "", "", "", ""],
      current_trick_index: 0,
      last_trick: null,
      last_trick_winner: null,
      was_trick_just_completed: false,
      is_done: false,
      final: null,
      called_card: null,
      called_card_display: null,
      called_under: false,
      alone: false,
      bury: [],
      under_card: null,
      ...view,
    },
  };
}
