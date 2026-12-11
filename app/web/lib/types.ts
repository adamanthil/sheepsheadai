import type { components, operations } from "./api.gen";

/** REST shapes are generated from the server's OpenAPI schema — regenerate
 * with `npm run gen:api` after changing server/api/schemas.py. */
export type TablePublic = components["schemas"]["TablePublic"];
export type Rules = components["schemas"]["RulesInput"];
export type JoinTableResponse = components["schemas"]["JoinTableResponse"];
export type PlayerPublic = components["schemas"]["PlayerPublic"];
export type AccountPublic = components["schemas"]["AccountPublic"];
export type AccountMe = components["schemas"]["AccountMeResponse"];
export type AccountSession = components["schemas"]["AccountSessionResponse"];
export type AccountStats = components["schemas"]["AccountStatsResponse"];
export type AccountRunningScore =
  components["schemas"]["AccountRunningScoreResponse"];
/** Which hands the account stats count: all, or one partner mode's. */
export type StatsMode = NonNullable<
  NonNullable<
    operations["account_stats_api_account_stats_get"]["parameters"]["query"]
  >["mode"]
>;
export type HandHistory = components["schemas"]["HandHistoryResponse"];
export type HandHistoryRow = components["schemas"]["HandHistoryRow"];
export type HandReview = components["schemas"]["HandReviewResponse"];
export type DecisionReview = components["schemas"]["DecisionReviewOut"];
export type TrickFinish = components["schemas"]["TrickFinish"];
export type HandSeat = components["schemas"]["HandSeat"];
export type AccountReview = components["schemas"]["AccountReviewResponse"];
export type ReviewDifference = components["schemas"]["ReviewDifference"];
export type ReviewPick = components["schemas"]["ReviewPick"];
export type ReviewQueue = components["schemas"]["ReviewQueueResponse"];
export type GameStats = components["schemas"]["GameStatsResponse"];
export type GameStatsWindow = components["schemas"]["GameStatsWindow"];
export type GameStatsDay = components["schemas"]["GameStatsDay"];
export type Leaderboard = components["schemas"]["LeaderboardResponse"];
export type LeaderboardRow = components["schemas"]["LeaderboardRow"];
export type LeaderboardSort = Leaderboard["sort"];
export type LeaderboardBoard = Leaderboard["board"];
export type LeaderboardPeriod = Leaderboard["period"];

export type TableSummary = TablePublic;

export type HandResult = {
  hand?: number;
  /** Doublers stake the hand counted for; the scores already include it. */
  multiplier?: number;
  /** Index into TableView.scoreSegments: the block of hands it was played in. */
  segment?: number;
  /** Per seat: the occupant who finished the hand and the score column
   * (a ScoreSegment column id) the hand counts toward. */
  bySeat?: Record<string, { id: string; column: string; score: number }>;
  sum?: number;
  /** The picker's occupant id; null on a leaster. */
  picker?: string | null;
  /** The dealer's score column. */
  dealer?: string | null;
  /** Columns of the places that sat the hand out. */
  out?: string[];
  /** Columns whose seat the AI played for a player sitting out or away. */
  standIns?: string[];
};

/** A single chat log entry, as sent over the table WebSocket's
 * chat:init / chat:append messages. */
export interface ChatMessage {
  id: string;
  table_id: string;
  type: "player" | "system";
  author: string | null;
  /** The author's client id on player messages; null on system messages. */
  author_id?: string | null;
  /** On a system message, ``author`` is who the event is about (kept out of
   * ``body``); this marks them as an AI. */
  author_is_ai?: boolean;
  body: string;
  timestamp: number;
}

/** The table object inside WebSocket state messages is the same
 * to_public_dict() payload the REST endpoints return. */
export type TableView = TablePublic;
export type ScoreSegment = components["schemas"]["ScoreSegment"];

export type FinalState = {
  mode?: "leaster" | "standard";
  /** Doublers stake the hand was played for; `scores` already includes it. */
  multiplier?: number;
  winner?: number;
  picker?: number;
  partner?: number;
  picker_score?: number;
  defender_score?: number;
  scores?: number[];
  points_taken?: number[];
  /** A leaster's blind, turned over once the hand is done, and the seat
   * whose first trick it went to. */
  blind?: string[];
  blind_winner?: number;
};

/** The per-client game view received in WebSocket state messages. */
export type GameView = {
  hand: string[];
  picker: number;
  partner: number;
  is_leaster: boolean;
  current_trick: string[];
  current_trick_index: number;
  last_trick: string[] | null;
  last_trick_winner: number | null;
  last_trick_points?: number;
  was_trick_just_completed: boolean;
  is_done: boolean;
  final?: FinalState | null;
  called_card: string | null;
  called_card_display: string | null;
  called_under: boolean;
  alone: boolean;
  /** The buried cards. Masked server-side: non-pickers get []. */
  bury?: string[];
  /** The face-down under card, sent only to the picker while they still
   * hold it; null once played and for everyone else. */
  under_card?: string | null;
};

export type TableStateMsg = {
  type: "state";
  table: TableView;
  /** null for a spectator, who gets the public view only. */
  yourSeat: number | null;
  actorSeat: number | null;
  /** Moves applied at the table so far; rises by one with each move. */
  moveSeq?: number;
  isHost: boolean;
  state: {
    play_started?: number;
    is_leaster?: number;
    current_trick?: number;
    picker_rel?: number;
    partner_rel?: number;
    [key: string]: unknown;
  };
  view: GameView;
  valid_actions: number[];
  /** Seconds left on the acting human's turn clock, or null when none runs. */
  turnSecondsLeft?: number | null;
  /** Full length of that turn clock in seconds, or null when none runs. */
  turnSeconds?: number | null;
  /** Where you stand at the table, and what you may do about it. */
  you: ViewerStanding;
};

/** How one player stands at the table, worked out by the server
 * (runtime/table_view.py): the page shows it and never second-guesses it.
 * lib/standing.ts puts it into words. */
export type ViewerStanding = {
  /** This hand. Waiting: no place yet, and wanting one; watching: not. */
  now:
    | "playing"
    | "dealing"
    | "sitting_out"
    | "dealt_out"
    | "away"
    | "waiting"
    | "watching";
  /** The seat your place has this hand, whether you or the AI plays it. */
  seat: number | null;
  /** What the next deal does with you; null when you are not in it. */
  next: "playing" | "dealing" | "sitting_out" | null;
  /** The AI is playing your seat. */
  aiPlays: boolean;
  /** You sit out from the next deal on. */
  dealtOutNext: boolean;
  /** Whether you may ask to: not as the last one in, and not offered at
   * all (null) alone at the table. */
  sitOut: "allowed" | "last_in" | null;
  /** You are in the next hand unless they are back for it. */
  placeHeldFor: string | null;
  /** Seats you may sit down in now. Before the first deal, any the AI
   * holds; during a hand, at most one: your own, if the AI took it over,
   * or the one you are due while waiting for a place. */
  openSeats: number[];
};
