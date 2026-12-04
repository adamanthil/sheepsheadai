// Why the server refused something, as a person would say it. Codes are the
// `detail` of its error responses.
const REFUSALS: Record<string, string> = {
  already_started: "The game has already started",
  client_mismatch: "You’re signed in as someone else in this browser",
  client_not_found: "They have already left",
  client_not_joined: "You’re no longer at this table",
  game_already_started: "The game has already started",
  hand_in_progress: "This hand isn’t over yet",
  host_not_seated: "You need a seat to deal the first hand",
  last_player_in: "Someone has to stay in",
  no_hand_in_play: "That hand is already over",
  not_host: "Only the host can do that",
  not_your_turn: "It isn’t your turn",
  seat_not_open: "That seat isn’t open",
  seat_taken: "Someone else just took that seat",
  server_restarting: "The server is restarting. Try again in a minute",
  table_closing: "The table is closing",
  table_finished: "The table has closed",
  table_not_found: "The table has closed",
  table_too_full: "There are more players than that",
};

/** What to show for a refused request; `failed` says what didn't happen,
 * for a reason that needs no words of its own. */
export function refusalText(detail: unknown, failed: string): string {
  return (typeof detail === "string" && REFUSALS[detail]) || failed;
}
