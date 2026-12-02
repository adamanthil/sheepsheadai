--! Previous: sha1:27c39305f3dfe8c71b241f218ea4eeebdbe49ddd
--! Hash: sha1:b6158934edae476758fa850f5f1b7a6c8bbf8095
--! Message: record table size, places, stand-ins and sit-outs

-- Tables of more than five: five are dealt each hand from up to eight
-- places, the dealer (and those to their right) sitting out in turn, and
-- anyone may deal themselves out (server/runtime/lineup.py, places.py).
-- Enough is kept to tell, hand by hand, how many were at the table, who
-- played and who didn't.

-- How many may sit at the table when the hand was dealt (rules.tableSize).
alter table game add column if not exists table_size smallint not null default 5;
alter table game drop constraint if exists game_table_size_range;
alter table game add constraint game_table_size_range
  check (table_size between 5 and 8);

-- The player whose place dealt; null when it was an AI's. Past five the
-- dealer sits the hand out, so they need not have a game_player row.
alter table game add column if not exists dealer_player_id uuid
  references player(player_id) on delete set null;

-- Which place at the table played the seat: a number 1-8 that stays with a
-- place while it lasts. At five places every place plays every hand, so a
-- seat's place is its position shifted round by the deals since the table's
-- first hand (place = position on the first); a passed-out doublers deal is
-- redealt without passing the deal, so it doesn't shift. Checked against
-- production: everyone carried from hand to hand keeps their place, but for
-- the two who left and sat back down in another seat.
alter table game_player add column if not exists place smallint;
with hand as (
  select
    g.game_id,
    coalesce(
      sum(case when po.passed_out then 0 else 1 end) over (
        partition by g.game_table_id
        order by g.time_created, g.game_id
        rows between unbounded preceding and 1 preceding
      ),
      0
    ) as rotations
  from game g
  cross join lateral (
    select bool_and(gp.score is null) and g.time_closed is not null as passed_out
    from game_player gp
    where gp.game_id = g.game_id
  ) po
)
update game_player gp
set place = 1 + ((gp.position - 1 + hand.rotations) % 5)
from hand
where hand.game_id = gp.game_id and gp.place is null;
alter table game_player alter column place set not null;
alter table game_player drop constraint if exists game_player_game_id_place_unique;
alter table game_player add constraint game_player_game_id_place_unique
  unique (game_id, place);

-- On an AI's row: the player whose place it played while they were dealt
-- out or away at the deal, the hand counting toward their running total at
-- the table (never their account's history or stats, which go by
-- player_id). Only for a player who had played the place before; a seat the
-- AI plays mid-hand for a human keeps the human's player_id instead, with
-- the substitution flags.
alter table game_player add column if not exists stand_in_for_player_id uuid
  references player(player_id) on delete set null;
alter table game_player drop constraint if exists game_player_stand_in_is_ai;
alter table game_player add constraint game_player_stand_in_is_ai
  check (
    stand_in_for_player_id is null
    or (ai_player_id is not null and player_id is null)
  );

-- Everyone at the table who didn't play a seat in the hand, and why:
--   dealing    the dealer, sitting out in turn past five
--   rotation   sitting out in turn, to the dealer's right
--   dealt_out  asked to sit out (Deal me out)
--   away       connection dropped, or moved out by the turn timer
--   watching   at the table with no place (connected)
-- A player whose place the AI played for them is here too, as dealt_out or
-- away. A watcher's rows go with a guest the identity purge removes.
create table if not exists game_sit_out (
  game_id uuid not null references game(game_id),
  player_id uuid not null references player(player_id) on delete cascade,
  -- The player's place; null for a watcher without one.
  place smallint,
  reason text not null check (
    reason in ('dealing', 'rotation', 'dealt_out', 'away', 'watching')
  ),
  primary key (game_id, player_id)
);
create index if not exists game_sit_out_player_id_idx on game_sit_out (player_id);
