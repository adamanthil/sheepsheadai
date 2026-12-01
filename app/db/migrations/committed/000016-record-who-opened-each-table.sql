--! Previous: sha1:2c4966a9ce3b0bea5dd1b220a16db6d9a48de4a7
--! Hash: sha1:27c39305f3dfe8c71b241f218ea4eeebdbe49ddd
--! Message: record who opened each table

-- The player who opened the table: known at creation if they already had
-- a session, else recorded when they took host with the host key. NULL
-- for tables recorded before this was kept, and where nobody took host.
ALTER TABLE game_table
    ADD COLUMN IF NOT EXISTS creator_player_id UUID NULL REFERENCES player(player_id);

CREATE INDEX IF NOT EXISTS game_table_creator_player_id_idx ON game_table (creator_player_id);
