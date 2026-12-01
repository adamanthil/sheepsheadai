--! Previous: sha1:9e6060e271653bf91cfdc181dc1d25c4470c627a
--! Hash: sha1:2c4966a9ce3b0bea5dd1b220a16db6d9a48de4a7
--! Message: keep each card play's trick played out by the AI

-- A card play's trick, played to its last card by the AI two ways: from
-- the player's card, with the AI playing every seat after it, and from the
-- AI's card the same way. (How it really went is in trick and trick_card.)
-- Each is {"plays": [[seat, card], ...] in playing order, "winner": seat},
-- worked out for this review like policy, and replaced with it. NULL on
-- every other kind of decision, on chosen_finish where the player played
-- the AI's card, and on both for reviews written before they were kept.
ALTER TABLE decision_review
    ADD COLUMN IF NOT EXISTS chosen_finish JSONB,
    ADD COLUMN IF NOT EXISTS model_finish  JSONB;
