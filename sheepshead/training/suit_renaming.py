"""Renaming the fail suits of a saved game.

Clubs, spades and hearts are interchangeable under the rules: a game played
again with its fail suits renamed throughout is the same game, and whatever
was recorded about it (the policy that acted, a search's scores, the
outcome) holds for the renamed one. A network does not know that, and can
prefer a suit by its name. Training on each saved game under a random
naming every time it is drawn leaves it nothing to prefer
(Suit_Bias_202612 section 7).

``rename_episode`` renames one seat's stored events (``distill_corpus``
rows, targeted or not). Trump, the under, seats and points keep their
values.
"""

from __future__ import annotations

import itertools

import numpy as np

from sheepshead.game import ACTION_IDS, ACTIONS, DECK, DECK_IDS, TRUMP_SET

Renaming = dict[str, str]  # fail suit letter -> its new letter

# Every way of naming the fail suits, the identity first.
FAIL_SUIT_RENAMINGS: tuple[Renaming, ...] = tuple(
    dict(zip("CSH", names)) for names in itertools.permutations("CSH")
)

# The observation fields that hold card ids (0 = none, 1..32 = DECK, 33 = the
# under). ``card_locations`` is indexed by card id instead.
CARD_ID_FIELDS = (
    "hand_ids",
    "trick_card_ids",
    "called_card_id",
    "blind_ids",
    "bury_ids",
    "opp_hand_ids",
    "under_card_id",
)

# The row fields holding one value per legal action, by ascending action id.
PER_ACTION_FIELDS = (
    "anchor_probs",
    "search_q",
    "search_q_var",
    "search_n",
    "search_prior",
    "search_q_s2_centered",
    "search_q_n_obs",
    "search_target",
)


def rename_card(card: str, renaming: Renaming) -> str:
    """``card`` with its fail suit renamed; trump keeps its name."""
    return card if card in TRUMP_SET else card[:-1] + renaming[card[-1]]


def rename_action(action_id: int, renaming: Renaming) -> int:
    """The same action once the fail suits are renamed."""
    words = ACTIONS[action_id - 1].split()
    if words[0] in ("CALL", "BURY", "UNDER", "PLAY") and words[1] != "UNDER":
        words[1] = rename_card(words[1], renaming)
    return ACTION_IDS[" ".join(words)]


def _card_table(renaming: Renaming) -> np.ndarray:
    """Card id -> renamed card id, with none and the under left alone."""
    table = np.arange(len(DECK) + 2, dtype=np.uint8)
    for card in DECK:
        table[DECK_IDS[card]] = DECK_IDS[rename_card(card, renaming)]
    return table


def _key(renaming: Renaming) -> str:
    return "".join(renaming[suit] for suit in "CSH")


_CARDS = {_key(r): _card_table(r) for r in FAIL_SUIT_RENAMINGS}
_ACTIONS = {
    _key(r): [0] + [rename_action(a, r) for a in range(1, len(ACTIONS) + 1)]
    for r in FAIL_SUIT_RENAMINGS
}


def _rename_observation(obs: dict, cards: np.ndarray) -> dict:
    out = dict(obs)
    for name in CARD_ID_FIELDS:
        if name in obs:
            out[name] = cards[obs[name]]
    if "card_locations" in obs:
        locations = np.empty_like(obs["card_locations"])
        locations[cards[1 : len(DECK) + 1] - 1] = obs["card_locations"]
        out["card_locations"] = locations
    return out


def rename_episode(episode: list[dict], renaming: Renaming) -> list[dict]:
    """One seat's events with the fail suits renamed throughout, as new
    events; ``episode`` is untouched."""
    cards, actions = _CARDS[_key(renaming)], _ACTIONS[_key(renaming)]
    out = []
    for event in episode:
        new = dict(event)
        for name in ("state", "oracle_state"):
            if event.get(name) is not None:
                new[name] = _rename_observation(event[name], cards)
        if event["kind"] == "action":
            renamed = [actions[a] for a in sorted(event["valid_actions"])]
            order = sorted(range(len(renamed)), key=renamed.__getitem__)
            new["valid_actions"] = set(renamed)
            new["action"] = actions[event["action"]]
            for name in PER_ACTION_FIELDS:
                if event.get(name) is not None:
                    new[name] = [event[name][i] for i in order]
            if event.get("conv_cs_ids") is not None:
                new["conv_cs_ids"] = sorted(actions[a] for a in event["conv_cs_ids"])
        out.append(new)
    return out
