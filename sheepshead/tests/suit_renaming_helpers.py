"""Renaming the fail suits, for tests of suit symmetry: clubs, spades and
hearts are interchangeable under the rules, so a game with its fail suits
renamed throughout is the same game. Trump and the under keep their names.
"""

from __future__ import annotations

import itertools

from sheepshead.game import ACTION_IDS, ACTIONS, TRUMP_SET

Renaming = dict[str, str]  # fail suit letter -> its new letter

# Every way of naming the fail suits, the identity first.
FAIL_SUIT_RENAMINGS: tuple[Renaming, ...] = tuple(
    dict(zip("CSH", names)) for names in itertools.permutations("CSH")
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
