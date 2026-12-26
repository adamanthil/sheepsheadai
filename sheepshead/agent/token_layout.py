"""Single source of truth for the encoder token layout.

Base token sequence (19 tokens, emitted by ``CardReasoningEncoder``):
    [context, memory, hand x8, trick x5, blind x2, bury x2]
      index 0    1      2:10     10:15     15:17     17:19

Recall layout (15 tokens; ``observe_picker_memory=False`` encoders, i.e.
the ``perceiver-recall`` family — see agent/observation.py): the same
sequence without the picker-memory bags, so every index up to 15 is
shared and the transformer / readout / GRU weights are layout-agnostic:
    [context, memory, hand x8, trick x5]
      index 0    1      2:10     10:15

Call-token layout (18 tokens; ``CallTokenEncoder``): the recall sequence
plus one slot per fail suit for the cards that can be called, then for the
card that was:
    [context, memory, hand x8, trick x5, call x3]
      index 0    1      2:10     10:15     15:18

The oracle encoder (``OracleCriticEncoder``) extends this with 32
opponent-hand tokens to a 51-token sequence:
    [context, memory, hand x8, trick x5, blind x2, bury x2, opp x32]
      index 0    1      2:10     10:15     15:17     17:19    19:51

Token-type-id embedding uses the same enumeration, plus one extra id
for the call tokens or, in the oracle's own table, its opponent-hand tokens.
"""

CONTEXT_TOKEN = 0
MEMORY_TOKEN = 1
HAND_TOKENS = slice(2, 10)
TRICK_TOKENS = slice(10, 15)
BLIND_TOKENS = slice(15, 17)
BURY_TOKENS = slice(17, 19)
BASE_TOKEN_COUNT = 19
RECALL_TOKEN_COUNT = 15

CALL_TOKENS = slice(15, 18)
CALL_TOKEN_COUNT = 18
# The fail suit each call slot belongs to. At most one card of a suit can be
# called at a time, so a slot names a call; no token says which slot it is in.
CALL_SLOT_SUITS = ("C", "S", "H")

OPPONENT_TOKENS = slice(19, 51)
ORACLE_TOKEN_COUNT = 51

CONTEXT_TYPE_ID = 0
MEMORY_TYPE_ID = 1
HAND_TYPE_ID = 2
TRICK_TYPE_ID = 3
BLIND_TYPE_ID = 4
BURY_TYPE_ID = 5
BASE_TYPE_COUNT = 6

CALL_TYPE_ID = 6
CALL_LAYOUT_TYPE_COUNT = 7

OPPONENT_TYPE_ID = 6
ORACLE_TYPE_COUNT = 7
