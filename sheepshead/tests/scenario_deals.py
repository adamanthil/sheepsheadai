"""The fixed deals of the hand-verified games in core/test_game_scenarios.py,
and the trick scripts that play them out. Each trick's comment is its
hand-computed winner and points; the games' assertions live with the
tests. Shared with every suite that needs a known position.
"""

from sheepshead.tests.game_test_utils import make_game, run_script


def play_trick(game, plays):
    """Script one trick as [(pos, card), ...] in play order."""
    run_script(game, [(pos, f"PLAY {card}") for pos, card in plays])


def scenario_a_after_the_bury():
    """Scenario A's deal once seat 1 has picked, called AC and buried 7C
    and 10D: seat 1 leads the first trick."""
    game = make_game(HANDS_A, BLIND_A)
    run_script(game, [(1, "PICK"), (1, "CALL AC"), (1, "BURY 7C"), (1, "BURY 10D")])
    return game


# Scenario A: called-ace standard game
HANDS_A = [
    ["QC", "QS", "JD", "AD", "10D", "7C"],
    ["AC", "10C", "KC", "JC", "9S", "8S"],
    ["QH", "QD", "JS", "9D", "7S", "KS"],
    ["JH", "8D", "7D", "AS", "10S", "9C"],
    ["AH", "10H", "KH", "9H", "8H", "7H"],
]
BLIND_A = ["KD", "8C"]
TRICKS_A = [
    [(1, "8C"), (2, "AC"), (3, "QD"), (4, "9C"), (5, "7H")],  # P3 trumps, 14
    [(3, "KS"), (4, "AS"), (5, "8H"), (1, "QC"), (2, "9S")],  # P1 trumps, 18
    [(1, "QS"), (2, "JC"), (3, "9D"), (4, "JH"), (5, "9H")],  # P1, 7
    [(1, "AD"), (2, "10C"), (3, "QH"), (4, "8D"), (5, "10H")],  # P3 (QH>AD), 34
    [(3, "JS"), (4, "7D"), (5, "KH"), (1, "KD"), (2, "KC")],  # P3 (JS>KD), 14
    [(3, "7S"), (4, "10S"), (5, "AH"), (1, "JD"), (2, "8S")],  # P1 trumps, 23
]

# Scenario B: under call
HANDS_B = [
    ["QC", "JC", "AD", "10D", "AC", "AS"],
    ["AH", "10H", "KH", "QS", "JS", "7C"],
    ["QH", "QD", "JH", "9H", "8H", "7H"],
    ["10C", "KC", "9C", "8C", "10S", "KS"],
    ["9S", "8S", "7S", "8D", "7D", "JD"],
]
BLIND_B = ["KD", "9D"]
TRICKS_B = [
    # P1 leads the face-down under; hearts are the called suit.
    [(2, "AH"), (3, "9H"), (4, "10S"), (5, "7S")],  # + UNDER lead; P2 wins 31
    [(2, "QS"), (3, "QH"), (4, "10C"), (5, "JD"), (1, "QC")],  # P1, 21
    [(1, "JC"), (2, "JS"), (3, "QD"), (4, "KC"), (5, "8D")],  # P3 (QD>JC), 11
    [(3, "JH"), (4, "9C"), (5, "7D"), (1, "AD"), (2, "10H")],  # P3 (JH>AD), 23
    [(3, "8H"), (4, "8C"), (5, "9S"), (1, "KD"), (2, "KH")],  # P1 trumps, 8
    [(1, "9D"), (2, "7C"), (3, "7H"), (4, "KS"), (5, "8S")],  # P1, 4
]

# Scenario C: called-10
HANDS_C = [
    ["AC", "AS", "AH", "QC", "QS", "JD"],
    ["10H", "KH", "JC", "JS", "9C", "8C"],
    ["QH", "QD", "AD", "10D", "KD", "9H"],
    ["JH", "9D", "10C", "KC", "8H", "7H"],
    ["10S", "KS", "9S", "8S", "7S", "7C"],
]
BLIND_C = ["7D", "8D"]
TRICKS_C = [
    [(1, "AH"), (2, "10H"), (3, "9H"), (4, "8H"), (5, "7S")],  # called 10 wins, 21
    [(2, "KH"), (3, "AD"), (4, "7H"), (5, "7C"), (1, "8D")],  # P3 trumps, 15
    [(3, "QH"), (4, "JH"), (5, "8S"), (1, "QS"), (2, "JC")],  # P1 (QS>QH), 10
    [(1, "QC"), (2, "JS"), (3, "QD"), (4, "9D"), (5, "9S")],  # P1, 8
    [(1, "JD"), (2, "9C"), (3, "10D"), (4, "10C"), (5, "10S")],  # P1 (JD>10D), 32
    [(1, "7D"), (2, "8C"), (3, "KD"), (4, "KC"), (5, "KS")],  # P3 (KD>7D), 12
]

# Scenario K: called King
HANDS_K = [
    ["AC", "AS", "AH", "10C", "10S", "10H"],
    ["KH", "9H", "QS", "JC", "9C", "8D"],
    ["8H", "JS", "JH", "AD", "10D", "KC"],
    ["7H", "QH", "QD", "9D", "KS", "9S"],
    ["JD", "KD", "8C", "7C", "8S", "7S"],
]
BLIND_K = ["QC", "7D"]
TRICKS_K = [
    [(1, "10H"), (2, "KH"), (3, "8H"), (4, "7H"), (5, "7S")],  # called King, 14
    [(2, "9H"), (3, "KC"), (4, "9S"), (5, "8S"), (1, "AH")],  # P1 (re-led), 15
    [(1, "QC"), (2, "8D"), (3, "JS"), (4, "9D"), (5, "KD")],  # P1, 9
    [(1, "7D"), (2, "JC"), (3, "10D"), (4, "QD"), (5, "JD")],  # P4 (QD), 17
    [(4, "KS"), (5, "8C"), (1, "10S"), (2, "9C"), (3, "JH")],  # P3 trumps, 16
    [(3, "AD"), (4, "QH"), (5, "7C"), (1, "10C"), (2, "QS")],  # P2 (QS>QH), 27
]

# Scenario D: leaster
HANDS_D = [
    ["QC", "AC", "10C", "KC", "9C", "8C"],
    ["QS", "AS", "10S", "KS", "9S", "8S"],
    ["QH", "AH", "10H", "KH", "9H", "8H"],
    ["QD", "10D", "KD", "9D", "8D", "7D"],
    ["JC", "JS", "JH", "JD", "7C", "7S"],
]
BLIND_D = ["AD", "7H"]
TRICKS_D = [
    [(1, "AC"), (2, "8S"), (3, "8H"), (4, "7D"), (5, "7C")],  # P4 trumps; +blind
    [(4, "QD"), (5, "JD"), (1, "QC"), (2, "QS"), (3, "QH")],  # P1 (QC), 14
    [(1, "10C"), (2, "9S"), (3, "9H"), (4, "8D"), (5, "7S")],  # P4 trumps, 10
    [(4, "9D"), (5, "JH"), (1, "KC"), (2, "KS"), (3, "KH")],  # P5 (JH>9D), 14
    [(5, "JS"), (1, "9C"), (2, "10S"), (3, "10H"), (4, "KD")],  # P5, 26
    [(5, "JC"), (1, "8C"), (2, "AS"), (3, "AH"), (4, "10D")],  # P5, 34
]

# Scenario E: secret-partner restrictions
HANDS_E = [
    ["QS", "JD", "AD", "10D", "KD", "7C"],
    ["QC", "AC", "10C", "KC", "9C", "8H"],
    ["QH", "QD", "JC", "9S", "8S", "7S"],
    ["JS", "JH", "7D", "AS", "10S", "KS"],
    ["8C", "AH", "10H", "KH", "9H", "7H"],
]
BLIND_E = ["9D", "8D"]

# Scenario JD: JD mode
HANDS_JD = [
    ["QC", "QS", "QH", "QD", "7C", "7S"],
    ["AC", "10C", "KC", "9C", "8C", "AH"],
    ["JD", "JC", "JS", "JH", "10H", "KH"],
    ["AD", "10D", "KD", "9D", "8D", "7D"],
    ["AS", "10S", "KS", "9S", "8S", "9H"],
]
BLIND_JD = ["8H", "7H"]
