import random

import numpy as np

TRUMP = [
    "QC",
    "QS",
    "QH",
    "QD",
    "JC",
    "JS",
    "JH",
    "JD",
    "AD",
    "10D",
    "KD",
    "9D",
    "8D",
    "7D",
]
FAIL = [
    "AC",
    "10C",
    "KC",
    "9C",
    "8C",
    "7C",
    "AS",
    "10S",
    "KS",
    "9S",
    "8S",
    "7S",
    "AH",
    "10H",
    "KH",
    "9H",
    "8H",
    "7H",
]
DECK = TRUMP + FAIL

# Full display names for cards (code -> full name)
# Used for player-facing messages in chat and callouts
RANK_NAMES = {
    "A": "Ace",
    "K": "King",
    "Q": "Queen",
    "J": "Jack",
    "10": "Ten",
    "9": "Nine",
    "8": "Eight",
    "7": "Seven",
}
SUIT_NAMES = {
    "C": "Clubs",
    "S": "Spades",
    "H": "Hearts",
    "D": "Diamonds",
}

CARD_FULL_NAMES = {}
for card in DECK:
    rank = card[:-1]  # Everything except last character
    suit = card[-1]  # Last character
    rank_name = RANK_NAMES.get(rank, rank)
    suit_name = SUIT_NAMES.get(suit, suit)
    CARD_FULL_NAMES[card] = f"{rank_name} of {suit_name}"

# ---------------------------------------------------------------------------
# Partner-selection modes
#   0 → Standard Jack-of-Diamonds partner
#   1 → Called-Ace / Called-10 partner
# ---------------------------------------------------------------------------
PARTNER_BY_JD = 0
PARTNER_BY_CALLED_ACE = 1
# Valid cards that may be called as partner (fail Aces or 10s)
CALLED_ACES = ["AC", "AS", "AH"]
CALLED_10S = ["10C", "10S", "10H"]
CALLED_PARTNER_CARDS = CALLED_ACES + CALLED_10S
CALLED_KINGS = ["KC", "KS", "KH"]

# Special token for a face-down “under” card when using called-ace variant
UNDER_TOKEN = "UNDER"
UNDER_CARD_ID = 33  # 0 = empty, 1-32 = real cards, 33 = unknown under

# Card-location table (``Player.get_card_locations``): one row per deck card
# (card id - 1) with the columns below. A card is in exactly one location.
CARD_LOCATION_COLUMNS = 5
COL_LOCATION, COL_SEAT, COL_TRICK, COL_ORDER, COL_UNDER = range(CARD_LOCATION_COLUMNS)
(
    LOC_NONE,  # never produced by a real game; padding for partial tables
    LOC_HAND,
    LOC_BLIND,
    LOC_BURY,
    LOC_UNDER,  # the called under, declared and not yet played
    LOC_TRICK,  # on the table in the current trick
    LOC_PLAYED,  # played in an earlier trick
) = range(7)
CARD_LOCATION_COUNT = 7

ACTIONS = [
    "PICK",
    "PASS",
    "ALONE",
    # Opposite action from calling ALONE. Standard Jack of Diamonds partner.
    # Avoids lacking an action for state transition.
    "JD PARTNER",
]

# Add partner call actions
CALL_ACTIONS = [f"CALL {c}" for c in CALLED_PARTNER_CARDS]
UNDER_CALL_ACTIONS = [f"CALL {c} UNDER" for c in ["AC", "AS", "AH"]]
CALL_ACTIONS.extend(UNDER_CALL_ACTIONS)
ACTIONS.extend(CALL_ACTIONS)

# Add UNDER actions for placing a card as an under
UNDER_ACTIONS = [f"UNDER {c}" for c in DECK]
ACTIONS.extend(UNDER_ACTIONS)

# Add bury actions fior all cards
BURY_ACTIONS = [f"BURY {c}" for c in DECK]
ACTIONS.extend(BURY_ACTIONS)

# Add play actions for all cards
PLAY_ACTIONS = [f"PLAY {c}" for c in DECK]
PLAY_ACTIONS.append(f"PLAY {UNDER_TOKEN}")
ACTIONS.extend(PLAY_ACTIONS)

# King calls come last, so every earlier action keeps its id: checkpoints
# and stored corpora name actions by id.
KING_CALL_ACTIONS = [f"CALL {c}" for c in CALLED_KINGS]
CALL_ACTIONS.extend(KING_CALL_ACTIONS)
ACTIONS.extend(KING_CALL_ACTIONS)

# Define dics for quick action lookup
ACTION_LOOKUP = {i + 1: a for i, a in enumerate(ACTIONS)}
ACTION_IDS = {a: i + 1 for i, a in enumerate(ACTIONS)}

# Define deck variables for quick lookup
DECK_IDS = {k: v + 1 for v, k in enumerate(DECK)}

TRUMP_POWER = {k: len(TRUMP) - v for v, k in enumerate(TRUMP)}
FAIL_POWER = {k: len(FAIL) - v for v, k in enumerate(FAIL)}

# O(1) card -> suit / card -> points lookups, built once from DECK. get_card_suit
# and get_card_points run on every trick-winner eval, void check, legal-move scan,
# and state encode; the old `card in TRUMP` list scan and substring-test chain
# showed up directly in profiles. The functions fall back for non-deck tokens
# (UNDER, "") so semantics are identical to the original definitions.
TRUMP_SET = {*TRUMP}
CARD_SUIT = {c: ("T" if c in TRUMP_SET else c[-1]) for c in DECK}
CARD_POINTS = {
    c: (
        11
        if "A" in c
        else 10
        if "10" in c
        else 4
        if "K" in c
        else 3
        if "Q" in c
        else 2
        if "J" in c
        else 0
    )
    for c in DECK
}


# Human-readable name for partner-selection modes
def get_partner_mode_name(partner_mode: int) -> str:
    return "Jack-of-Diamonds" if partner_mode == PARTNER_BY_JD else "Called-Ace"


# The alternating training/eval schedule: even episodes play called-ace.
def get_partner_selection_mode(episode: int) -> int:
    return PARTNER_BY_CALLED_ACE if (episode % 2 == 0) else PARTNER_BY_JD


def get_card_suit(card):
    suit = CARD_SUIT.get(card)
    # Fallback preserves the original `card[-1]` for non-deck tokens (e.g. UNDER).
    return suit if suit is not None else card[-1]


def get_trick_winner(trick, suit, suit_taker=None):
    """The 1-based position in ``trick`` of the card that takes it, ``suit``
    led. ``suit_taker`` (``called_card_takes_suit``) out-ranks every other
    card of the led suit, but not trump."""
    power_list = []
    for card in trick:
        try:
            power = 100 * TRUMP_POWER[card]
        except KeyError:
            if get_card_suit(card) != suit:
                power = 0
            elif card == suit_taker:
                power = len(FAIL_POWER) + 1
            else:
                power = FAIL_POWER[card]
        power_list.append(power)
    return power_list.index(max(power_list)) + 1


def called_card_takes_suit(called_card, called_suit_played, led_suit):
    """The called card when it takes this trick's suit, else None.

    The first time the called suit is led, the called card takes it over
    the suit's other cards unless trumped: a called 10 or King beats the
    ace the picker holds. Afterwards it ranks as usual. For a called ace
    the rule changes nothing, since the ace already tops its suit."""
    if (
        called_card
        and not called_suit_played
        and led_suit == get_card_suit(called_card)
    ):
        return called_card
    return None


def get_card_points(card):
    # Fallback 0 preserves the original behavior for non-deck tokens (UNDER, "").
    return CARD_POINTS.get(card, 0)


def filter_by_suit(hand, suit):
    return [c for c in hand if get_card_suit(c) == suit]


def get_leadable_called_partner_cards(hand, called_card):
    # Filter out other cards in called suit besides the ace
    return [
        c
        for c in hand
        if c == called_card or get_card_suit(c) != get_card_suit(called_card)
    ]


def get_playable_called_picker_cards(hand, called_card):
    # Picker can't fail off called suit (or the called card if they called themselves)
    if len(filter_by_suit(hand, get_card_suit(called_card))) == 1:
        return [c for c in hand if get_card_suit(c) != get_card_suit(called_card)]
    return [c for c in hand if c != called_card]


def get_callable_cards(hand):
    """The partner calls open to a picker holding ``hand`` (blind taken),
    most preferred first, as card names; an under call reads "AS UNDER".

    - A fail ace the picker lacks, of a suit it holds a fail card of.
    - Otherwise an ace it lacks, of a suit it is void in, with an under:
      a card it sets face down to play for that suit.
    - Holding all three aces, a 10 it lacks.
    - Holding all three 10s too, a fail King it lacks. Only two of its
      eight cards are left, so at least one King is always callable.

    A card the picker holds is never callable. Going alone is open
    throughout (``Player.get_valid_actions``)."""
    unheld_aces = [a for a in CALLED_ACES if a not in hand]
    aces = [a for a in unheld_aces if filter_by_suit(hand, get_card_suit(a))]
    if aces:
        return aces
    if unheld_aces:
        return [f"{a} UNDER" for a in unheld_aces]
    tens = [t for t in CALLED_10S if t not in hand]
    if tens:
        return tens
    return [k for k in CALLED_KINGS if k not in hand]


def cards_a_call_proves_held(called_card):
    """The cards the picker must have held to call ``called_card``
    (``get_callable_cards``): every fail ace for a 10, every fail ace and
    10 for a King, nothing for an ace."""
    if called_card in CALLED_10S:
        return list(CALLED_ACES)
    if called_card in CALLED_KINGS:
        return CALLED_ACES + CALLED_10S
    return []


def get_trick_points(trick):
    points = 0
    for card in trick:
        points += get_card_points(card)
    return points


def colorize_card(card):
    if card in TRUMP:
        # Trump cards in yellow
        return f"\033[93m{card}\033[0m"
    return card


def pretty_card_list(card_list):
    return " ".join([colorize_card(c) for c in card_list])


class Game:
    def __init__(
        self,
        double_on_the_bump=True,
        partner_selection_mode=PARTNER_BY_CALLED_ACE,
        picking_player=None,
        picking_hand=None,
        seed=None,
    ):
        # Create local RNG instance for reproducible randomness
        self.rng = random.Random(seed) if seed is not None else random.Random()

        self.partner_mode_flag = partner_selection_mode  # 0 = JD, 1 = Called Ace
        if picking_hand:
            # Remove picking_hand cards from DECK to form the deck
            self.deck = [card for card in DECK if card not in picking_hand]
            if picking_player is None:
                picking_player = self.rng.randint(1, 5)
        else:
            self.deck = DECK[:]
        self.rng.shuffle(self.deck)

        self.last_passed = picking_player - 1 if picking_player else 0
        self.picker = picking_player if picking_player else 0
        self.partner = 0
        self.blind = self.deck[(len(self.deck) - 2) :]
        self.bury = []
        self.picker_chose_partner = False
        self.was_called_suit_played = False
        self.alone_called = False
        self.called_card = None
        self.is_called_under = False  # Whether picker used an under call
        self.under_card = None  # The card that is to be played as an under
        self.play_started = False
        self.is_leaster = False
        self._leaster_winner = None  # cached by get_leaster_winner
        self.players = []
        self.points_taken = [0, 0, 0, 0, 0]  # Sum of all points taken for each player
        # Nested list of all cards played in game so far
        self.history = [
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            ["", "", "", "", ""],
        ]
        self.trick_points = [0, 0, 0, 0, 0, 0]  # Points of each trick
        self.trick_winners = [0, 0, 0, 0, 0, 0]  # Player ID of each trick winner
        self.leaders = [0, 0, 0, 0, 0, 0]  # Player ID of each trick leader
        self.is_double_on_the_bump = double_on_the_bump

        # Internal state variables
        self.last_player = 0  # Position of last player to play a card
        self.leader = 0  # Position of leader this trick
        self.cards_played = 0  # Number of cards played this trick
        self.current_suit = ""
        self.current_trick = 0
        self.was_trick_just_completed = False

        # Setup players and deal
        if picking_hand is not None:
            # Remove blind from deck
            deal_deck = self.deck[:]
            deal_deck = [card for card in deal_deck if card not in self.blind]
            for i in range(5):
                pos = i + 1
                if pos == picking_player:
                    hand = picking_hand[:]
                    hand.extend(self.blind)
                else:
                    hand = self.rng.sample(deal_deck, 6)
                    deal_deck = [card for card in deal_deck if card not in hand]
                self.players.append(Player(self, pos, hand))
        else:
            # Default: deal out first 30 cards in deck in order (last 2 are blind)
            for i in range(5):
                hand = self.deck[i * 6 : i * 6 + 6]
                self.players.append(Player(self, i + 1, hand))

    def play_random(self, verbose=True):
        if verbose:
            print("Playing Sheepshead Randomly!")
            self.print_player_hands()

        card_count = 0
        bury_count = 0
        for player, actions in turns(self):
            action = self.rng.sample(list(actions), 1)[0]

            action_str = ACTION_LOOKUP[action]
            pretty_action_str = action_str

            if action_str in PLAY_ACTIONS:
                card_count += 1

            # Colorize cards in action descriptions
            if verbose and (
                "BURY" in action_str or "PLAY" in action_str or "UNDER" in action_str
            ):
                card = action_str.split()[
                    -1
                ]  # Get the card from "BURY QC" or "PLAY QC"
                colored_card = colorize_card(card)
                pretty_action_str = action_str.replace(card, colored_card)

            if "BURY" in action_str:
                bury_count += 1

            if verbose:
                print(f" -- Player {player.position}: {pretty_action_str}")

            # Print a new line between tricks
            if verbose and (
                card_count == 5 or action_str in BURY_ACTIONS and bury_count == 2
            ):
                print(f"{'-' * 40}")
                card_count = 0

            player.act(action)

        if self.is_leaster:
            if verbose:
                print("Leaster - all players passed!")
                print("Points taken: ", self.points_taken)
            winner = self.get_leaster_winner()
            if verbose:
                print(f"Leaster winner: Player {winner}")
        else:
            if verbose:
                print("Bury: ", self.bury)
                print("Points taken: ", self.points_taken)
                print(
                    f"Game done! Picker score: {self.get_final_picker_points()}  Defenders score: {self.get_final_defender_points()}"
                )

        if verbose:
            scores = [p.get_score() for p in self.players]
            print(f"Scores: {scores}")

    def print_player_hands(
        self, player_names=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5"]
    ):
        for p in self.players:
            print(
                f"{player_names[p.position - 1].ljust(8)}: {pretty_card_list(p.hand)}"
            )
        print(f"Blind: {pretty_card_list(self.blind)}")

    def __str__(self):
        out = ""
        if self.is_leaster:
            out += "Leaster\n"
            out += f"Points taken: {self.points_taken}\n"
            if self.is_done():
                winner = self.get_leaster_winner()
                out += f"Leaster winner: Player {winner}\n"
        else:
            out += f"Picker: {self.picker} - Partner: {self.partner}\n"
            if self.picker:
                out += f"Picking hand: {pretty_card_list(self.get_picker().initial_hand)}\n"
            out += f"Blind: {pretty_card_list(self.blind)}\n"
            out += f"Bury: {pretty_card_list(self.bury)}\n"
            out += f"Points taken: {self.points_taken}\n"
            if self.is_done():
                out += f"Picker score: {self.get_final_picker_points()}  Defenders score: {self.get_final_defender_points()}\n"

        if self.is_done():
            scores = [p.get_score() for p in self.players]
            out += f"Scores: {scores}\n"

        return out

    @property
    def called_suit(self):
        return get_card_suit(self.called_card) if self.called_card else None

    def is_done(self):
        # Game is done when all tricks are played
        return "" not in self.history[5]

    def get_picker(self):
        return self.players[self.picker - 1]

    def get_final_picker_points(self):
        if self.is_done() and not self.is_leaster:
            points = self.points_taken[self.picker - 1]

            # Add partner points
            if not self.alone_called and self.picker != self.partner:
                points += self.points_taken[self.partner - 1]

            # Add bury
            if points:
                points += get_trick_points(self.bury)

            return points
        return False

    def get_final_defender_points(self):
        if self.is_done() and not self.is_leaster:
            points = 0
            for i, taken in enumerate(self.points_taken):
                if i + 1 != self.picker and i + 1 != self.partner:
                    points += taken

            # Add bury if picker got no points
            if not self.get_final_picker_points():
                points += get_trick_points(self.bury)
            return points
        return False

    def get_leaster_winner(self):
        """Returns the player position (1-5) of the winner of a leaster:
        the seat with the fewest points among those that took a trick. A tie
        goes to whichever of the tied seats took the earliest trick, which
        need not be the hand's first trick."""
        if self.is_done() and self.is_leaster:
            if self._leaster_winner is None:
                # Seats that took a trick, in the order of their first one.
                qualified = list(dict.fromkeys(self.trick_winners))
                fewest = min(self.points_taken[seat - 1] for seat in qualified)
                self._leaster_winner = next(
                    seat for seat in qualified if self.points_taken[seat - 1] == fewest
                )
            return self._leaster_winner
        return False

    def _complete_trick_if_done(self):
        if self.cards_played == 5:
            if self.current_trick == 5:
                # Handle buried partner card on final play (JD only)
                if self.partner_mode_flag == PARTNER_BY_JD and "JD" in self.bury:
                    self.partner = self.picker

            trick = self.history[self.current_trick]

            winner = get_trick_winner(
                trick,
                self.current_suit,
                called_card_takes_suit(
                    self.called_card, self.was_called_suit_played, self.current_suit
                ),
            )
            winner_index = winner - 1
            trick_points = get_trick_points(trick)

            # In leaster mode, give blind to winner of first trick
            if self.is_leaster and self.current_trick == 0:
                trick_points += get_trick_points(self.blind)

            # Add under points to trick if it was played
            if self.is_called_under and UNDER_TOKEN in trick:
                trick_points += get_card_points(self.under_card)

            self.trick_points[self.current_trick] = trick_points
            self.trick_winners[self.current_trick] = winner
            self.points_taken[winner_index] += trick_points

            if (
                self.called_card
                and not self.was_called_suit_played
                and self.called_suit == self.current_suit
            ):
                self.was_called_suit_played = True

            if self.current_trick < 5:
                self.leaders[self.current_trick + 1] = winner

            # Next trick must start with winner
            self.leader = winner
            self.last_player = winner - 1
            self.current_suit = ""
            self.cards_played = 0
            self.was_trick_just_completed = True

            self.current_trick += 1
        elif self.was_trick_just_completed:
            self.was_trick_just_completed = False


def turns(game: Game):
    """Every decision of ``game``, in order, until it is done: yields
    ``(player, valid_action_ids)`` and expects the caller to have acted for
    that player (``player.act``) before asking for the next one.

    At most one seat has a legal action at any moment (the bidder, then the
    picker through the bury, then the seat to play), and a seat may act
    several times running (the picker). Seats are scanned in order and a
    seat is stayed on while it has actions, so whoever drives a game through
    here makes the same engine calls in the same order as every other
    driver. What happens around a decision is the caller's: read
    ``game.was_trick_just_completed`` after acting to learn that the action
    closed a trick (``sheepshead.agent.observation.observe_trick_end`` is
    the agents' side of that), and ``break`` to leave a game early."""
    while not game.is_done():
        for player in game.players:
            valid = player.get_valid_action_ids()
            while valid:
                yield player, valid
                valid = player.get_valid_action_ids()


class Player:
    def __init__(self, game, position, hand):
        self.game = game
        self.position = position
        self.initial_hand = hand
        self.hand = hand[:]

    @property
    def picker(self):
        return self.game.picker

    @property
    def partner(self):
        return self.game.partner

    @property
    def last_passed(self):
        return self.game.last_passed

    @property
    def current_trick(self):
        return self.game.current_trick

    @property
    def blind(self):
        return self.game.blind

    @property
    def bury(self):
        return self.game.bury

    @property
    def alone_called(self):
        return self.game.alone_called

    @property
    def play_started(self):
        return self.game.play_started

    @property
    def last_player(self):
        return self.game.last_player

    @property
    def is_picker(self):
        return self.picker == self.position

    @property
    def is_partner(self):
        """If this player has been revealed to be the partner"""
        return self.game.partner == self.position

    @property
    def is_secret_partner(self):
        """If this player is partner, regardless of whether it's been revealed"""
        if self.game.alone_called or self.game.is_leaster:
            return False
        if self.game.partner_mode_flag == PARTNER_BY_JD:
            return "JD" in self.hand
        # Called-Ace variant
        return self.game.called_card in self.hand if self.game.called_card else False

    def get_state_dict(self, trick_index=None):
        """Return a structured observation dict for the acting player.

        All values are integers (np.uint8) or small fixed-size integer arrays.
        Card ids: 0 = PAD/none, 1..32 = real cards, 33 = UNDER.

        Relative seats are with respect to this player: 1=self, 2=LHO, 3=+2, 4=+3, 5=+4.
        Also includes the picker's absolute seat (1..5, 0 until someone picks), so
        later decisions can read how many players passed before the pick. The acting
        player's own seat before play comes from leader_rel: seat 1 leads the first
        trick, so its relative seat places this player relative to the dealer.
        """

        def rel(seat: int | None) -> int:
            if not seat:
                return 0
            return ((seat - self.position) % 5) + 1

        def to_ids(cards, length):
            ids = [DECK_IDS[c] for c in cards]
            ids += [0] * (length - len(ids))
            return np.array(ids[:length], dtype=np.uint8)

        # Header scalars
        partner_mode = np.uint8(self.game.partner_mode_flag)
        is_leaster = np.uint8(1 if self.game.is_leaster else 0)
        play_started = np.uint8(1 if self.game.play_started else 0)
        cur_trick_idx = self.game.current_trick if trick_index is None else trick_index
        current_trick = np.uint8(cur_trick_idx)
        alone_called = np.uint8(1 if self.game.alone_called else 0)
        called_card_id = (
            np.uint8(DECK_IDS[self.game.called_card])
            if self.game.called_card
            else np.uint8(0)
        )
        called_under = np.uint8(
            1 if getattr(self.game, "is_called_under", False) else 0
        )
        picker_rel = np.uint8(rel(self.game.picker))
        partner_rel = np.uint8(rel(self.game.partner) if self.game.partner else 0)
        leader_rel = np.uint8(rel(self.game.leader if self.game.play_started else 1))
        picker_position = np.uint8(self.game.picker if self.game.picker else 0)

        # Sets (fixed sizes)
        hand_ids = to_ids(self.hand, 8)

        # Trick arrays in relative seat order 1..5
        idx = cur_trick_idx
        trick = (
            self.game.history[idx]
            if idx < len(self.game.history)
            else ["" for _ in range(5)]
        )
        trick_card_ids = []
        trick_is_picker = []
        trick_is_partner_known = []
        for r in range(1, 6):
            abs_seat = ((self.position + r - 2) % 5) + 1
            card_str = trick[abs_seat - 1]
            if card_str == UNDER_TOKEN:
                cid = UNDER_CARD_ID
            elif card_str:
                cid = DECK_IDS[card_str]
            else:
                cid = 0
            trick_card_ids.append(cid)
            trick_is_picker.append(1 if abs_seat == self.game.picker else 0)
            trick_is_partner_known.append(
                1 if self.game.partner and abs_seat == self.game.partner else 0
            )

        obs = {
            "partner_mode": partner_mode,
            "is_leaster": is_leaster,
            "play_started": play_started,
            "current_trick": current_trick,
            "alone_called": alone_called,
            "called_card_id": called_card_id,
            "called_under": called_under,
            "picker_rel": picker_rel,
            "partner_rel": partner_rel,
            "leader_rel": leader_rel,
            "picker_position": picker_position,
            "hand_ids": np.array(hand_ids, dtype=np.uint8),
            "trick_card_ids": np.array(trick_card_ids, dtype=np.uint8),
            "trick_is_picker": np.array(trick_is_picker, dtype=np.uint8),
            "trick_is_partner_known": np.array(trick_is_partner_known, dtype=np.uint8),
        }
        return obs

    def get_picker_memory(self):
        """The legacy picker-memory interface: this player's own blind and
        bury as fixed-size id arrays (zeros for everyone but the picker).

        Not part of the observation (``get_state_dict``): a human picker saw
        the blind once and chose the bury, and re-showing both every step is
        the recall violation the ``perceiver-recall`` family removes. Only
        architectures registered before September 2026 consume it, merged in
        by ``sheepshead.agent.observation.observation_for``.
        """
        blind_ids = np.zeros(2, dtype=np.uint8)
        bury_ids = np.zeros(2, dtype=np.uint8)
        if self.is_picker:
            for i, c in enumerate(self.blind[:2]):
                blind_ids[i] = DECK_IDS[c]
            for i, c in enumerate(self.bury[:2]):
                bury_ids[i] = DECK_IDS[c]
        return {"blind_ids": blind_ids, "bury_ids": bury_ids}

    def get_last_trick_state_dict(self):
        last_idx = max(0, self.game.current_trick - 1)
        return self.get_state_dict(trick_index=last_idx)

    def get_oracle_state_dict(self, trick_index=None):
        """Full-information observation for a privileged (oracle) critic.

        Strict superset of ``get_state_dict``: same keys and conventions, plus
        hidden state — every opponent's hand, the true blind/bury (all seats,
        not just the picker), the under card, the secret partner's seat, and
        public points taken, and where every card is now (``card_locations``,
        see ``get_card_locations``). Used only for centralized value
        estimation during training (asymmetric actor-critic); actors never
        see this dict.

        Must be captured at decision time: hands shrink as cards are played.
        """

        def rel(seat: int | None) -> int:
            if not seat:
                return 0
            return ((seat - self.position) % 5) + 1

        def to_ids(cards, length):
            ids = [DECK_IDS[c] for c in cards]
            ids += [0] * (length - len(ids))
            return np.array(ids[:length], dtype=np.uint8)

        obs = self.get_state_dict(trick_index=trick_index)

        # True blind/bury for every seat: the full-information view is the
        # oracle's definition, so the privileged cards are built in here
        # rather than borrowed from the picker-memory interface.
        obs["blind_ids"] = to_ids(self.game.blind, 2)
        obs["bury_ids"] = to_ids(self.game.bury, 2)

        # Opponent hands at relative seats 2..5, padded like hand_ids.
        opp_hand_ids = np.zeros((4, 8), dtype=np.uint8)
        for i, r in enumerate(range(2, 6)):
            abs_seat = ((self.position + r - 2) % 5) + 1
            opp_hand_ids[i] = to_ids(self.game.players[abs_seat - 1].hand, 8)
        obs["opp_hand_ids"] = opp_hand_ids

        obs["under_card_id"] = (
            np.uint8(DECK_IDS[self.game.under_card])
            if self.game.under_card
            else np.uint8(0)
        )

        secret_partner_rel = 0
        for p in self.game.players:
            if p.is_secret_partner:
                secret_partner_rel = rel(p.position)
                break
        obs["secret_partner_rel"] = np.uint8(secret_partner_rel)

        obs["points_taken_rel"] = np.array(
            [
                self.game.points_taken[((self.position + r - 2) % 5)]
                for r in range(1, 6)
            ],
            dtype=np.uint8,
        )
        obs["card_locations"] = self.get_card_locations()
        return obs

    def get_card_locations(self):
        """Where every card is, as this player's oracle sees it: a (32, 5)
        uint8 table indexed by card id - 1 with columns (location, seat,
        trick, order, under).

        ``location`` is a ``LOC_*`` code. ``seat`` is the relative seat (1 =
        this player) holding or having played the card, the picker for the
        bury and a held under, 0 for the blind. ``trick`` is the trick index
        + 1 and ``order`` the position from that trick's leader (1 = led),
        both 0 for a card not yet played. ``under`` marks the called under
        card wherever it is, including after it is played face-down.

        Sources apply in the order blind, bury, held under, hands, played,
        later ones overriding: a picked-up blind card sits in the picker's
        hand and a buried one in the bury; in a leaster the blind stays where
        it is. Together with the full-information observation this is the
        whole public history, so a feed-forward network can read it with no
        recall (Sheepshead_2.0_Plan_202611 section 2).
        """
        game = self.game
        table = np.zeros((len(DECK), CARD_LOCATION_COLUMNS), dtype=np.uint8)

        def rel(seat: int) -> int:
            return ((seat - self.position) % 5) + 1 if seat else 0

        def put(card, location, seat=0, trick=0, order=0):
            table[DECK_IDS[card] - 1, :COL_UNDER] = (location, seat, trick, order)

        picker_rel = rel(game.picker)
        for card in game.blind:
            put(card, LOC_BLIND)
        for card in game.bury:
            put(card, LOC_BURY, picker_rel)
        if game.under_card:
            put(game.under_card, LOC_UNDER, picker_rel)
            table[DECK_IDS[game.under_card] - 1, COL_UNDER] = 1
        for player in game.players:
            for card in player.hand:
                put(card, LOC_HAND, rel(player.position))
        for trick in range(min(game.current_trick, len(game.history) - 1) + 1):
            location = LOC_TRICK if trick == game.current_trick else LOC_PLAYED
            leader = game.leaders[trick]
            for seat, card in enumerate(game.history[trick], start=1):
                if not card:
                    continue
                if card == UNDER_TOKEN:
                    card = game.under_card
                put(card, location, rel(seat), trick + 1, ((seat - leader) % 5) + 1)
        return table

    def get_last_trick_oracle_state_dict(self):
        last_idx = max(0, self.game.current_trick - 1)
        return self.get_oracle_state_dict(trick_index=last_idx)

    def get_valid_actions(self):
        """Get set of valid actions."""

        # No one yet picked, and not our turn
        if not self.picker and not self.game.is_leaster:
            if self.last_passed != self.position - 1:
                return set()
            return set(["PICK", "PASS"])

        # We picked.
        if self.is_picker and not self.play_started:
            if not self.game.picker_chose_partner:
                if self.game.partner_mode_flag == PARTNER_BY_JD:
                    return set(["ALONE", "JD PARTNER"])
                else:
                    actions = set(["ALONE"])
                    actions.update([f"CALL {c}" for c in get_callable_cards(self.hand)])
                    return actions

            if self.game.is_called_under and not self.game.under_card:
                return set([f"UNDER {c}" for c in self.hand])

            # Need to bury.
            if self.game.called_card:
                return set(
                    [
                        f"BURY {c}"
                        for c in get_playable_called_picker_cards(
                            self.hand, self.game.called_card
                        )
                    ]
                )
            else:
                return set([f"BURY {c}" for c in self.hand])

        # Exclude actions when waiting on bury
        if not self.game.is_leaster and len(self.bury) != 2:
            return set()

        # Exclude actions when not our turn
        if self.play_started and self.last_player != self.position - 1:
            return set()

        return self._valid_play_actions()

    def _valid_play_actions(self):
        actions = set()

        # Determine which cards are valid to play
        if self.play_started and self.last_player == self.position - 1:
            if not self.game.current_suit:
                # Start of trick, generally we can play anything
                if (
                    not self.is_partner
                    and self.game.called_card
                    and self.is_secret_partner
                ):
                    actions.update(
                        [
                            f"PLAY {c}"
                            for c in get_leadable_called_partner_cards(
                                self.hand, self.game.called_card
                            )
                        ]
                    )
                else:
                    actions.update([f"PLAY {c}" for c in self.hand])

                if (
                    self.game.is_called_under
                    and self.is_picker
                    and not self.game.was_called_suit_played
                ):
                    actions.update([f"PLAY {UNDER_TOKEN}"])
            else:
                # Follow suit if possible
                cards_in_suit = filter_by_suit(self.hand, self.game.current_suit)
                if self.game.called_card and self.game.called_card in cards_in_suit:
                    # We must play called card when suit is led
                    actions.update([f"PLAY {self.game.called_card}"])
                elif cards_in_suit:
                    actions.update([f"PLAY {c}" for c in cards_in_suit])
                elif (
                    self.game.is_called_under
                    and self.is_picker
                    and not self.game.was_called_suit_played
                    and self.game.current_suit == self.game.called_suit
                ):
                    actions.update([f"PLAY {UNDER_TOKEN}"])
                else:
                    # Can't follow suit
                    if (
                        self.is_picker
                        and self.game.called_card
                        and not self.game.was_called_suit_played
                        and self.game.current_trick < 5
                    ):
                        # Picker can't fail off called suit
                        actions.update(
                            [
                                f"PLAY {c}"
                                for c in get_playable_called_picker_cards(
                                    self.hand, self.game.called_card
                                )
                            ]
                        )
                    elif (
                        self.game.called_card
                        and not self.is_partner
                        and self.is_secret_partner
                        and self.game.current_trick < 5
                    ):
                        # Partner can't fail off called card
                        actions.update(
                            [
                                f"PLAY {c}"
                                for c in self.hand
                                if c != self.game.called_card
                            ]
                        )
                    else:
                        actions.update([f"PLAY {c}" for c in self.hand])
                        if (
                            self.is_picker
                            and self.game.is_called_under
                            and not self.game.was_called_suit_played
                            and self.game.current_trick == 5
                        ):
                            # Allow playing under on final trick even if called suit isn't led
                            actions.update([f"PLAY {UNDER_TOKEN}"])

        return actions

    def get_valid_action_ids(self):
        """Get set of valid action IDs."""
        return set(ACTION_IDS[a] for a in self.get_valid_actions())

    def act(self, action_id):
        if action_id not in self.get_valid_action_ids():
            return False

        action = ACTION_LOOKUP[action_id]

        if action == "PICK":
            self.game.picker = self.position
            self.hand.extend(self.game.blind)

        if action == "PASS":
            self.game.last_passed = self.position

            if self.game.last_passed == 5:
                # Enter leaster mode
                self.game.is_leaster = True
                self.game.play_started = True
                self.game.leader = 1
                self.game.leaders[0] = 1

        if action.startswith("BURY "):
            card = action[5:]
            self.game.bury.append(card)
            self.hand.remove(card)

            if len(self.game.bury) == 2:
                self.game.play_started = True
                self.game.leader = 1
                self.game.leaders[0] = 1

        if action == "ALONE":
            self.game.alone_called = True
            self.game.partner = self.position

        if action.startswith("CALL "):
            parts = action.split()
            called_card = parts[1]

            self.game.called_card = called_card
            self.game.picker_chose_partner = True

            if action in UNDER_CALL_ACTIONS:
                self.game.is_called_under = True

        if action in ("ALONE", "JD PARTNER"):
            self.game.picker_chose_partner = True

        if action in UNDER_ACTIONS:
            parts = action.split()
            under_card = parts[1]
            self.game.under_card = under_card
            self.hand.remove(under_card)

        if action.startswith("PLAY "):
            card = action[5:]

            # Set suit lead if we are the first to play this trick
            if self.game.leader == self.game.last_player + 1:
                if card == UNDER_TOKEN:
                    self.game.current_suit = self.game.called_suit
                else:
                    self.game.current_suit = get_card_suit(card)

            self.game.history[self.current_trick][self.position - 1] = card
            self.game.last_player = self.position
            self.game.cards_played += 1
            if card != UNDER_TOKEN:
                self.hand.remove(card)

            # Reveal partner when the partner card is played
            if not self.game.alone_called:
                if self.game.partner_mode_flag == PARTNER_BY_JD and card == "JD":
                    self.game.partner = self.position
                elif (
                    self.game.partner_mode_flag == PARTNER_BY_CALLED_ACE
                    and card == self.game.called_card
                ):
                    self.game.partner = self.position

            if self.game.last_player == 5:
                self.game.last_player = 0

            self.game._complete_trick_if_done()

        return True

    def get_score(self):
        if self.game.is_done():
            if self.game.is_leaster:
                winner = self.game.get_leaster_winner()
                if winner == self.position:
                    return 4
                return -1
            elif self.game.picker:
                picker_points = self.game.get_final_picker_points()
                defender_points = self.game.get_final_defender_points()
                if picker_points + defender_points != 120:
                    raise Exception(
                        f"Points don't add up to 120! Picker: {picker_points} Defenders: {defender_points}"
                    )
                multiplier = 1
                if picker_points == 120:
                    multiplier = 3
                elif picker_points > 90:
                    multiplier = 2
                elif defender_points == 120:
                    multiplier = -3
                elif defender_points >= 90:
                    multiplier = -2
                elif defender_points >= 60:
                    multiplier = -1

                if multiplier < 0 and self.game.is_double_on_the_bump:
                    multiplier *= 2

                if self.is_picker and self.is_partner:
                    return 4 * multiplier
                if self.is_picker:
                    return 2 * multiplier
                if self.is_partner:
                    return multiplier
                return -1 * multiplier
        return 0


if __name__ == "__main__":
    game = Game()
    game.play_random()
