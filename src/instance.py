"""Problem instance for the double round-robin tournament scheduling problem.

An instance describes the teams, the venues (halls) they play in, the time
slots of the season, the slots in which every venue is available and the
weights of the objective function.

Notation follows Section 2.1 of our report:
    n teams, G = n(n - 1) games, m = 2 * days time slots,
    game (i, j) is played at the home venue of team i.
"""

SLOTS_PER_DAY = 2          # every day has an early and a late slot
BAND_NAMES = ("early", "late")

DEFAULT_WEIGHTS = {
    "W": 10000,   # one hard violation (H1, H2, H3)
    "w1": 5,      # S1: fewer than min_rest rest days between two games
    "w2": 1,      # S2: difference in rest days of the two opponents
    "w3": 2,      # S3: early/late imbalance of a team
    "w4": 3,      # S4: more than three home (or away) games in a row
    "w5": 4,      # S5: the two games of a pair closer than repeat_gap days
}


class InstanceError(ValueError):
    """Raised when an instance file or a generator parameter is not valid."""


class Instance:
    """A tournament scheduling instance and the lookup tables built from it.

    Attributes set by the user:
        name, team_names, venue_names, venue_of_team, n_days, available,
        min_rest, repeat_gap, rest_cap, weights
    Attributes derived in ``_build_tables`` (used by the algorithms):
        n, n_venues, m, games, G, rev, game_venue, team_games,
        avail_slots, affected
    """

    def __init__(self, name, team_names, venue_names, venue_of_team, n_days,
                 available, min_rest=1, repeat_gap=7, rest_cap=3, weights=None):
        """Store the data, check it and build the lookup tables."""
        self.name = name
        self.team_names = list(team_names)
        self.venue_names = list(venue_names)
        self.venue_of_team = list(venue_of_team)
        self.n_days = int(n_days)
        self.available = [list(map(bool, row)) for row in available]
        self.min_rest = int(min_rest)
        self.repeat_gap = int(repeat_gap)
        self.rest_cap = int(rest_cap)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self._check()
        self._build_tables()

    # ------------------------------------------------------------------
    def _check(self):
        """Validate the raw data and raise InstanceError with a clear message."""
        n = len(self.team_names)
        if n < 4 or n % 2 != 0:
            raise InstanceError("The number of teams must be even and at least 4.")
        if len(set(self.team_names)) != n:
            raise InstanceError("Team names must be different from each other.")
        if not self.venue_names:
            raise InstanceError("At least one venue is needed.")
        if len(self.venue_of_team) != n:
            raise InstanceError("Every team needs exactly one home venue.")
        for v in self.venue_of_team:
            if not isinstance(v, int) or not 0 <= v < len(self.venue_names):
                raise InstanceError("A team refers to a venue that does not exist.")
        if self.n_days < 1:
            raise InstanceError("The season needs at least one day.")
        m = self.n_days * SLOTS_PER_DAY
        if len(self.available) != len(self.venue_names):
            raise InstanceError("The availability table needs one row per venue.")
        for row in self.available:
            if len(row) != m:
                raise InstanceError(
                    "Every availability row needs %d entries (2 per day)." % m)
        if self.min_rest < 0 or self.repeat_gap < 0 or self.rest_cap < 1:
            raise InstanceError("min_rest and repeat_gap cannot be negative.")
        for key in DEFAULT_WEIGHTS:
            if self.weights.get(key, 0) < 0:
                raise InstanceError("Weight %s cannot be negative." % key)
        for v, row in enumerate(self.available):
            home_games = (n - 1) * self.venue_of_team.count(v)
            if home_games and sum(row) == 0:
                raise InstanceError(
                    "Venue %s has home games but no available slot."
                    % self.venue_names[v])

    def _build_tables(self):
        """Build the lists the evaluation function and the operators index into."""
        n = self.n = len(self.team_names)
        self.n_venues = len(self.venue_names)
        self.m = self.n_days * SLOTS_PER_DAY
        self.games = [(i, j) for i in range(n) for j in range(n) if i != j]
        self.G = len(self.games)
        index = {game: g for g, game in enumerate(self.games)}
        # rev[g] is the return game (j, i) of game g = (i, j)
        self.rev = [index[(j, i)] for (i, j) in self.games]
        self.game_venue = [self.venue_of_team[i] for (i, _) in self.games]
        # team_games[t] = list of (game, side); side 0 = t is home, 1 = t is away
        self.team_games = [[] for _ in range(n)]
        for g, (i, j) in enumerate(self.games):
            self.team_games[i].append((g, 0))
            self.team_games[j].append((g, 1))
        # slots in which the venue of game g is open (the domain of gene g)
        venue_slots = [[t for t in range(self.m) if row[t]] for row in self.available]
        self.avail_slots = [venue_slots[v] for v in self.game_venue]
        # games whose S2 term can change when game g moves (share a team with g)
        self.affected = []
        for g, (i, j) in enumerate(self.games):
            seen = []
            for h, _ in self.team_games[i] + self.team_games[j]:
                if h not in seen:
                    seen.append(h)
            self.affected.append(seen)

    # ------------------------------------------------------------------
    def day_of(self, slot):
        """Day index (0-based) of a slot."""
        return slot // SLOTS_PER_DAY

    def band_of(self, slot):
        """0 for the early slot of a day, 1 for the late slot."""
        return slot % SLOTS_PER_DAY

    def slot_label(self, slot):
        """Readable label such as 'Day 5 late'."""
        return "Day %d %s" % (self.day_of(slot) + 1, BAND_NAMES[self.band_of(slot)])

    def game_label(self, g):
        """Readable label such as 'Team A v Team C' (home team first)."""
        i, j = self.games[g]
        return "%s v %s" % (self.team_names[i], self.team_names[j])

    def search_space_log10(self):
        """log10 of the number of slot assignments m^G (domains not reduced)."""
        import math
        return self.G * math.log10(self.m)

    def summary(self):
        """Short multi-line description shown in the GUI and on the command line."""
        shared = sum(1 for v in range(self.n_venues)
                     if self.venue_of_team.count(v) > 1)
        open_share = 100.0 * sum(map(sum, self.available)) / (self.n_venues * self.m)
        lines = [
            "Instance: %s" % self.name,
            "Teams: %d   Games: %d   Venues: %d (%d shared)"
            % (self.n, self.G, self.n_venues, shared),
            "Season: %d days, %d slots (early and late)" % (self.n_days, self.m),
            "Venue availability: %.0f%% of the venue slots are open" % open_share,
            "Min rest days: %d   Min days between the two games of a pair: %d"
            % (self.min_rest, self.repeat_gap),
            "Search space: about 10^%.0f assignments" % self.search_space_log10(),
            "Weights: " + ", ".join("%s=%s" % kv for kv in self.weights.items()),
        ]
        return "\n".join(lines)
