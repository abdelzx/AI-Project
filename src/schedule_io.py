"""Reading, writing and displaying schedules.

A schedule file stores one row per game (home team, away team, venue, day,
early/late).  CSV is meant for spreadsheets, JSON keeps the metrics as well.
"""

import csv
import json

from instance import BAND_NAMES, SLOTS_PER_DAY


class ScheduleError(ValueError):
    """Raised when a schedule file cannot be used with the current instance."""


def schedule_rows(inst, slots):
    """One dictionary per game, sorted by time."""
    rows = []
    for g, slot in enumerate(slots):
        i, j = inst.games[g]
        rows.append({
            "day": inst.day_of(slot) + 1,
            "time": BAND_NAMES[inst.band_of(slot)],
            "home": inst.team_names[i],
            "away": inst.team_names[j],
            "venue": inst.venue_names[inst.game_venue[g]],
        })
    rows.sort(key=lambda r: (r["day"], r["time"], r["venue"]))
    return rows


def save_schedule_csv(inst, slots, path):
    """Write the schedule as a CSV file with a header row."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["day", "time", "home", "away", "venue"])
        writer.writeheader()
        writer.writerows(schedule_rows(inst, slots))


def save_schedule_json(inst, slots, path, info=None):
    """Write the schedule and optional run information (algorithm, f, ...) as JSON."""
    data = {"instance": inst.name, "games": schedule_rows(inst, slots)}
    if info:
        data["info"] = info
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_schedule(inst, path):
    """Read a schedule file (CSV or JSON) and return the slot of every game.

    Raises ScheduleError when a team is unknown, a game is missing or listed
    twice, or a day or time is outside the season.
    """
    try:
        if str(path).lower().endswith(".json"):
            with open(path, "r", encoding="utf-8") as handle:
                rows = json.load(handle)["games"]
        else:
            with open(path, "r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ScheduleError("Could not read the schedule file: %s" % err)
    team_index = {name: t for t, name in enumerate(inst.team_names)}
    game_index = {game: g for g, game in enumerate(inst.games)}
    slots = [None] * inst.G
    for number, row in enumerate(rows, 1):
        try:
            home, away = team_index[row["home"]], team_index[row["away"]]
            day = int(row["day"])
            band = BAND_NAMES.index(str(row["time"]).strip().lower())
        except (KeyError, ValueError, TypeError):
            raise ScheduleError("Row %d of the schedule file is not valid." % number)
        if (home, away) not in game_index:
            raise ScheduleError("Row %d: a team cannot play itself." % number)
        if not 1 <= day <= inst.n_days:
            raise ScheduleError("Row %d: day %d is outside the season (1 to %d)."
                                % (number, day, inst.n_days))
        g = game_index[(home, away)]
        if slots[g] is not None:
            raise ScheduleError("The game %s is listed twice." % inst.game_label(g))
        slots[g] = (day - 1) * SLOTS_PER_DAY + band
    missing = [g for g in range(inst.G) if slots[g] is None]
    if missing:
        raise ScheduleError("%d game(s) are missing, for example %s."
                            % (len(missing), inst.game_label(missing[0])))
    return slots


def venue_calendar(inst, slots):
    """Calendar grid: grid[venue][slot] = list of games in that venue and slot.

    Games that are not placed yet (slot None) are left out, which lets the GUI
    draw the schedule while the greedy constructor is still filling it.
    """
    grid = [[[] for _ in range(inst.m)] for _ in range(inst.n_venues)]
    for g, slot in enumerate(slots):
        if slot is not None and slot >= 0:
            grid[inst.game_venue[g]][slot].append(g)
    return grid


def team_table(inst, slots, team):
    """Games of one team in time order, with the rest days before each game.

    Returns a list of dictionaries with the keys day, time, opponent, where
    (Home/Away), venue and rest ("-" for the first game).
    """
    rows = []
    games = sorted((slots[g], g, side) for g, side in inst.team_games[team])
    prev_day = None
    for slot, g, side in games:
        i, j = inst.games[g]
        day = inst.day_of(slot)
        rows.append({
            "day": day + 1,
            "time": BAND_NAMES[inst.band_of(slot)],
            "opponent": inst.team_names[j if side == 0 else i],
            "where": "Home" if side == 0 else "Away",
            "venue": inst.venue_names[inst.game_venue[g]],
            "rest": "-" if prev_day is None else str(max(day - prev_day - 1, 0)),
        })
        prev_day = day
    return rows


def team_code(inst, team):
    """Short team code for calendar cells: A, B, ... or the team number."""
    name = inst.team_names[team]
    return name[5:] if name.startswith("Team ") else name[:3]


def calendar_text(inst, slots):
    """Venue calendar as plain text (used by the command line)."""
    grid = venue_calendar(inst, slots)
    lines = []
    for v, row in enumerate(grid):
        lines.append(inst.venue_names[v])
        for slot, games in enumerate(row):
            if games:
                text = ", ".join("%s-%s" % (team_code(inst, inst.games[g][0]),
                                            team_code(inst, inst.games[g][1]))
                                 for g in games)
                lines.append("  %-13s %s" % (inst.slot_label(slot), text))
    return "\n".join(lines)


def team_text(inst, slots, team):
    """Table of one team as plain text (used by the command line)."""
    lines = ["%s" % inst.team_names[team],
             "  day  time   where  opponent   venue     rest days before"]
    for row in team_table(inst, slots, team):
        lines.append("  %3d  %-5s  %-5s  %-9s  %-8s  %s" % (
            row["day"], row["time"], row["where"], row["opponent"],
            row["venue"], row["rest"]))
    return "\n".join(lines)
