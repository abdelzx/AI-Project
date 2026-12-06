"""Graphical user interface (PyQt6).

Four tabs follow the order in which the tool is used:
    1. Instance   enter the problem parameters, or load an instance file
    2. Solve      choose an algorithm, set its parameters and watch the run
    3. Schedule   look at the solution, check its violations, export it
    4. Compare    run the algorithms side by side and export the results

The algorithms run in a worker thread so the window stays responsive and a
run can be stopped.
"""

import os
import time

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QPainter
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

import plots
from experiments import (compare_algorithms, write_runs_csv, write_summary_csv,
                         write_times_csv)
from fitness import (CONSTRAINT_TEXT, HARD_KEYS, SOFT_KEYS, describe_violations,
                     evaluate)
from instance import (DEFAULT_WEIGHTS, InstanceError, generate_instance,
                      load_instance, save_instance)
from schedule_io import (ScheduleError, load_schedule, save_schedule_csv,
                         save_schedule_json, team_code, team_table, venue_calendar)
from solver import DEFAULTS, FULL_NAMES, run_algorithm

WEIGHT_OF = {"h1": "W", "h2": "W", "h3": "W", "s1": "w1", "s2": "w2",
             "s3": "w3", "s4": "w4", "s5": "w5"}


# ----------------------------------------------------------------------
# Worker threads
# ----------------------------------------------------------------------
class SolveWorker(QThread):
    """Runs one algorithm in the background and reports its progress."""

    progress = pyqtSignal(float, int, float, list, float)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, inst, algorithm, params, seed):
        """Remember what to run; the run itself starts with start()."""
        super().__init__()
        self.inst, self.algorithm, self.params, self.seed = inst, algorithm, params, seed
        self._stop = False
        self._last_emit = 0.0

    def stop(self):
        """Ask the run to end after the current generation."""
        self._stop = True

    def _on_progress(self, evals, generation, best_f, best_slots, mean_f):
        """Forward the progress of the algorithm to the window, at most about 12 times a second."""
        now = time.perf_counter()
        if now - self._last_emit >= 0.08:          # at most ~12 updates a second
            self._last_emit = now
            self.progress.emit(float(evals), generation, float(best_f),
                               list(best_slots), float(mean_f))

    def run(self):
        """Thread body: run the algorithm and emit done or failed."""
        try:
            result = run_algorithm(self.algorithm, self.inst, self.params, self.seed,
                                   self._on_progress, lambda: self._stop)
            self.done.emit(result)
        except Exception as err:                   # shown to the user, not hidden
            self.failed.emit(str(err))


class CompareWorker(QThread):
    """Runs the comparison (several runs of several algorithms) in the background."""

    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, inst, algorithms, runs, seed, params_by_alg):
        """Remember the comparison to run."""
        super().__init__()
        self.inst, self.algorithms, self.runs = inst, algorithms, runs
        self.seed, self.params_by_alg = seed, params_by_alg
        self._stop = False

    def stop(self):
        """Ask the comparison to end after the current generation."""
        self._stop = True

    def run(self):
        """Thread body: run the comparison and emit done or failed."""
        try:
            result = compare_algorithms(
                self.inst, self.algorithms, self.runs, self.seed, self.params_by_alg,
                on_run=lambda k, total, row: self.progress.emit(
                    k, total, "%s seed %d: f = %d" % (row["algorithm"], row["seed"], row["f"])),
                should_stop=lambda: self._stop)
            self.done.emit(result)
        except Exception as err:
            self.failed.emit(str(err))


# ----------------------------------------------------------------------
# Small widgets
# ----------------------------------------------------------------------
class PlotCanvas(FigureCanvasQTAgg):
    """A matplotlib figure inside the window.

    The canvas keeps one figure and the functions of plots.py draw into it,
    so the plot always fills the widget, also on screens with scaling.
    """

    def __init__(self, width=5.0, height=3.2):
        """Create the canvas with an empty figure."""
        super().__init__(Figure(figsize=(width, height), dpi=100))
        self.setMinimumHeight(220)

    def plot(self, function, *args, **kwargs):
        """Call a function of plots.py so that it draws into this canvas."""
        function(*args, fig=self.figure, **kwargs)
        self.refresh()

    def refresh(self):
        """Fit the plot into the widget and redraw it."""
        try:
            self.figure.tight_layout()
        except ValueError:
            pass                      # widget still too small to lay out
        self.draw_idle()

    def resizeEvent(self, event):
        """Redo the layout of the plot when the widget changes its size."""
        super().resizeEvent(event)
        self.refresh()


class CalendarView(QWidget):
    """Live picture of a schedule: one row per venue, one column per day.

    Each day is split into an early (top) and a late (bottom) half.
        grey   the venue is closed          white  open and free
        blue   one game                     red    a hard violation
    """

    COLORS = {"closed": QColor("#d9d9d9"), "free": QColor("#ffffff"),
              "game": QColor("#257de0"), "clash": QColor("#dc3c3d")}

    def __init__(self):
        """Create an empty view."""
        super().__init__()
        self.inst = None
        self.slots = None
        self.setMinimumHeight(170)

    def set_schedule(self, inst, slots):
        """Show a schedule (slots may be None to show only the opening times)."""
        self.inst, self.slots = inst, slots
        self.update()

    def paintEvent(self, event):
        """Draw the grid of venues and days."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        inst = self.inst
        if inst is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "The schedule appears here during a run.")
            return
        left, top = 58, 16
        width = max(1, self.width() - left - 6)
        height = max(1, self.height() - top - 6)
        cell_w = width / inst.n_days
        row_h = height / inst.n_venues
        painter.setPen(QColor("#666666"))
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        step = 5 if inst.n_days <= 60 else 10
        for day in range(0, inst.n_days, step):
            painter.drawText(int(left + day * cell_w), 11, "d%d" % (day + 1))
        grid = venue_calendar(inst, self.slots) if self.slots else None
        clash_days = self._team_clashes() if self.slots else set()
        for v in range(inst.n_venues):
            y = top + v * row_h
            painter.setPen(QColor("#666666"))
            painter.drawText(2, int(y + row_h * 0.7), inst.venue_names[v])
            for slot in range(inst.m):
                day, band = slot // 2, slot % 2
                games = grid[v][slot] if grid else []
                if not games:
                    key = "free" if inst.available[v][slot] else "closed"
                elif (len(games) > 1 or not inst.available[v][slot]
                      or any((g, day) in clash_days for g in games)):
                    key = "clash"
                else:
                    key = "game"
                x = left + day * cell_w
                painter.fillRect(int(x), int(y + band * row_h / 2),
                                 max(1, int(cell_w) - 1), max(1, int(row_h / 2) - 1),
                                 self.COLORS[key])

    def _team_clashes(self):
        """(game, day) pairs in which one of the teams plays twice on that day."""
        inst = self.inst
        seen = {}
        for g, slot in enumerate(self.slots):
            if slot is None or slot < 0:
                continue
            for team in inst.games[g]:
                seen.setdefault((team, slot // 2), []).append(g)
        clashes = set()
        for (team, day), games in seen.items():
            if len(games) > 1:
                clashes.update((g, day) for g in games)
        return clashes


def make_table(headers, stretch_last=True):
    """Read-only table with the given column titles."""
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setStretchLastSection(stretch_last)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setDefaultSectionSize(23)
    return table


def fill_table(table, rows):
    """Put a list of rows (lists of values) into a table."""
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            if isinstance(value, (int, float)):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()


# ----------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    """The application window with the four tabs."""

    def __init__(self):
        """Build the window with its four tabs and the menu."""
        super().__init__()
        self.setWindowTitle("Sports Tournament Scheduling - GA and MA (Group 35, Project 11)")
        self.resize(1180, 760)
        self.inst = None            # current instance
        self.result = None          # last RunResult shown in the Schedule tab
        self.shown_slots = None     # schedule shown in the Schedule tab
        self.shown_title = ""
        self.compare_result = None
        self.worker = None
        self.curve_x, self.curve_y = [], []
        # every algorithm keeps its own parameter values (budget and seed are shared)
        self.alg_params = {name: {k: v for k, v in DEFAULTS[name].items() if k != "budget"}
                           for name in ("GA", "MA")}
        self.current_alg = "MA"

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_instance_tab(), "1. Instance")
        self.tabs.addTab(self._build_solve_tab(), "2. Solve")
        self.tabs.addTab(self._build_schedule_tab(), "3. Schedule")
        self.tabs.addTab(self._build_compare_tab(), "4. Compare")
        self._build_menu()
        self.statusBar().showMessage("Generate or load an instance to start.")
        self._load_fields("MA")
        self._algorithm_changed()
        self.tabs.currentChanged.connect(lambda _: self._update_compare_note())

    # -- helpers ---------------------------------------------------------
    def error(self, text):
        """Show an error message box."""
        QMessageBox.warning(self, "Problem", text)

    def info(self, text):
        """Show an information message box."""
        QMessageBox.information(self, "Done", text)

    def need_instance(self):
        """True if there is an instance; otherwise tell the user what to do."""
        if self.inst is None:
            self.error("There is no instance yet. Generate one or load a file "
                       "in the Instance tab first.")
            self.tabs.setCurrentIndex(0)
            return False
        return True

    def busy(self):
        """True while a run is going on (and tell the user)."""
        if self.worker is not None and self.worker.isRunning():
            self.error("A run is still going on. Wait for it to finish or press Stop.")
            return True
        return False

    def _build_menu(self):
        """Create the File and Help menus."""
        menu = self.menuBar().addMenu("File")
        for text, slot in (("Load instance...", self.load_instance_dialog),
                           ("Save instance...", self.save_instance_dialog),
                           ("Export schedule (CSV)...", lambda: self.export_schedule("csv")),
                           ("Export schedule (JSON)...", lambda: self.export_schedule("json")),
                           ("Exit", self.close)):
            action = QAction(text, self)
            action.triggered.connect(slot)
            menu.addAction(action)
        help_menu = self.menuBar().addMenu("Help")
        about = QAction("About", self)
        about.triggered.connect(lambda: QMessageBox.information(
            self, "About",
            "Sports tournament scheduling with a genetic and a memetic algorithm.\n"
            "26CSCI05I Logic and Artificial Intelligence, Group 35, Project 11.\n\n"
            "See UserManual.pdf for a description of every feature."))
        help_menu.addAction(about)

    # -- tab 1: instance --------------------------------------------------
    def _build_instance_tab(self):
        """Create the widgets of the Instance tab."""
        page = QWidget()
        layout = QHBoxLayout(page)
        left = QVBoxLayout()

        box = QGroupBox("Generate an instance")
        form = QFormLayout(box)
        self.sp_teams = QSpinBox(); self.sp_teams.setRange(4, 40)
        self.sp_teams.setSingleStep(2); self.sp_teams.setValue(8)
        self.sp_venues = QSpinBox(); self.sp_venues.setRange(1, 40); self.sp_venues.setValue(6)
        self.sp_days = QSpinBox(); self.sp_days.setRange(2, 400); self.sp_days.setValue(35)
        self.sp_avail = QSpinBox(); self.sp_avail.setRange(5, 100)
        self.sp_avail.setValue(50); self.sp_avail.setSuffix(" %")
        self.sp_rest = QSpinBox(); self.sp_rest.setRange(0, 7); self.sp_rest.setValue(1)
        self.sp_gap = QSpinBox(); self.sp_gap.setRange(0, 60); self.sp_gap.setValue(7)
        self.sp_iseed = QSpinBox(); self.sp_iseed.setRange(0, 999999); self.sp_iseed.setValue(1)
        self.sp_teams.setToolTip("Even number of teams. Every pair plays twice (home and away).")
        self.sp_venues.setToolTip("Fewer venues than teams means some teams share a hall.")
        self.sp_days.setToolTip("Length of the season. Every day has an early and a late slot.")
        self.sp_avail.setToolTip("Chance that a venue is open in a slot.")
        form.addRow("Number of teams (even):", self.sp_teams)
        form.addRow("Number of venues:", self.sp_venues)
        form.addRow("Season length (days):", self.sp_days)
        form.addRow("Venue availability:", self.sp_avail)
        form.addRow("Min rest days between games (S1):", self.sp_rest)
        form.addRow("Min days before return game (S5):", self.sp_gap)
        form.addRow("Random seed:", self.sp_iseed)
        self.sp_teams.valueChanged.connect(self._teams_changed)
        btn_generate = QPushButton("Generate instance")
        btn_generate.clicked.connect(self.generate_instance_clicked)
        form.addRow(btn_generate)
        left.addWidget(box)

        wbox = QGroupBox("Weights of the objective function")
        wform = QFormLayout(wbox)
        self.weight_boxes = {}
        labels = {"W": "W  hard violation (H1-H3):", "w1": "w1  too little rest (S1):",
                  "w2": "w2  rest difference (S2):", "w3": "w3  early/late balance (S3):",
                  "w4": "w4  home/away run (S4):", "w5": "w5  return game too soon (S5):"}
        for key, text in labels.items():
            spin = QSpinBox(); spin.setRange(0, 1000000); spin.setValue(DEFAULT_WEIGHTS[key])
            self.weight_boxes[key] = spin
            wform.addRow(text, spin)
        left.addWidget(wbox)

        row = QHBoxLayout()
        btn_load = QPushButton("Load instance (JSON)...")
        btn_load.clicked.connect(self.load_instance_dialog)
        btn_save = QPushButton("Save instance (JSON)...")
        btn_save.clicked.connect(self.save_instance_dialog)
        row.addWidget(btn_load); row.addWidget(btn_save)
        left.addLayout(row)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Current instance"))
        self.txt_instance = QPlainTextEdit(); self.txt_instance.setReadOnly(True)
        self.txt_instance.setPlaceholderText("No instance yet.")
        self.txt_instance.setMaximumHeight(170)
        right.addWidget(self.txt_instance)
        right.addWidget(QLabel("Teams and their home venues"))
        self.tbl_teams = make_table(["Team", "Home venue", "Shares the venue with"])
        right.addWidget(self.tbl_teams, 1)
        right.addWidget(QLabel("Venue availability (grey = closed, white = open; "
                               "top half early, bottom half late)"))
        self.cal_instance = CalendarView()
        right.addWidget(self.cal_instance, 1)

        holder = QWidget(); holder.setLayout(left); holder.setMaximumWidth(400)
        layout.addWidget(holder)
        layout.addLayout(right, 1)
        return page

    def _teams_changed(self, n):
        """Suggest venues and days when the number of teams changes."""
        self.sp_venues.setValue(max(1, (3 * n) // 4))
        self.sp_days.setValue(5 * (n - 1))

    def generate_instance_clicked(self):
        """Check the form, generate an instance and show it."""
        if self.busy():
            return
        n = self.sp_teams.value()
        if n % 2:
            self.error("The number of teams must be even. %d was entered." % n)
            return
        if self.sp_venues.value() > n:
            self.error("There cannot be more venues than teams.")
            return
        weights = {key: box.value() for key, box in self.weight_boxes.items()}
        try:
            inst = generate_instance(
                n, self.sp_venues.value(), self.sp_days.value(),
                self.sp_avail.value() / 100.0, self.sp_iseed.value(),
                self.sp_rest.value(), self.sp_gap.value(), weights)
        except InstanceError as err:
            self.error(str(err))
            return
        self.set_instance(inst)

    def load_instance_dialog(self):
        """Ask for an instance file and load it."""
        if self.busy():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load instance", "",
                                              "Instance files (*.json)")
        if path:
            self.load_instance_file(path)

    def load_instance_file(self, path):
        """Load an instance file and show it (also used by the tests)."""
        try:
            self.set_instance(load_instance(path))
        except InstanceError as err:
            self.error("The instance could not be loaded.\n\n%s" % err)

    def save_instance_dialog(self):
        """Ask for a file name and save the current instance."""
        if not self.need_instance():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save instance",
                                              self.inst.name + ".json",
                                              "Instance files (*.json)")
        if path:
            try:
                save_instance(self.inst, path)
                self.statusBar().showMessage("Instance saved to %s" % path)
            except OSError as err:
                self.error("The file could not be written.\n\n%s" % err)

    def set_instance(self, inst):
        """Make an instance the current one and reset everything that depends on it."""
        self.inst = inst
        self.result = None
        self.shown_slots = None
        self.compare_result = None
        self.txt_instance.setPlainText(inst.summary())
        rows = []
        for t, name in enumerate(inst.team_names):
            v = inst.venue_of_team[t]
            others = [inst.team_names[o] for o in range(inst.n)
                      if o != t and inst.venue_of_team[o] == v]
            rows.append([name, inst.venue_names[v], ", ".join(others) or "-"])
        fill_table(self.tbl_teams, rows)
        self.cal_instance.set_schedule(inst, None)
        self.cal_live.set_schedule(inst, None)
        for key, box in self.weight_boxes.items():
            box.setValue(inst.weights[key])
        for stored in self.alg_params.values():
            stored["mutation_rate"] = 1.0 / inst.G
        self.sp_pm.setValue(1.0 / inst.G)
        self.lbl_pm_hint.setText("1/G = %.5f for this instance" % (1.0 / inst.G))
        self._reset_solve_view()
        self._show_schedule(None, "")
        self._clear_compare()
        self.statusBar().showMessage(
            "Instance %s: %d teams, %d games, %d slots." % (inst.name, inst.n, inst.G, inst.m))

    # -- tab 2: solve -------------------------------------------------------
    def _build_solve_tab(self):
        """Create the widgets of the Solve tab."""
        page = QWidget()
        layout = QHBoxLayout(page)
        left = QVBoxLayout()

        box = QGroupBox("Algorithm")
        form = QFormLayout(box)
        self.cb_algorithm = QComboBox()
        for key in ("Greedy", "GA", "MA"):
            self.cb_algorithm.addItem(FULL_NAMES[key], key)
        self.cb_algorithm.setCurrentIndex(2)
        self.cb_algorithm.currentIndexChanged.connect(self._algorithm_changed)
        form.addRow("Algorithm to run:", self.cb_algorithm)
        left.addWidget(box)

        rbox = QGroupBox("Run settings (the same for every algorithm)")
        form = QFormLayout(rbox)
        self.sp_budget = QSpinBox(); self.sp_budget.setRange(100, 100000000)
        self.sp_budget.setSingleStep(10000); self.sp_budget.setValue(60000)
        self.sp_budget.setToolTip("The run stops after this many fitness evaluations.")
        self.sp_seed = QSpinBox(); self.sp_seed.setRange(0, 999999); self.sp_seed.setValue(1)
        self.sp_seed.setToolTip("The same seed gives the same run again.")
        form.addRow("Budget B (fitness evaluations):", self.sp_budget)
        form.addRow("Random seed:", self.sp_seed)
        left.addWidget(rbox)

        self.box_ga = QGroupBox("Genetic parameters")
        form = QFormLayout(self.box_ga)
        self.sp_pop = QSpinBox(); self.sp_pop.setRange(1, 2000); self.sp_pop.setValue(10)
        self.sp_pc = QDoubleSpinBox(); self.sp_pc.setRange(0.0, 1.0)
        self.sp_pc.setSingleStep(0.05); self.sp_pc.setValue(0.9)
        self.sp_pm = QDoubleSpinBox(); self.sp_pm.setDecimals(5); self.sp_pm.setRange(0.0, 1.0)
        self.sp_pm.setSingleStep(0.001); self.sp_pm.setValue(0.01786)
        self.lbl_pm_hint = QLabel("1/G is filled in when an instance is set")
        self.sp_elite = QSpinBox(); self.sp_elite.setRange(0, 100); self.sp_elite.setValue(2)
        form.addRow("Population size P:", self.sp_pop)
        form.addRow("Crossover rate pc:", self.sp_pc)
        form.addRow("Mutation rate per gene pm:", self.sp_pm)
        form.addRow("", self.lbl_pm_hint)
        form.addRow("Elite size E:", self.sp_elite)
        left.addWidget(self.box_ga)

        self.box_ma = QGroupBox("Local search parameters (MA only)")
        form = QFormLayout(self.box_ma)
        self.sp_ls_rate = QDoubleSpinBox(); self.sp_ls_rate.setRange(0.0, 1.0)
        self.sp_ls_rate.setSingleStep(0.05); self.sp_ls_rate.setValue(1.0)
        self.sp_ls_steps = QSpinBox(); self.sp_ls_steps.setRange(0, 1000); self.sp_ls_steps.setValue(10)
        self.sp_ls_sample = QSpinBox(); self.sp_ls_sample.setRange(0, 1000); self.sp_ls_sample.setValue(0)
        self.sp_ls_sample.setSpecialValueText("all open slots")
        self.cb_ls_cost = QComboBox()
        self.cb_ls_cost.addItem("2/n of an evaluation per tried slot", "partial")
        self.cb_ls_cost.addItem("1 evaluation per tried slot", "full")
        form.addRow("Local search rate pLS:", self.sp_ls_rate)
        form.addRow("Local search steps L:", self.sp_ls_steps)
        form.addRow("Slots tried per game q:", self.sp_ls_sample)
        form.addRow("Budget charge:", self.cb_ls_cost)
        left.addWidget(self.box_ma)

        row = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_run.clicked.connect(self.run_clicked)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_clicked)
        self.btn_defaults = QPushButton("Default parameters")
        self.btn_defaults.clicked.connect(self.defaults_clicked)
        row.addWidget(self.btn_run); row.addWidget(self.btn_stop)
        row.addWidget(self.btn_defaults)
        left.addLayout(row)
        self.bar_solve = QProgressBar(); self.bar_solve.setRange(0, 100)
        left.addWidget(self.bar_solve)

        mbox = QGroupBox("Metrics of the run")
        grid = QGridLayout(mbox)
        self.metric_labels = {}
        names = [("f", "Best f:"), ("hard", "Hard violations:"), ("soft", "Soft penalty:"),
                 ("gen", "Generations:"), ("evals", "Evaluations:"), ("time", "Time:")]
        for k, (key, text) in enumerate(names):
            grid.addWidget(QLabel(text), k // 2, (k % 2) * 2)
            label = QLabel("-")
            label.setStyleSheet("font-weight: bold;")
            self.metric_labels[key] = label
            grid.addWidget(label, k // 2, (k % 2) * 2 + 1)
        left.addWidget(mbox)
        left.addStretch(1)

        right = QVBoxLayout()
        self.lbl_live = QLabel("Convergence (best f after every generation)")
        right.addWidget(self.lbl_live)
        self.canvas_live = PlotCanvas()
        right.addWidget(self.canvas_live, 3)
        right.addWidget(QLabel("Best schedule so far (rows = venues, columns = days; "
                               "blue = game, red = hard violation, grey = venue closed)"))
        self.cal_live = CalendarView()
        right.addWidget(self.cal_live, 2)
        right.addWidget(QLabel("Violations of the best schedule"))
        self.tbl_counts = make_table(["Constraint", "Count", "Weight", "Penalty"])
        self.tbl_counts.setFixedHeight(238)
        right.addWidget(self.tbl_counts)

        holder = QWidget(); holder.setLayout(left); holder.setMaximumWidth(400)
        layout.addWidget(holder)
        layout.addLayout(right, 1)
        self._reset_solve_view()
        return page

    def _algorithm_changed(self):
        """Store the fields of the old algorithm and show those of the new one."""
        key = self.cb_algorithm.currentData()
        if self.current_alg in self.alg_params:
            self._store_fields(self.current_alg)
        self.current_alg = key
        if key in self.alg_params:
            self._load_fields(key)
        self.box_ga.setEnabled(key in ("GA", "MA"))
        self.box_ma.setEnabled(key == "MA")
        self.btn_defaults.setEnabled(key in ("GA", "MA"))

    def _store_fields(self, name):
        """Remember the values in the parameter boxes as those of algorithm ``name``."""
        stored = self.alg_params[name]
        pm = self.sp_pm.value()
        if self.inst is not None and abs(pm - 1.0 / self.inst.G) < 5e-6:
            pm = 1.0 / self.inst.G      # the box shows 1/G rounded to 5 decimals
        stored.update({"pop_size": self.sp_pop.value(),
                       "crossover_rate": self.sp_pc.value(),
                       "mutation_rate": pm,
                       "elite": self.sp_elite.value()})
        if name == "MA":
            stored.update({"ls_rate": self.sp_ls_rate.value(),
                           "ls_steps": self.sp_ls_steps.value(),
                           "ls_sample": self.sp_ls_sample.value(),
                           "ls_cost": self.cb_ls_cost.currentData()})

    def _load_fields(self, name):
        """Show the stored parameter values of algorithm ``name`` in the boxes."""
        stored = self.alg_params[name]
        self.sp_pop.setValue(stored["pop_size"])
        self.sp_pc.setValue(stored["crossover_rate"])
        if stored["mutation_rate"] is not None:
            self.sp_pm.setValue(stored["mutation_rate"])
        self.sp_elite.setValue(stored["elite"])
        if name == "MA":
            self.sp_ls_rate.setValue(stored["ls_rate"])
            self.sp_ls_steps.setValue(stored["ls_steps"])
            self.sp_ls_sample.setValue(stored["ls_sample"])
            self.cb_ls_cost.setCurrentIndex(self.cb_ls_cost.findData(stored["ls_cost"]))

    def defaults_clicked(self):
        """Put the default parameter values of the chosen algorithm back."""
        name = self.cb_algorithm.currentData()
        if name not in self.alg_params:
            return
        self.alg_params[name] = {k: v for k, v in DEFAULTS[name].items() if k != "budget"}
        if self.inst is not None:
            self.alg_params[name]["mutation_rate"] = 1.0 / self.inst.G
        self._load_fields(name)
        self.statusBar().showMessage("Default parameters of the %s restored." % name)

    def collect_params(self, algorithm):
        """Parameter dictionary of an algorithm (its stored values plus the budget)."""
        if algorithm == "Greedy":
            return {}
        if algorithm == self.current_alg:
            self._store_fields(algorithm)
        params = dict(self.alg_params[algorithm])
        params["budget"] = self.sp_budget.value()
        return params

    def check_params(self, algorithm, params):
        """Return an error text if the parameters cannot be used, else None."""
        from ga import check_ga_params
        from ma import check_ma_params
        try:
            if algorithm == "GA":
                check_ga_params(params, self.inst)
            elif algorithm == "MA":
                check_ma_params(params, self.inst)
        except ValueError as err:
            return str(err)
        return None

    def _reset_solve_view(self):
        """Clear the plot, the metrics and the violations table before a run."""
        self.curve_x, self.curve_y = [], []
        self.canvas_live.plot(plots.message_figure, "Press Run to start")
        for label in self.metric_labels.values():
            label.setText("-")
        self.bar_solve.setValue(0)
        fill_table(self.tbl_counts, [])

    def run_clicked(self):
        """Check the parameters and start the chosen algorithm in a worker thread."""
        if not self.need_instance() or self.busy():
            return
        algorithm = self.cb_algorithm.currentData()
        params = self.collect_params(algorithm)
        problem = self.check_params(algorithm, params)
        if problem:
            self.error("The parameters cannot be used.\n\n%s" % problem)
            return
        self._reset_solve_view()
        self.run_budget = params.get("budget", self.inst.G * self.inst.m)
        self.run_algorithm_name = algorithm
        self.run_started = time.perf_counter()
        self.worker = SolveWorker(self.inst, algorithm, params, self.sp_seed.value())
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.statusBar().showMessage("Running %s ..." % FULL_NAMES[algorithm])
        self.worker.start()

    def stop_clicked(self):
        """Ask the running worker to stop."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.statusBar().showMessage("Stopping after the current generation ...")

    def on_progress(self, evals, generation, best_f, best_slots, mean_f):
        """Update the plot, the calendar and the numbers while a run is going on."""
        self.curve_x.append(evals)
        self.curve_y.append(best_f)
        self._draw_live_curve()
        self.cal_live.set_schedule(self.inst, best_slots)
        self.bar_solve.setValue(min(100, int(100 * evals / max(1, self.run_budget))))
        self.metric_labels["f"].setText("%d" % best_f)
        if None not in best_slots:
            _, counts = evaluate(self.inst, best_slots, detail=True)
            self.metric_labels["hard"].setText(str(counts["hard"]))
            self.metric_labels["soft"].setText(str(counts["soft"]))
            self._fill_counts(self.tbl_counts, counts)
        self.metric_labels["gen"].setText(str(generation))
        self.metric_labels["evals"].setText("%d" % evals)
        self.metric_labels["time"].setText("%.1f s" % (time.perf_counter() - self.run_started))

    def _draw_live_curve(self):
        """Redraw the convergence curve from the points collected so far."""
        name = self.run_algorithm_name
        self.canvas_live.plot(plots.convergence_figure,
                              {name: (self.curve_x, self.curve_y)},
                              log_y=len(self.curve_y) > 1 and min(self.curve_y) > 0)

    def on_done(self, result):
        """Show the final result of a run."""
        self.result = result
        xs = [x for x, _ in result.history]
        ys = [y for _, y in result.history]
        self.curve_x, self.curve_y = xs, ys
        self.run_algorithm_name = result.algorithm
        self._draw_live_curve()
        self.cal_live.set_schedule(self.inst, result.slots)
        self.bar_solve.setValue(100)
        c = result.counts
        self.metric_labels["f"].setText(str(result.f))
        self.metric_labels["hard"].setText(str(c["hard"]))
        self.metric_labels["soft"].setText(str(c["soft"]))
        self.metric_labels["gen"].setText(str(result.generations))
        self.metric_labels["evals"].setText("%d" % round(result.evaluations))
        self.metric_labels["time"].setText("%.2f s" % result.time_s)
        self._fill_counts(self.tbl_counts, c)
        title = "%s, seed %d, f = %d" % (FULL_NAMES[result.algorithm], result.seed, result.f)
        self._show_schedule(result.slots, title)
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        state = "stopped by the user" if result.stopped else "finished"
        feasible = "feasible" if result.feasible else "NOT feasible (hard violations left)"
        self.statusBar().showMessage(
            "%s %s: f = %d, %s, %.2f s. The schedule is in the Schedule tab."
            % (FULL_NAMES[result.algorithm], state, result.f, feasible, result.time_s))

    def on_failed(self, text):
        """Show the error of a failed run and enable the Run button again."""
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.error("The run failed.\n\n%s" % text)

    def _fill_counts(self, table, counts):
        """Fill a table with the count, weight and penalty of every constraint."""
        rows = []
        w = self.inst.weights
        for key in HARD_KEYS + SOFT_KEYS:
            weight = w[WEIGHT_OF[key]]
            rows.append([CONSTRAINT_TEXT[key], counts[key], weight, counts[key] * weight])
        rows.append(["Total f", "", "", w["W"] * counts["hard"] + counts["soft"]])
        fill_table(table, rows)

    # -- tab 3: schedule ------------------------------------------------------
    def _build_schedule_tab(self):
        """Create the widgets of the Schedule tab."""
        page = QWidget()
        layout = QVBoxLayout(page)
        top = QHBoxLayout()
        self.lbl_shown = QLabel("No schedule yet. Run an algorithm in the Solve tab "
                                "or check a schedule file.")
        self.lbl_shown.setStyleSheet("font-weight: bold;")
        top.addWidget(self.lbl_shown, 1)
        for text, slot in (("Export schedule (CSV)...", lambda: self.export_schedule("csv")),
                           ("Export schedule (JSON)...", lambda: self.export_schedule("json")),
                           ("Check a schedule file...", self.check_schedule_dialog)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            top.addWidget(button)
        layout.addLayout(top)

        self.sched_tabs = QTabWidget()
        self.tbl_calendar = make_table(["Venue"], stretch_last=False)
        self.sched_tabs.addTab(self.tbl_calendar, "Venue calendar")

        team_page = QWidget()
        tl = QVBoxLayout(team_page)
        row = QHBoxLayout()
        row.addWidget(QLabel("Team:"))
        self.cb_team = QComboBox()
        self.cb_team.currentIndexChanged.connect(self._fill_team_table)
        row.addWidget(self.cb_team); row.addStretch(1)
        tl.addLayout(row)
        self.tbl_team = make_table(["Day", "Time", "Home/Away", "Opponent", "Venue",
                                    "Rest days before"])
        tl.addWidget(self.tbl_team)
        self.sched_tabs.addTab(team_page, "Team table")

        vio_page = QWidget()
        vl = QHBoxLayout(vio_page)
        self.tbl_vcounts = make_table(["Constraint", "Count", "Weight", "Penalty"])
        self.tbl_vcounts.setMaximumWidth(430)
        vl.addWidget(self.tbl_vcounts)
        self.txt_violations = QPlainTextEdit(); self.txt_violations.setReadOnly(True)
        vl.addWidget(self.txt_violations, 1)
        self.sched_tabs.addTab(vio_page, "Violations")
        layout.addWidget(self.sched_tabs, 1)
        return page

    def _show_schedule(self, slots, title):
        """Fill the Schedule tab with a schedule (or clear it when slots is None)."""
        self.shown_slots = slots
        self.shown_title = title
        if slots is None or self.inst is None:
            self.lbl_shown.setText("No schedule yet. Run an algorithm in the Solve tab "
                                   "or check a schedule file.")
            self.tbl_calendar.setRowCount(0)
            self.tbl_team.setRowCount(0)
            self.tbl_vcounts.setRowCount(0)
            self.txt_violations.setPlainText("")
            self.cb_team.blockSignals(True)
            self.cb_team.clear()
            if self.inst is not None:
                self.cb_team.addItems(self.inst.team_names)
            self.cb_team.blockSignals(False)
            return
        inst = self.inst
        self.lbl_shown.setText("Showing: %s" % title)
        grid = venue_calendar(inst, slots)
        self.tbl_calendar.setColumnCount(inst.n_days + 1)
        self.tbl_calendar.setHorizontalHeaderLabels(
            ["Venue"] + ["Day %d" % (d + 1) for d in range(inst.n_days)])
        self.tbl_calendar.setRowCount(inst.n_venues)

        def cell_text(games):
            """Text of a calendar cell, for example "A-C,B-D"."""
            return ",".join("%s-%s" % (team_code(inst, inst.games[g][0]),
                                       team_code(inst, inst.games[g][1])) for g in games)

        for v in range(inst.n_venues):
            self.tbl_calendar.setItem(v, 0, QTableWidgetItem(inst.venue_names[v]))
            for day in range(inst.n_days):
                early, late = grid[v][2 * day], grid[v][2 * day + 1]
                lines = []
                if early:
                    lines.append("E: " + cell_text(early))
                if late:
                    lines.append("L: " + cell_text(late))
                item = QTableWidgetItem("\n".join(lines))
                closed = not inst.available[v][2 * day] and not inst.available[v][2 * day + 1]
                if len(early) > 1 or len(late) > 1:
                    item.setBackground(QColor("#f5b5b5"))
                elif lines:
                    item.setBackground(QColor("#cce3fd"))
                elif closed:
                    item.setBackground(QColor("#e6e6e6"))
                item.setToolTip("%s, day %d" % (inst.venue_names[v], day + 1))
                self.tbl_calendar.setItem(v, day + 1, item)
        self.tbl_calendar.resizeColumnsToContents()
        self.tbl_calendar.resizeRowsToContents()
        self.cb_team.blockSignals(True)
        current = max(0, self.cb_team.currentIndex())
        self.cb_team.clear()
        self.cb_team.addItems(inst.team_names)
        self.cb_team.setCurrentIndex(min(current, inst.n - 1))
        self.cb_team.blockSignals(False)
        self._fill_team_table()
        _, counts = evaluate(inst, slots, detail=True)
        self._fill_counts(self.tbl_vcounts, counts)
        lines = describe_violations(inst, slots)
        self.txt_violations.setPlainText(
            "\n".join(lines) if lines else "This schedule has no violations.")

    def _fill_team_table(self):
        """Fill the team table for the team chosen in the combo box."""
        if self.inst is None or self.shown_slots is None:
            return
        team = max(0, self.cb_team.currentIndex())
        rows = [[r["day"], r["time"], r["where"], r["opponent"], r["venue"], r["rest"]]
                for r in team_table(self.inst, self.shown_slots, team)]
        fill_table(self.tbl_team, rows)

    def export_schedule(self, kind):
        """Save the shown schedule as CSV or JSON."""
        if not self.need_instance():
            return
        if self.shown_slots is None:
            self.error("There is no schedule to export yet. Run an algorithm first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export schedule", "schedule." + kind,
            "CSV files (*.csv)" if kind == "csv" else "JSON files (*.json)")
        if path:
            self.export_schedule_to(path, kind)

    def export_schedule_to(self, path, kind):
        """Write the shown schedule to a file (also used by the tests)."""
        try:
            if kind == "csv":
                save_schedule_csv(self.inst, self.shown_slots, path)
            else:
                f, counts = evaluate(self.inst, self.shown_slots, detail=True)
                info = {"title": self.shown_title, "f": f}
                info.update(counts)
                if self.result is not None and self.result.slots == self.shown_slots:
                    info.update({"algorithm": self.result.algorithm,
                                 "seed": self.result.seed,
                                 "time_s": round(self.result.time_s, 4),
                                 "evaluations": int(round(self.result.evaluations)),
                                 "generations": self.result.generations,
                                 "parameters": self.result.params})
                save_schedule_json(self.inst, self.shown_slots, path, info)
            self.statusBar().showMessage("Schedule exported to %s" % path)
        except OSError as err:
            self.error("The file could not be written.\n\n%s" % err)

    def check_schedule_dialog(self):
        """Ask for a schedule file and check it against the current instance."""
        if not self.need_instance():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Check a schedule file", "",
                                              "Schedule files (*.csv *.json)")
        if path:
            self.check_schedule_file(path)

    def check_schedule_file(self, path):
        """Load a schedule file, show it and report its violations."""
        try:
            slots = load_schedule(self.inst, path)
        except ScheduleError as err:
            self.error("The schedule file cannot be used with this instance.\n\n%s" % err)
            return
        f = evaluate(self.inst, slots)
        self._show_schedule(slots, "file %s, f = %d" % (os.path.basename(path), f))
        self.sched_tabs.setCurrentIndex(2)
        self.tabs.setCurrentIndex(2)

    # -- tab 4: compare ---------------------------------------------------------
    def _build_compare_tab(self):
        """Create the widgets of the Compare tab."""
        page = QWidget()
        layout = QHBoxLayout(page)
        left = QVBoxLayout()
        box = QGroupBox("Comparison on the current instance")
        form = QFormLayout(box)
        self.chk_alg = {}
        for key in ("Greedy", "GA", "MA"):
            chk = QCheckBox(FULL_NAMES[key]); chk.setChecked(True)
            self.chk_alg[key] = chk
            form.addRow(chk)
        self.sp_runs = QSpinBox(); self.sp_runs.setRange(2, 200); self.sp_runs.setValue(10)
        self.sp_cseed = QSpinBox(); self.sp_cseed.setRange(0, 999999); self.sp_cseed.setValue(1)
        form.addRow("Runs per algorithm:", self.sp_runs)
        form.addRow("First seed:", self.sp_cseed)
        note = QLabel("Every algorithm gets the same instance, the same seeds and the "
                      "same budget. The greedy baseline is deterministic, so it runs "
                      "once. Parameters are taken from the Solve tab:")
        note.setWordWrap(True)
        form.addRow(note)
        self.lbl_cparams = QLabel(""); self.lbl_cparams.setWordWrap(True)
        self.lbl_cparams.setStyleSheet("color: #444444;")
        form.addRow(self.lbl_cparams)
        left.addWidget(box)
        row = QHBoxLayout()
        self.btn_compare = QPushButton("Run comparison")
        self.btn_compare.clicked.connect(self.compare_clicked)
        self.btn_cstop = QPushButton("Stop"); self.btn_cstop.setEnabled(False)
        self.btn_cstop.clicked.connect(self.stop_clicked)
        row.addWidget(self.btn_compare); row.addWidget(self.btn_cstop)
        left.addLayout(row)
        self.bar_compare = QProgressBar(); self.bar_compare.setRange(0, 100)
        left.addWidget(self.bar_compare)
        self.lbl_cstatus = QLabel(""); self.lbl_cstatus.setWordWrap(True)
        left.addWidget(self.lbl_cstatus)
        btn_csv = QPushButton("Export results (CSV)...")
        btn_csv.clicked.connect(self.export_compare_dialog)
        btn_png = QPushButton("Save figures (PNG)...")
        btn_png.clicked.connect(self.save_figures_dialog)
        left.addWidget(btn_csv); left.addWidget(btn_png)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Summary of the final f over the runs (lower is better)"))
        self.tbl_compare = make_table(["Algorithm", "Runs", "Mean f", "Median f", "Std. dev.",
                                       "Best f", "Worst f", "Success %", "Mean time (s)",
                                       "Generations"])
        self.tbl_compare.setMaximumHeight(140)
        right.addWidget(self.tbl_compare)
        self.lbl_test = QLabel(""); self.lbl_test.setWordWrap(True)
        right.addWidget(self.lbl_test)
        charts = QSplitter(Qt.Orientation.Horizontal)
        self.canvas_box = PlotCanvas()
        self.canvas_conv = PlotCanvas()
        charts.addWidget(self.canvas_box); charts.addWidget(self.canvas_conv)
        right.addWidget(charts, 1)

        holder = QWidget(); holder.setLayout(left); holder.setMaximumWidth(350)
        layout.addWidget(holder)
        layout.addLayout(right, 1)
        return page

    def _update_compare_note(self):
        """Show in the Compare tab which parameter values each algorithm will use."""
        lines = ["Budget B = %d evaluations" % self.sp_budget.value()]
        for name in ("GA", "MA"):
            p = self.collect_params(name)
            text = "%s: P=%d, pc=%.2f, pm=%.5f, E=%d" % (
                name, p["pop_size"], p["crossover_rate"], p["mutation_rate"] or 0, p["elite"])
            if name == "MA":
                text += ", pLS=%.2f, L=%d, q=%s" % (
                    p["ls_rate"], p["ls_steps"], p["ls_sample"] or "all")
            lines.append(text)
        self.lbl_cparams.setText("\n".join(lines))

    def _clear_compare(self):
        """Empty the comparison table and the two figures."""
        self.tbl_compare.setRowCount(0)
        self.lbl_test.setText("")
        self.lbl_cstatus.setText("")
        self.bar_compare.setValue(0)
        for canvas in (self.canvas_box, self.canvas_conv):
            canvas.plot(plots.message_figure, "Run a comparison to see the figure")

    def compare_clicked(self):
        """Check the parameters and start the comparison in a worker thread."""
        if not self.need_instance() or self.busy():
            return
        algorithms = [key for key, chk in self.chk_alg.items() if chk.isChecked()]
        if not algorithms:
            self.error("Tick at least one algorithm to compare.")
            return
        params_by_alg = {}
        for name in algorithms:
            params = self.collect_params(name)
            problem = self.check_params(name, params)
            if problem:
                self.error("The %s parameters in the Solve tab cannot be used.\n\n%s"
                           % (name, problem))
                return
            params_by_alg[name] = params
        self._clear_compare()
        self._update_compare_note()
        self.worker = CompareWorker(self.inst, algorithms, self.sp_runs.value(),
                                    self.sp_cseed.value(), params_by_alg)
        self.worker.progress.connect(self.on_compare_progress)
        self.worker.done.connect(self.on_compare_done)
        self.worker.failed.connect(self.on_compare_failed)
        self.btn_compare.setEnabled(False)
        self.btn_cstop.setEnabled(True)
        self.statusBar().showMessage("Comparison running ...")
        self.worker.start()

    def on_compare_progress(self, done, total, text):
        """Update the progress bar after every finished run."""
        self.bar_compare.setValue(int(100 * done / total))
        self.lbl_cstatus.setText("Run %d of %d finished. %s" % (done, total, text))

    def on_compare_done(self, result):
        """Show the summary table, the test result and the two figures."""
        self.btn_compare.setEnabled(True)
        self.btn_cstop.setEnabled(False)
        if not result["rows"]:
            self.statusBar().showMessage("Comparison stopped before the first run finished.")
            return
        self.compare_result = result
        rows = []
        for name, s in result["summary"].items():
            rows.append([name, s["count"], "%.1f" % s["mean"], "%.1f" % s["median"],
                         "%.1f" % s["std"], s["best"], s["worst"], "%.0f" % s["success"],
                         "%.3f" % s["time_mean"], "%.0f" % s["generations"]])
        fill_table(self.tbl_compare, rows)
        lines = []
        for a, b, u, z, p in result["tests"]:
            verdict = "significant" if p < 0.05 else "not significant"
            lines.append("Wilcoxon rank-sum test %s vs %s: z = %.2f, p = %.3g (%s at 0.05)"
                         % (a, b, z, p, verdict))
        self.lbl_test.setText("\n".join(lines))
        samples = {name: [r["f"] for r in result["rows"] if r["algorithm"] == name]
                   for name in result["summary"]}
        big = max(max(v) for v in samples.values()) > 20 * min(min(v) for v in samples.values()) > 0
        self.canvas_box.plot(plots.boxplot_figure, samples, "Final f of each run",
                             log_y=big)
        curves = {}
        for name, (xs, ys) in result["curves"].items():
            curves[name] = ([xs[-1]], [ys[-1]]) if name == "Greedy" else (xs, ys)
        self.canvas_conv.plot(plots.convergence_figure, curves,
                              "Mean best f during the runs",
                              log_y=min(min(y) for _, y in curves.values()) > 0)
        state = "finished" if result["complete"] else "stopped early (partial results)"
        self.statusBar().showMessage("Comparison %s." % state)
        self.lbl_cstatus.setText("Comparison %s: %d runs." % (state, len(result["rows"])))

    def on_compare_failed(self, text):
        """Show the error of a failed comparison."""
        self.btn_compare.setEnabled(True)
        self.btn_cstop.setEnabled(False)
        self.error("The comparison failed.\n\n%s" % text)

    def export_compare_dialog(self):
        """Ask for a file name and export the comparison results."""
        if self.compare_result is None:
            self.error("There are no comparison results yet. Run a comparison first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export results", "comparison.csv",
                                              "CSV files (*.csv)")
        if path:
            self.export_compare_to(path)

    def export_compare_to(self, path):
        """Write summary, single runs and times (three CSV files)."""
        base = path[:-4] if path.lower().endswith(".csv") else path
        try:
            write_summary_csv(self.compare_result, base + ".csv")
            write_runs_csv(self.compare_result["rows"], base + "_runs.csv")
            write_times_csv(self.compare_result["rows"], base + "_times.csv")
            self.statusBar().showMessage(
                "Results exported: %s.csv, %s_runs.csv and %s_times.csv"
                % ((os.path.basename(base),) * 3))
        except OSError as err:
            self.error("The files could not be written.\n\n%s" % err)

    def save_figures_dialog(self):
        """Ask for a file name and save the two figures."""
        if self.compare_result is None:
            self.error("There are no figures yet. Run a comparison first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save figures", "comparison.png",
                                              "PNG files (*.png)")
        if path:
            self.save_figures_to(path)

    def save_figures_to(self, path):
        """Save the box plot and the convergence plot as PNG files (300 DPI)."""
        base = path[:-4] if path.lower().endswith(".png") else path
        try:
            self.canvas_box.figure.savefig(base + "_boxplot.png", dpi=300)
            self.canvas_conv.figure.savefig(base + "_convergence.png", dpi=300)
            self.statusBar().showMessage("Figures saved: %s_boxplot.png and %s_convergence.png"
                                         % ((os.path.basename(base),) * 2))
        except OSError as err:
            self.error("The figures could not be written.\n\n%s" % err)

    def closeEvent(self, event):
        """Stop a running worker before the window closes."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        event.accept()


def launch():
    """Start the application (called by main.py)."""
    import sys
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()
