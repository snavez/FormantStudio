"""
FormantStudio — Manual Formant Editor
Built on Praat's analysis engine (via Parselmouth) with a PyQt6 editing interface.

Milestone 1:
  - Open an audio file (WAV, AIFF, MP3), display spectrogram
  - Overlay Praat-calculated formants (F1–F3 default, up to F5), color-coded
  - Spectrogram contrast/brightness/pre-emphasis sliders
  - Click-drag formant editing with F1–F5 key selection
  - Save/load formant data alongside TextGrid files

Formant analysis uses Praat (Boersma & Weenink) via Parselmouth.
"""

import sys
import os
import re
import io
import json
import csv
import errno
import math
import functools
import time as _time
import dataclasses
from typing import NamedTuple, Optional
import numpy as np
import parselmouth
from parselmouth import praat

import corpus_profile
import divergence
import label_check
from corpus_profile import CorpusProfile, ProfileError
import phone_aligner

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFileDialog, QLabel, QSlider, QGroupBox, QStatusBar,
    QPushButton, QSplitter, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox,
    QMessageBox, QSizePolicy, QScrollBar, QLineEdit, QDialog,
    QDialogButtonBox, QFormLayout, QGridLayout,
    QWizard, QWizardPage, QProgressDialog, QListWidget, QListWidgetItem,
    QRadioButton, QButtonGroup, QTabWidget, QScrollArea, QInputDialog,
    QTableWidget, QTableWidgetItem, QHeaderView, QStyledItemDelegate
)
from PyQt6.QtCore import (
    Qt, QTimer, QEvent, QObject, pyqtSignal, QByteArray, QBuffer, QIODevice,
    QPointF,
)
from PyQt6.QtMultimedia import QAudioSink, QAudioFormat
from PyQt6.QtGui import (
    QAction, QKeySequence, QColor, QFont, QFontMetrics, QTransform, QPainter,
    QPen, QPixmap, QPolygonF,
)

import pyqtgraph as pg

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORMANT_COLORS = {
    1: "#3399FF",   # F1 — blue
    2: "#FFD700",   # F2 — yellow/gold
    3: "#FF4444",   # F3 — red
    4: "#44CC44",   # F4 — green
    5: "#CC44CC",   # F5 — magenta
}

FORMANT_LABELS = {1: "F1", 2: "F2", 3: "F3", 4: "F4", 5: "F5"}

DEFAULT_NUM_FORMANTS = 3       # Show F1-F3 by default (user can increase)
MAX_FORMANT_HZ = 5500.0        # Default max formant frequency (Hz)
DEFAULT_WINDOW_LENGTH = 0.025  # 25 ms — Praat default
DEFAULT_TIME_STEP = 0.0       # 0 = auto (Praat default: 25% of window length)
DEFAULT_PRE_EMPHASIS = 50.0    # Hz — Praat default
EDGE_PADDING_S = 0.030         # silence added at each end when edge padding is on

# Spectral-moment analysis (consonant / fricative / burst spectra)
DEFAULT_SPECTRAL_WINDOW_MS = 25.0   # fixed-mode analysis window length (ms)
MIN_SPECTRAL_WINDOW_MS = 5.0        # hard floor — shorter is unreliable
MAX_SPECTRAL_WINDOW_MS = 50.0       # ceiling — wider blurs short segments
DEFAULT_SPECTRAL_HIGHPASS_HZ = 0.0  # 0 = off; ~300 Hz removes voicing bleed
DEFAULT_SPECTRAL_PREEMPH_HZ = 0.0   # 0 = off; Praat's formant default is 50
SPECTRAL_MOMENT_POWER = 2.0         # Praat default power for all moments

# The band the moments are taken over. A moment is a weighted sum across
# frequency, so this decides what it is a moment OF — without it the ceiling
# is the file's Nyquist, and a 16 kHz recording is not comparable with a
# 44.1 kHz one. Stated rather than inferred, and recorded in the sidecar.
DEFAULT_BAND_LOW_HZ = 0.0
DEFAULT_BAND_HIGH_HZ = 8000.0

# Bands for the energy ratio: power above over power below, in dB. Cruder
# than a moment and blind to spectral shape, which is the point — it just
# indexes whether there is frication energy up there.
DEFAULT_RATIO_LOW_BAND = (0.0, 2000.0)
DEFAULT_RATIO_HIGH_BAND = (2000.0, 8000.0)
RATIO_EPSILON = 1e-20               # keeps a silent window finite

# Recording bandwidth. A file whose top octave the recording chain removed —
# a phone mic, a lossy codec, an earlier resample — yields an artificially
# low COG however the speaker actually produced the sound, so each file
# reports the highest frequency at which it still carries signal rather than
# its own noise floor. Self-calibrating: a lowpassed file returns its actual
# cutoff, a full-bandwidth one a value near Nyquist.
HF_LTAS_WINDOW = 2048               # LTAS frame length (samples), 50% overlap
HF_SMOOTH_HZ = 100.0                # moving average over the LTAS, in dB
HF_NOISE_FLOOR_FROM_HZ = 1000.0     # the floor is the minimum above this
HF_CUTOFF_MARGIN_DB = 6.0           # signal must clear the floor by this much
HF_SPEECH_ACTIVE_DB = 30.0          # frames this far under the loudest are silence
HF_MIN_ACTIVE_FRAMES = 4            # too few to average — use every frame
HF_LTAS_BLOCK = 512                 # frames transformed at a time

# Clipping: a flat top at the file's own peak, on either polarity. Measured
# against the peak rather than digital full scale so a file normalised after
# it clipped is still caught; a run of samples is required because a clean
# waveform touches its peak once, not several times in a row.
CLIP_PEAK_TOLERANCE = 0.9999        # within 0.01% of the peak counts as at it
CLIP_MIN_RUN = 3                    # consecutive samples that make a flat top
# Proportional windowing: window width as a fraction of segment duration,
# clamped to [floor, ceiling]. Removes the confound between window artefacts
# and segment duration that a fixed-ms window introduces.
DEFAULT_SPECTRAL_WINDOW_MODE = "proportional"   # "proportional" | "fixed"
DEFAULT_SPECTRAL_W_PROP = 0.30      # window = 30% of segment duration
PROP_SPECTRAL_WIN_MAX_MS = 30.0     # ceiling applied to proportional windows
# Spectral estimator: single_taper reproduces Praat exactly (legacy);
# multitaper averages K DPSS-tapered spectra to stabilise moments from short
# windows, at a small controlled loss of frequency resolution.
# Multitaper is the default: it cuts moment estimation variance on the short
# windows short segments force on us (~30% lower COG spread at 5 ms in our
# tests) for a small, controlled loss of frequency resolution. single_taper
# remains available and reproduces Praat exactly.
DEFAULT_SPECTRAL_ESTIMATOR = "multitaper"     # "single_taper" | "multitaper"
DEFAULT_SPECTRAL_MT_NW = 4.0        # multitaper time-bandwidth product (NW)
DEFAULT_SPECTRAL_MT_K = 7           # number of DPSS tapers

# Trajectory pass: a dense track of moments across the whole segment, using
# its own NARROW sliding windows (separate from the wide point windows), then
# time-normalised and reduced to DCT coefficients. Captures how the spectrum
# evolves through a release rather than three static snapshots.
SPECTRAL_MOMENT_NAMES = ("COG", "SD", "skew", "kurt")

# The ratio, the flatness and the high-band level ride alongside the moments
# everywhere they are tracked: same windows, same clamps, same provenance.
BAND_RATIO_NAME = "bandratio"
FLATNESS_NAME = "flatness"
HB_LEVEL_NAME = "hblevel"
SPECTRAL_TRACK_NAMES = SPECTRAL_MOMENT_NAMES + (
    BAND_RATIO_NAME, FLATNESS_NAME, HB_LEVEL_NAME)
# Relative high-band level: the token's high band against its file's speech
# level, so recording gain drops out of it.
HB_RELATIVE_NAME = "hbrel"
# Every column a spectral marker contributes, in order; headers and cells are
# both built from this, so the two cannot disagree on how many there are.
SPECTRAL_MARKER_COLUMNS = SPECTRAL_TRACK_NAMES + (
    HB_RELATIVE_NAME, "winms", "winsource", "nsamples")
# Levels are dB SPL by Praat's convention: samples are pascals, referenced to
# 20 µPa. Meaningful as absolutes only for a calibrated recording; within a
# file, and against the file's own speech level, they always compare.
P_REF_PA = 2e-5
DEFAULT_TRAJ_WIN_MS = 6.0           # sliding-window width (ms)
DEFAULT_TRAJ_HOP_MS = 1.0           # sliding-window hop (ms)
DEFAULT_TRAJ_NORM_POINTS = 11       # samples per time-normalised track
DEFAULT_TRAJ_DCT_COEFFS = 4         # DCT coefficients retained (k0..k3)
DEFAULT_TRAJ_MOMENTS = ("COG", "SD")  # moments given trajectory columns
MIN_TRAJ_FRAMES = 3                 # fewer frames than this -> no trajectory
TRAJ_DCT_NORM = "ortho"             # DCT-II normalisation (logged in sidecar)

# Spectrogram display defaults
DEFAULT_DYNAMIC_RANGE = 70.0   # dB
DEFAULT_SPEC_MAX_FREQ = 8000.0
DEFAULT_SPEC_WINDOW = 0.005    # seconds — spectrogram analysis window

# View limits
MAX_SPECTROGRAM_VIEW = 10.0    # seconds — hide spectrogram beyond this
MIN_VIEW_WIDTH = 0.1           # seconds — maximum zoom
ZOOM_FACTOR = 1.3              # per scroll wheel notch

# Boundary/point dragging: pixels the mouse must travel before a press on a
# marker becomes a move. A plain click only selects — it never shifts the
# marker.
DRAG_START_PX = 5.0


def is_empty_label(text, non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """True if *text* leaves an interval empty rather than labelling it.

    Blank text and any of the corpus's *non_speech* labels count, so an
    interval the annotator deliberately marked empty behaves exactly like one
    they have not filled in.
    """
    return text.strip() in non_speech or not text.strip()


# Recordings FormantStudio reads, matched case-insensitively.
AUDIO_EXTENSIONS = (".wav", ".aiff", ".mp3")


def audio_files_in(folder):
    """Names of the recordings in *folder*, sorted."""
    return sorted(f for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS)


def find_audio(folder, base):
    """Path of the recording called *base* in *folder*, or None."""
    if not os.path.isdir(folder):
        return None
    for f in audio_files_in(folder):
        if os.path.splitext(f)[0] == base:
            return os.path.join(folder, f)
    return None


# A CSV wider than this is worth a word before it is written: splitting
# spectral data per acoustic segment multiplies the columns.
WIDE_CSV_COLUMNS = 300

# Tolerance for comparing TextGrid times, in seconds.  Boundaries that agree
# to within this are treated as identical, absorbing float round-trip noise.
TIME_EPS = 1e-6

# Undo system
from collections import namedtuple
UndoEntry = namedtuple('UndoEntry', ['description', 'changes'])
# changes = list of (formant_idx, frame_idx, old_value, old_mask, new_value, new_mask)
MAX_UNDO_STEPS = 100

# IPA symbol chart path (resolved for PyInstaller bundle)
_IPA_CHART_PATH = os.path.join(
    getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))),
    "Docs", "ipa_symbol_chart.csv"
)

# Checkmark image for checked checkbox indicators.  Qt stylesheets cannot
# embed image data inline, so a small PNG is rendered once at runtime and
# referenced by file path in url().
_CHECKMARK_PNG_PATH = None


def _checkmark_png_path():
    """Return a forward-slash path to a white tick PNG for QSS url()."""
    global _CHECKMARK_PNG_PATH
    if _CHECKMARK_PNG_PATH is None:
        import tempfile
        path = os.path.join(tempfile.gettempdir(), "formantstudio_check.png")
        try:
            pm = QPixmap(24, 24)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(QColor("#ffffff"))
            pen.setWidthF(3.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPolyline(QPolygonF(
                [QPointF(4.5, 12.5), QPointF(10.0, 18.0), QPointF(19.5, 6.0)]))
            p.end()
            pm.save(path, "PNG")
            _CHECKMARK_PNG_PATH = path.replace("\\", "/")
        except Exception:
            _CHECKMARK_PNG_PATH = ""  # QSS ignores url("") — no tick, no crash
    return _CHECKMARK_PNG_PATH


def _checked_tick_qss():
    """QSS rule drawing the tick inside checked checkbox indicators."""
    return (f'\nQCheckBox::indicator:checked, '
            f'QListWidget::indicator:checked, '
            f'QTableView::indicator:checked {{ '
            f'image: url("{_checkmark_png_path()}"); }}\n')


class _Diacritic(NamedTuple):
    """A diacritic or suprasegmental in IPA and X-SAMPA.

    ``feature`` names what the label classifier reports the mark as; None
    for marks the symbol chart offers but classification does not
    recognise.
    """
    ipa: str
    sampa: str
    description: str
    feature: Optional[str] = None


# Every diacritic the symbol chart offers, in chart order.  The classifier's
# tables below are derived from the entries that carry a feature, so the
# chart and the classifier cannot disagree about what a mark means.
_DIACRITICS = [
    _Diacritic("\u02B0", "_h", "aspirated", "aspirated"),
    _Diacritic("\u0325", "_0", "voiceless", "voiceless"),
    _Diacritic("\u032C", "_v", "voiced"),
    _Diacritic("\u0324", "_t", "breathy voice", "breathy"),
    _Diacritic("\u0330", "_k", "creaky voice", "creaky"),
    _Diacritic("\u032A", "_d", "dental", "dental"),
    _Diacritic("\u033A", "_a", "apical"),
    _Diacritic("\u033B", "_m", "laminal"),
    _Diacritic("\u033C", "_N", "linguolabial"),
    _Diacritic("\u031F", "_+", "advanced"),
    _Diacritic("\u0320", "_-", "retracted"),
    _Diacritic("\u0308", '_"', "centralized"),
    _Diacritic("\u033D", "_x", "mid-centralized"),
    _Diacritic("\u031D", "_r", "raised"),
    _Diacritic("\u031E", "_o", "lowered"),
    _Diacritic("\u0339", "_O", "more rounded"),
    _Diacritic("\u031C", "_c", "less rounded"),
    _Diacritic("\u0318", "_A", "advanced tongue root"),
    _Diacritic("\u0319", "_q", "retracted tongue root"),
    _Diacritic("\u02B7", "_w", "labialized", "labialized"),
    _Diacritic("\u02B2", "_j", "palatalized", "palatalized"),
    _Diacritic("\u02E0", "_G", "velarized", "velarized"),
    _Diacritic("\u02E4", "_?\\", "pharyngealized"),
    _Diacritic("\u0334", "_e", "velarized or pharyngealized", "velarized"),
    _Diacritic("\u0303", "_~", "nasalized", "nasalized"),
    _Diacritic("\u207F", "_n", "nasal release"),
    _Diacritic("\u02E1", "_l", "lateral release"),
    _Diacritic("\u031A", "_}", "no audible release"),
    _Diacritic("\u02DE", "`", "rhoticity"),
    _Diacritic("\u02BC", "_>", "ejective"),
    _Diacritic("\u0329", "=", "syllabic"),
    _Diacritic("\u032F", "_^", "non-syllabic"),
]

_SUPRASEGMENTALS = [
    _Diacritic("\u02C8", '"', "primary stress"),
    _Diacritic("\u02CC", "%", "secondary stress"),
    _Diacritic("\u02D0", ":", "long", "long"),
    _Diacritic("\u02D1", ":\\", "half-long"),
    _Diacritic("\u0306", "_X", "extra-short"),
    _Diacritic(".", ".", "syllable break"),
]

# IPA marks the classifier strips from the end of a label
_IPA_COMBINING_DIACRITICS = [
    (d.ipa, d.feature) for d in _DIACRITICS + _SUPRASEGMENTALS if d.feature]

# X-SAMPA suffixes the classifier strips, longest first so a mark is never
# taken for the tail of a longer one ("_:" before ":").
_DIACRITIC_SUFFIXES = sorted(
    [(d.sampa, d.feature) for d in _DIACRITICS + _SUPRASEGMENTALS
     if d.feature] + [("_:", "long")],
    key=lambda pair: -len(pair[0]))

# All known diacritic feature names (for column generation)
_ALL_DIACRITIC_FEATURES = [
    "aspirated", "voiceless_diac", "dental_diac", "velarized",
    "labialized", "palatalized", "nasalized", "breathy", "creaky",
]


# ---------------------------------------------------------------------------
# Formant data container
# ---------------------------------------------------------------------------

class FormantData:
    """
    Stores formant values (original + edited) for an audio file.

    Shape: (n_formants, n_frames) — NaN where no value exists.
    """

    def __init__(self, times=None, values=None, n_formants=5, time_step=None):
        self.n_formants = n_formants
        self.time_step = time_step  # seconds between frames
        self.times = times if times is not None else np.array([])
        # values[f, t] = frequency in Hz for formant f+1 at time index t
        if values is not None:
            self.values = values.copy()
        else:
            self.values = np.full((n_formants, 0), np.nan)

        # Track which points have been manually edited
        self.edited_mask = np.zeros_like(self.values, dtype=bool)
        # Keep original for undo/comparison
        self.original_values = self.values.copy()

    @property
    def n_frames(self):
        return len(self.times)

    def set_value(self, formant_idx, frame_idx, value_hz):
        """Set a formant value (0-indexed formant, 0-indexed frame)."""
        if 0 <= formant_idx < self.n_formants and 0 <= frame_idx < self.n_frames:
            self.values[formant_idx, frame_idx] = value_hz
            self.edited_mask[formant_idx, frame_idx] = True

    def reset_to_original(self, formant_idx=None):
        """Reset edited values back to Praat's original calculation."""
        if formant_idx is not None:
            self.values[formant_idx] = self.original_values[formant_idx].copy()
            self.edited_mask[formant_idx] = False
        else:
            self.values = self.original_values.copy()
            self.edited_mask[:] = False

    def save(self, filepath):
        """
        Save formant data to a .formants JSON file.

        Includes time_step, times, values (with NaN preserved as null),
        edited_mask, and metadata.
        """
        data = {
            "format_version": 1,
            "generator": "FormantStudio",
            "analysis_engine": "Praat (via Parselmouth)",
            "n_formants": self.n_formants,
            "n_frames": self.n_frames,
            "time_step_seconds": self.time_step,
            "times": self.times.tolist(),
            "values": [],
            "edited_mask": [],
        }
        for f in range(self.n_formants):
            # Convert NaN to None for JSON
            vals = [None if np.isnan(v) else round(float(v), 2) for v in self.values[f]]
            mask = self.edited_mask[f].tolist()
            data["values"].append(vals)
            data["edited_mask"].append(mask)

        with open(filepath, "w") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def load(cls, filepath):
        """Load formant data from a .formants JSON file."""
        with open(filepath, "r") as fh:
            data = json.load(fh)

        n_formants = data["n_formants"]
        times = np.array(data["times"])
        values = np.array(
            [[np.nan if v is None else v for v in row] for row in data["values"]]
        )
        obj = cls(
            times=times,
            values=values,
            n_formants=n_formants,
            time_step=data.get("time_step_seconds"),
        )
        if "edited_mask" in data:
            obj.edited_mask = np.array(data["edited_mask"], dtype=bool)
        # When loading, the "original" is whatever was saved
        # (we don't have the raw Praat output anymore unless we re-analyse)
        obj.original_values = values.copy()
        return obj


# ---------------------------------------------------------------------------
# TextGrid data model and parser
# ---------------------------------------------------------------------------

class Interval:
    """One labeled segment in an IntervalTier."""
    __slots__ = ("xmin", "xmax", "text")

    def __init__(self, xmin, xmax, text):
        self.xmin = xmin
        self.xmax = xmax
        self.text = text

    def __eq__(self, other):
        if not isinstance(other, Interval):
            return NotImplemented
        return (self.xmin == other.xmin and self.xmax == other.xmax
                and self.text == other.text)

    def __repr__(self):
        return f"Interval({self.xmin}, {self.xmax}, {self.text!r})"


class Point:
    """One labeled time point in a TextTier."""
    __slots__ = ("time", "mark")

    def __init__(self, time, mark):
        self.time = time
        self.mark = mark

    def __eq__(self, other):
        if not isinstance(other, Point):
            return NotImplemented
        return self.time == other.time and self.mark == other.mark

    def __repr__(self):
        return f"Point({self.time}, {self.mark!r})"


class Tier:
    """One tier in a TextGrid."""
    __slots__ = ("name", "tier_class", "xmin", "xmax", "intervals", "points")

    def __init__(self, name, tier_class, xmin, xmax, intervals=None, points=None):
        self.name = name
        self.tier_class = tier_class  # "IntervalTier" or "TextTier"
        self.xmin = xmin
        self.xmax = xmax
        self.intervals = intervals or []
        self.points = points or []

    def copy(self, name=None):
        """Return a deep copy of this tier, optionally renamed.

        Intervals and points are duplicated so the copy can be edited
        without touching the source tier.
        """
        return Tier(
            name if name is not None else self.name,
            self.tier_class, self.xmin, self.xmax,
            intervals=[Interval(iv.xmin, iv.xmax, iv.text)
                       for iv in self.intervals],
            points=[Point(p.time, p.mark) for p in self.points],
        )

    def __eq__(self, other):
        if not isinstance(other, Tier):
            return NotImplemented
        return (self.name == other.name and self.tier_class == other.tier_class
                and self.xmin == other.xmin and self.xmax == other.xmax
                and self.intervals == other.intervals
                and self.points == other.points)

    def __repr__(self):
        if self.tier_class == "IntervalTier":
            return (f"Tier({self.name!r}, {self.tier_class!r}, "
                    f"{len(self.intervals)} intervals)")
        return (f"Tier({self.name!r}, {self.tier_class!r}, "
                f"{len(self.points)} points)")


def _new_tier(name, tier_class, duration):
    """Build an empty tier of *tier_class* spanning ``0..duration``.

    Interval tiers get the single empty interval Praat expects; point tiers
    start with no points.
    """
    if tier_class == "IntervalTier":
        return Tier(name, tier_class, 0, duration,
                    intervals=[Interval(0, duration, "")])
    return Tier(name, tier_class, 0, duration, points=[])


class TextGrid:
    """Top-level TextGrid container."""

    def __init__(self, xmin, xmax, tiers):
        self.xmin = xmin
        self.xmax = xmax
        self.tiers = tiers  # list of Tier

    def __eq__(self, other):
        if not isinstance(other, TextGrid):
            return NotImplemented
        return (self.xmin == other.xmin and self.xmax == other.xmax
                and self.tiers == other.tiers)

    def items_beyond(self, duration):
        """Count intervals and points lying wholly past *duration*.

        These are the annotations that fitting to a shorter sound would
        discard, so callers can warn before data is lost.
        """
        n = 0
        for tier in self.tiers:
            n += sum(1 for iv in tier.intervals
                     if iv.xmin >= duration - TIME_EPS)
            n += sum(1 for pt in tier.points if pt.time > duration + TIME_EPS)
        return n

    def fit_to_duration(self, duration):
        """Clamp this TextGrid's time domain to ``xmin..duration`` in place.

        Annotations past *duration* are dropped and an interval straddling it
        is truncated; when the grid is shorter than *duration* the final
        interval is extended instead.  Interval tiers always keep at least one
        interval, as Praat requires.
        """
        self.xmax = duration
        for tier in self.tiers:
            tier.xmax = duration
            if tier.tier_class == "IntervalTier":
                kept = [iv for iv in tier.intervals
                        if iv.xmin < duration - TIME_EPS]
                for iv in kept:
                    if iv.xmax > duration:
                        iv.xmax = duration
                if kept:
                    kept[-1].xmax = duration
                else:
                    kept = [Interval(tier.xmin, duration, "")]
                tier.intervals = kept
            else:
                tier.points = [pt for pt in tier.points
                               if pt.time <= duration + TIME_EPS]

    @classmethod
    def from_template(cls, template, duration, copy_labels=True):
        """Build a new TextGrid for a sound of *duration* from *template*.

        The template's tier structure is reproduced in order.  With
        *copy_labels* the annotations come too, their times mapped linearly
        from the template's domain onto ``0..duration`` so that a corpus of
        recordings of the same material starts out roughly aligned; the first
        and last boundaries land exactly on the endpoints.  Without it the
        tiers are created empty.
        """
        span = template.xmax - template.xmin
        if span <= 0:
            raise ValueError("Template TextGrid has a zero-length time domain")
        scale = duration / span

        def _map(t):
            return (t - template.xmin) * scale

        tiers = []
        for src in template.tiers:
            if not copy_labels:
                tiers.append(_new_tier(src.name, src.tier_class, duration))
                continue
            tier = _new_tier(src.name, src.tier_class, duration)
            if src.tier_class == "IntervalTier":
                tier.intervals = [
                    Interval(_map(iv.xmin), _map(iv.xmax), iv.text)
                    for iv in src.intervals
                ]
                if tier.intervals:
                    tier.intervals[0].xmin = 0
                    tier.intervals[-1].xmax = duration
                else:
                    tier.intervals = [Interval(0, duration, "")]
            else:
                tier.points = [Point(_map(pt.time), pt.mark)
                               for pt in src.points]
            tiers.append(tier)
        return cls(0, duration, tiers)

    def save(self, filepath):
        """Save TextGrid to a file in Praat normal text format."""
        def _escape(s):
            return s.replace('"', '""')

        lines = []
        lines.append('File type = "ooTextFile"')
        lines.append('Object class = "TextGrid"')
        lines.append('')
        lines.append(f'xmin = {self.xmin} ')
        lines.append(f'xmax = {self.xmax} ')
        lines.append('tiers? <exists> ')
        lines.append(f'size = {len(self.tiers)} ')
        lines.append('item []: ')

        for ti, tier in enumerate(self.tiers, 1):
            lines.append(f'    item [{ti}]:')
            lines.append(f'        class = "{_escape(tier.tier_class)}" ')
            lines.append(f'        name = "{_escape(tier.name)}" ')
            lines.append(f'        xmin = {tier.xmin} ')
            lines.append(f'        xmax = {tier.xmax} ')

            if tier.tier_class == "IntervalTier":
                lines.append(f'        intervals: size = {len(tier.intervals)} ')
                for ii, iv in enumerate(tier.intervals, 1):
                    lines.append(f'        intervals [{ii}]:')
                    lines.append(f'            xmin = {iv.xmin} ')
                    lines.append(f'            xmax = {iv.xmax} ')
                    lines.append(f'            text = "{_escape(iv.text)}" ')
            elif tier.tier_class == "TextTier":
                lines.append(f'        points: size = {len(tier.points)} ')
                for pi, pt in enumerate(tier.points, 1):
                    lines.append(f'        points [{pi}]:')
                    lines.append(f'            number = {pt.time} ')
                    lines.append(f'            mark = "{_escape(pt.mark)}" ')

        with open(filepath, "w", encoding="utf-8") as fh:
            fh.write('\n'.join(lines) + '\n')

    @classmethod
    def from_file(cls, filepath):
        """Parse a TextGrid file (normal or short format)."""
        with open(filepath, "r", encoding="utf-8") as fh:
            text = fh.read()
        tokens = _tokenize_textgrid(text)
        return _parse_textgrid_tokens(tokens)


# Token pattern: quoted strings (with escaped ""), numbers, or flag tokens.
# The first alternative matches [N] bracket indices (no capture) to skip them.
_TG_TOKEN_RE = re.compile(
    r'\[\d+\]'                      # bracketed index [1], [2] — skip (no capture)
    r'|'
    r'"((?:[^"]*(?:""[^"]*)*))"'   # quoted string (captures content inside quotes)
    r'|'
    r'(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'  # number
    r'|'
    r'(<exists>)'                   # exists flag
)


def _tokenize_textgrid(text):
    """
    Extract tokens from TextGrid text. Works identically for normal and
    short formats since both contain the same quoted strings, numbers,
    and flags in the same order — normal format just has extra labels
    between them which this regex skips.
    """
    tokens = []
    for m in _TG_TOKEN_RE.finditer(text):
        if m.group(1) is not None:
            # Quoted string — unescape Praat's "" -> "
            tokens.append(m.group(1).replace('""', '"'))
        elif m.group(2) is not None:
            # Number
            tokens.append(float(m.group(2)))
        elif m.group(3) is not None:
            # Flag
            tokens.append(m.group(3))
    return tokens


def _parse_textgrid_tokens(tokens):
    """
    Parse the token sequence into a TextGrid object.

    Expected token order:
      "ooTextFile" "TextGrid" xmin xmax <exists> n_tiers
      [per tier: class_str name_str xmin xmax n_items [per item: values...]]
    """
    i = 0

    def next_str():
        nonlocal i
        val = tokens[i]
        i += 1
        return str(val)

    def next_num():
        nonlocal i
        val = tokens[i]
        i += 1
        return float(val)

    def next_int():
        return int(next_num())

    def skip_flag():
        nonlocal i
        if i < len(tokens) and tokens[i] == "<exists>":
            i += 1

    # Header: "ooTextFile" "TextGrid"
    header = next_str()
    if header != "ooTextFile":
        raise ValueError(f"Not a TextGrid file (expected 'ooTextFile', got {header!r})")
    file_type = next_str()
    if file_type != "TextGrid":
        raise ValueError(f"Not a TextGrid file (expected 'TextGrid', got {file_type!r})")

    tg_xmin = next_num()
    tg_xmax = next_num()
    skip_flag()
    n_tiers = next_int()

    tiers = []
    for _ in range(n_tiers):
        tier_class = next_str()
        tier_name = next_str()
        tier_xmin = next_num()
        tier_xmax = next_num()
        n_items = next_int()

        if tier_class == "IntervalTier":
            intervals = []
            for _ in range(n_items):
                ival_xmin = next_num()
                ival_xmax = next_num()
                ival_text = next_str()
                intervals.append(Interval(ival_xmin, ival_xmax, ival_text))
            tiers.append(Tier(tier_name, tier_class, tier_xmin, tier_xmax,
                              intervals=intervals))
        elif tier_class == "TextTier":
            points = []
            for _ in range(n_items):
                pt_time = next_num()
                pt_mark = next_str()
                points.append(Point(pt_time, pt_mark))
            tiers.append(Tier(tier_name, tier_class, tier_xmin, tier_xmax,
                              points=points))
        else:
            raise ValueError(f"Unknown tier class: {tier_class!r}")

    return TextGrid(tg_xmin, tg_xmax, tiers)


# ---------------------------------------------------------------------------
# Extract formant data from Praat Formant object
# ---------------------------------------------------------------------------

def _pad_with_silence(sound, padding):
    """Return *sound* with *padding* seconds of silence added at each end.

    The silence sits before ``sound.xmin`` and after ``sound.xmax``, so the
    recording keeps its own time coordinates inside the padded sound.
    """
    n_pad = int(round(padding * sound.sampling_frequency))
    silence = np.zeros((sound.values.shape[0], n_pad))
    return parselmouth.Sound(
        np.hstack([silence, sound.values, silence]),
        sampling_frequency=sound.sampling_frequency,
        start_time=sound.xmin - n_pad / sound.sampling_frequency,
    )


def extract_formants_from_praat(sound, max_formant=5500.0,
                                 window_length=0.025, time_step=0.0,
                                 pre_emphasis=50.0, edge_padding=0.0):
    """
    Run Praat's Burg formant analysis and return a FormantData object.

    Always requests 5 formants from Praat so that all tracks are available
    for display; display_n_formants on SpectrogramCanvas controls how many
    tracks are rendered.

    Praat only places a frame where its whole analysis window fits inside
    the sound, which leaves roughly one *window_length* untracked at each
    end.  A positive *edge_padding* (seconds) analyses the sound with that
    much silence added at each end, so frames reach the recording's edges.
    Frames falling in the padding are dropped: every returned time lies
    within the recording, and edge frames are estimated partly from silence.
    """
    if edge_padding < 0:
        raise ValueError(f"edge_padding must be >= 0, got {edge_padding}")
    analysed = _pad_with_silence(sound, edge_padding) if edge_padding else sound
    formant_obj = analysed.to_formant_burg(
        time_step=time_step if time_step > 0 else None,
        max_number_of_formants=5.0,
        maximum_formant=max_formant,
        window_length=window_length,
        pre_emphasis_from=max(pre_emphasis, 1.0),
    )

    all_times = np.array(formant_obj.xs())

    # Compute actual time step from first two frames (if available)
    if len(all_times) >= 2:
        actual_time_step = all_times[1] - all_times[0]
    else:
        actual_time_step = window_length * 0.25  # Praat default

    times = all_times[(all_times >= sound.xmin) & (all_times <= sound.xmax)]
    n_frames = len(times)
    values = np.full((5, n_frames), np.nan)  # Always store 5 slots
    for f_idx in range(5):
        for t_idx in range(n_frames):
            try:
                val = formant_obj.get_value_at_time(f_idx + 1, times[t_idx])
                if val is not None and not np.isnan(val) and val > 0:
                    values[f_idx, t_idx] = val
            except Exception:
                pass

    return FormantData(
        times=times,
        values=values,
        n_formants=5,
        time_step=actual_time_step,
    )


# ---------------------------------------------------------------------------
# Spectral-moment analysis
# ---------------------------------------------------------------------------

# Window shape names shown in the UI → parselmouth WindowShape.  Only tapers
# suitable for spectral moments are offered (rectangular leaks badly).
SPECTRAL_WINDOW_SHAPES = {
    "Hamming": "HAMMING",
    "Hann": "HANNING",
}


def _spectral_window_shape(name):
    """Resolve a UI window-shape name to a parselmouth WindowShape."""
    attr = SPECTRAL_WINDOW_SHAPES.get(name, "HAMMING")
    return getattr(parselmouth.WindowShape, attr)


# Per-file columns beside the filename whenever spectra are extracted.
FILE_SIGNAL_COLUMNS = ("hf_cutoff_hz", "pre_emphasis_alpha",
                       "speech_level_db", "clipped_pct")

# How each measured spectral cell is written.
SPECTRAL_CELL_FORMATS = {
    "COG": "{:.1f}", "SD": "{:.1f}", "skew": "{:.4f}", "kurt": "{:.4f}",
    BAND_RATIO_NAME: "{:.3f}", FLATNESS_NAME: "{:.4f}",
    HB_LEVEL_NAME: "{:.1f}", HB_RELATIVE_NAME: "{:.1f}",
}


def _fmt(value, fmt):
    """*value* written with *fmt*, or blank when it is missing or not finite."""
    if value is None or not np.isfinite(value):
        return ""
    return fmt.format(value)


def resolve_spectral_window(t_center, seg_xmin, seg_xmax, *, mode,
                            w_prop, fixed_s, win_min_s, win_max_s):
    """Resolve a spectral analysis window, symmetric about *t_center*.

    The centre is never moved and the window is never one-sidedly truncated
    against a boundary.  Returns ``(t0, t1, win_source)`` where *win_source*
    is one of ``proportional``, ``clamped_max``, ``fixed``, ``clamped_min``
    or ``too_short`` (the last with ``t0 == t1``).

    *mode* is ``"proportional"`` (width = ``w_prop`` × segment duration,
    capped at ``win_max_s``; a window that will not fit symmetrically falls
    back to the ``win_min_s`` floor) or ``"fixed"`` (width = ``fixed_s``
    exactly, or ``too_short`` — every measured window in a fixed column is
    the same width, which is the reason to choose fixed).
    """
    duration = seg_xmax - seg_xmin
    # Largest window that stays centred on t_center inside the segment
    max_centred = 2.0 * min(t_center - seg_xmin, seg_xmax - t_center)

    if mode == "fixed":
        w, src = fixed_s, "fixed"
    else:
        w_req = w_prop * duration
        w = min(w_req, win_max_s)
        src = "clamped_max" if w_req > win_max_s else "proportional"
        if w < win_min_s or w > max_centred:
            w, src = win_min_s, "clamped_min"

    if w > max_centred:
        return t_center, t_center, "too_short"
    half = w / 2.0
    return t_center - half, t_center + half, src


def highpass_sound(sound, cutoff_hz, smoothing_hz=100.0):
    """Return *sound* high-pass filtered above *cutoff_hz* (Hann band).

    Removes low-frequency (e.g. voicing) energy that otherwise drags a
    fricative's centre of gravity down.  A cutoff <= 0 returns the sound
    unchanged.
    """
    if not cutoff_hz or cutoff_hz <= 0:
        return sound
    # Praat "Filter (pass Hann band)...": to-frequency 0 means Nyquist.
    return praat.call(sound, "Filter (pass Hann band)...",
                      float(cutoff_hz), 0.0, float(smoothing_hz))


def pre_emphasis_alpha(from_hz, sampling_hz):
    """First-difference coefficient for pre-emphasis above *from_hz*.

    ``α = exp(−2π·from_hz / sampling_hz)``, Praat's definition, so a corner
    frequency means the same thing at every sampling rate.  0 when off, which
    is also the coefficient of an identity filter.
    """
    if not from_hz or from_hz <= 0:
        return 0.0
    return math.exp(-2.0 * math.pi * from_hz / sampling_hz)


def pre_emphasize(sound, from_hz):
    """Return *sound* pre-emphasised above *from_hz*: ``y[n] = x[n] − α·x[n−1]``.

    Tilts the spectrum up by 6 dB/octave above the corner, so a weak high
    band is not swamped by the low one.  Praat's own filter rescales its
    output to a 0.99 peak; this one does not, so levels survive it.  A
    corner <= 0 returns the sound unchanged.
    """
    alpha = pre_emphasis_alpha(from_hz, sound.sampling_frequency)
    if alpha == 0.0:
        return sound
    x = sound.values
    y = x.copy()
    y[:, 1:] -= alpha * x[:, :-1]
    return parselmouth.Sound(y, sampling_frequency=sound.sampling_frequency,
                             start_time=sound.xmin)


@functools.lru_cache(maxsize=128)
def _dpss_tapers(n, nw, k):
    """The *k* DPSS tapers of length *n* for time-bandwidth product *nw*.

    Solving the tridiagonal eigenproblem behind these tapers dominates a
    multitaper spectrum -- around 90% of the cost at the window lengths we
    analyse -- while a trajectory slides one fixed-width window along a
    segment, so every frame asks for the identical taper set.  Caching turns
    that into one solve per distinct window length.  The array is returned
    read-only: callers share the cached copy and must not write to it.
    """
    from scipy.signal.windows import dpss
    tapers = dpss(n, nw, k)
    tapers.flags.writeable = False
    return tapers


# Mean of w² for Praat's tapers: the single-taper spectrum is divided by the
# taper's energy so its bins sum to the window's mean square. The textbook
# shapes match Praat's own to within 0.6% per sample, well under 0.05 dB.
_TAPER_MEAN_SQUARE = {
    parselmouth.WindowShape.HAMMING: 0.54 ** 2 + 0.46 ** 2 / 2.0,
    parselmouth.WindowShape.HANNING: 0.375,
}


def spectrum_of(sound, t0, t1, window_shape=None, estimator="single_taper",
                mt_nw=DEFAULT_SPECTRAL_MT_NW, mt_k=DEFAULT_SPECTRAL_MT_K):
    """One-sided power spectrum over [*t0*, *t1*] as ``(freqs_hz, power)``.

    Both estimators return the same shape of thing, so everything downstream —
    moments, band limits, energy ratios, levels — works from one array rather
    than each estimator carrying its own arithmetic. Power is calibrated: each
    bin holds its share of the window's mean square (Pa²), so a band's bins
    sum to that band's mean square. The scale is a single factor per window,
    so moments and ratios do not depend on it.

    Returns ``(None, None)`` when the region is too short to analyse.
    """
    if t1 <= t0:
        return None, None
    try:
        if estimator == "multitaper":
            part = sound.extract_part(
                t0, t1, parselmouth.WindowShape.RECTANGULAR, 1.0, False)
            x = np.asarray(part.values[0], dtype=float)
            k_eff = int(min(mt_k, x.size - 1))
            if x.size < 8 or k_eff < 1:
                return None, None
            freqs = np.fft.rfftfreq(x.size, d=1.0 / sound.sampling_frequency)
            tapers = _dpss_tapers(x.size, float(mt_nw), k_eff)
            spec = np.fft.rfft(x * tapers, axis=1)
            psd = (spec.real ** 2 + spec.imag ** 2).sum(axis=0)
            # DPSS tapers carry unit energy
            return freqs, psd * (2.0 / (x.size * k_eff))

        shape = window_shape or parselmouth.WindowShape.HAMMING
        part = sound.extract_part(t0, t1, shape, 1.0, False)
        x = np.asarray(part.values[0], dtype=float)
        if x.size < 4:
            return None, None
        freqs = np.fft.rfftfreq(x.size, d=1.0 / sound.sampling_frequency)
        spec = np.fft.rfft(x)
        taper_energy = x.size * _TAPER_MEAN_SQUARE.get(shape, 1.0)
        return freqs, (spec.real ** 2 + spec.imag ** 2) * (
            2.0 / (x.size * taper_energy))
    except Exception:
        return None, None


def band_mask(freqs, band_low, band_high):
    """Which bins of *freqs* fall inside the analysis band."""
    if freqs is None:
        return None
    m = np.ones(freqs.shape, dtype=bool)
    if band_low:
        m &= freqs >= band_low
    if band_high:
        m &= freqs <= band_high
    return m


def band_energy_ratio(freqs, power, low_band, high_band):
    """Power in *high_band* over power in *low_band*, in dB.

    Deliberately blunt: it says whether there is energy up there without
    caring how the spectrum is shaped, which makes it far steadier than a
    moment on short or noisy segments. In dB because raw ratios are bounded
    below by zero and badly skewed, which makes their means misleading.
    """
    if freqs is None or power is None:
        return np.nan
    lo = band_mask(freqs, *low_band)
    hi = band_mask(freqs, *high_band)
    if lo is None or not lo.any() or not hi.any():
        return np.nan
    p_lo = float(np.asarray(power)[lo].sum())
    p_hi = float(np.asarray(power)[hi].sum())
    if not np.isfinite(p_lo) or not np.isfinite(p_hi) or p_hi <= 0:
        return np.nan
    return 10.0 * math.log10(p_hi / max(p_lo, RATIO_EPSILON))


def long_term_average_spectrum(sound, window=HF_LTAS_WINDOW,
                               active_db=HF_SPEECH_ACTIVE_DB):
    """Welch LTAS of the whole *sound*, as ``(freqs_hz, power_db)``.

    Hann-tapered frames of *window* samples at 50% overlap, averaged over the
    speech-active ones — those within *active_db* of the loudest frame.
    Silence carries nothing but the noise floor, and averaging it in would
    make a recording look narrower than it is; when too few frames are active
    to average, every frame is used instead.

    Returns ``(None, None)`` for a sound shorter than one frame.
    """
    gated = _speech_active_frames(sound, window, active_db)
    if gated is None:
        return None, None
    frames, taper, _, active = gated
    n = taper.size

    # Energy came from the time domain, so only the frames that survive the
    # gate are ever transformed.
    total = np.zeros(n // 2 + 1)
    for lo in range(0, active.size, HF_LTAS_BLOCK):
        block = frames[active[lo:lo + HF_LTAS_BLOCK]] * taper
        spec = np.fft.rfft(block, axis=1)
        total += (spec.real ** 2 + spec.imag ** 2).sum(axis=0)

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sound.sampling_frequency))
    return freqs, 10.0 * np.log10(
        np.maximum(total / active.size, RATIO_EPSILON))


def _speech_active_frames(sound, window=HF_LTAS_WINDOW,
                          active_db=HF_SPEECH_ACTIVE_DB):
    """Hann frames of *sound* and which of them carry speech.

    Frames are *window* samples at 50% overlap; a frame is speech-active
    when its energy is within *active_db* of the loudest, and when too few
    are, every frame is. Returns ``(frames, taper, energy, active)`` —
    *frames* untapered, *energy* the tapered energy of each, *active* the
    indices of the speech-active ones — or None for a sound shorter than one
    frame.
    """
    try:
        x = np.asarray(sound.values[0], dtype=float)
        sr = float(sound.sampling_frequency)
    except Exception:
        return None
    n = int(window)
    if x.size < n or n < 8 or sr <= 0:
        return None

    taper = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 2]

    # Frames are tapered in blocks throughout. A long recording runs to tens
    # of thousands of them, and materialising every tapered frame at once
    # would cost hundreds of megabytes for a number that is only an average.
    energy = np.empty(frames.shape[0])
    for lo in range(0, frames.shape[0], HF_LTAS_BLOCK):
        block = frames[lo:lo + HF_LTAS_BLOCK] * taper
        energy[lo:lo + HF_LTAS_BLOCK] = (block ** 2).sum(axis=1)

    energy_db = 10.0 * np.log10(np.maximum(energy, RATIO_EPSILON))
    active = np.nonzero(energy_db >= energy_db.max() - active_db)[0]
    if active.size < HF_MIN_ACTIVE_FRAMES:
        active = np.arange(frames.shape[0])
    return frames, taper, energy, active


def speech_level_db(sound, window=HF_LTAS_WINDOW,
                    active_db=HF_SPEECH_ACTIVE_DB):
    """The recording's speech level: mean power of its speech-active frames.

    In dB SPL (re :data:`P_REF_PA`), gated exactly as the LTAS behind
    :func:`estimate_hf_cutoff` is, so silence and pauses do not pull it down.
    It is the file-level reference a token's level is compared against, and
    removes recording gain from that comparison. NaN for a sound shorter than
    one frame or holding no signal.
    """
    gated = _speech_active_frames(sound, window, active_db)
    if gated is None:
        return np.nan
    _, taper, energy, active = gated
    ms = float(energy[active].mean()) / float((taper ** 2).sum())
    if not np.isfinite(ms) or ms <= 0:
        return np.nan
    return 10.0 * math.log10(ms / P_REF_PA ** 2)


def clipped_percent(sound, tolerance=CLIP_PEAK_TOLERANCE,
                    min_run=CLIP_MIN_RUN):
    """Percentage of samples sitting in flat tops at the file's own peaks.

    Each polarity is judged against its own peak, since a chain with a DC
    offset clips one side before the other. A sample counts when it lies
    within *tolerance* of that peak and belongs to a run of at least
    *min_run* consecutive such samples — a clipped waveform, not a clean one
    that brushes its peak. Every channel is checked. NaN for a silent or
    unreadable sound.
    """
    try:
        x = np.asarray(sound.values, dtype=float)
    except Exception:
        return np.nan
    if x.size == 0:
        return np.nan
    if not np.all(np.isfinite(x)) or not np.abs(x).max() > 0:
        return np.nan
    clipped = 0
    for sign in (1.0, -1.0):
        peak = float((sign * x).max())
        if peak <= 0:
            continue
        for channel in sign * x:
            at_peak = np.concatenate(([0], (channel >= peak * tolerance)
                                      .astype(np.int8), [0]))
            edges = np.flatnonzero(np.diff(at_peak))
            runs = edges[1::2] - edges[::2]
            clipped += int(runs[runs >= min_run].sum())
    return 100.0 * clipped / x.size


def _smooth_db(db, freqs, span_hz=HF_SMOOTH_HZ):
    """Moving average of *db* over a *span_hz* window, edges included.

    Dividing by the number of contributing bins rather than the kernel width
    keeps the first and last bins at their own level instead of dragging them
    toward zero, which would otherwise fake a rolloff at Nyquist.
    """
    if freqs.size < 2:
        return db
    bin_hz = float(freqs[1] - freqs[0])
    width = max(1, int(round(span_hz / bin_hz)))
    if width <= 1:
        return db
    kernel = np.ones(width)
    return (np.convolve(db, kernel, mode="same")
            / np.convolve(np.ones_like(db), kernel, mode="same"))


def estimate_hf_cutoff(sound, margin_db=HF_CUTOFF_MARGIN_DB,
                       floor_from_hz=HF_NOISE_FLOOR_FROM_HZ,
                       smooth_hz=HF_SMOOTH_HZ):
    """The highest frequency (Hz) at which *sound* still carries signal.

    The file's own noise floor is the minimum of its smoothed LTAS above
    *floor_from_hz*; the cutoff is the highest frequency clearing that floor
    by *margin_db*. Calibrating against the file itself rather than an
    absolute level is what makes the answer comparable across recordings of
    different gain — and why it is not simply the highest frequency holding
    any energy, which is always Nyquist since the noise floor spans the whole
    spectrum.

    What it locates is the recording's rolloff edge, which every digitised
    file has: the anti-alias filter of the chain that produced it, sitting
    just under Nyquist on a full-bandwidth file and wherever the lowpassing
    happened on a degraded one. A spectrum still at full level at Nyquist has
    no edge to find and the answer will be low — but no ADC produces one.

    Returns NaN when the sound is too short to analyse or holds no signal.
    """
    freqs, db = long_term_average_spectrum(sound)
    if freqs is None:
        return np.nan
    smoothed = _smooth_db(db, freqs, smooth_hz)
    above = freqs >= floor_from_hz
    if not above.any():
        return np.nan
    floor = float(smoothed[above].min())
    clears = np.nonzero(smoothed >= floor + margin_db)[0]
    if clears.size == 0:
        return np.nan
    return float(freqs[clears[-1]])


def spectral_flatness(power):
    """Wiener entropy of *power*: geometric over arithmetic mean, in [0, 1].

    Near 1 for a flat, noise-like spectrum; near 0 for one dominated by peaks
    or harmonics. Scale-free, so recording gain cancels. Bins with no power
    are floored a long way under the loudest rather than dropped, so a
    band-limited stretch still reads as peaked.
    """
    if power is None:
        return np.nan
    p = np.asarray(power, dtype=float)
    if p.size == 0 or not np.all(np.isfinite(p)):
        return np.nan
    peak = p.max()
    if peak <= 0:
        return np.nan
    p = np.maximum(p, peak * 1e-12)
    return float(np.exp(np.log(p).mean()) / p.mean())


def band_level_db(freqs, power, band):
    """Level of the energy in *band*, in dB SPL (re :data:`P_REF_PA`).

    *power* must be calibrated as :func:`spectrum_of` returns it, so the
    band's bins sum to its mean square.
    """
    if freqs is None or power is None:
        return np.nan
    m = band_mask(freqs, *band)
    if not m.any():
        return np.nan
    ms = float(np.asarray(power)[m].sum())
    if not np.isfinite(ms) or ms <= 0:
        return np.nan
    return 10.0 * math.log10(ms / P_REF_PA ** 2)


def compute_spectral_moments(sound, t0, t1, window_shape, power=SPECTRAL_MOMENT_POWER):
    """Compute the four spectral moments over [*t0*, *t1*] of *sound*.

    Applies *window_shape* as an analysis taper, converts to a power
    spectrum, and returns ``(cog, sd, skewness, kurtosis)`` in Hz-based
    units (skewness/kurtosis dimensionless).  Any high-pass filtering
    should already be applied to *sound*.  Returns four NaNs if the region
    is empty or Praat fails.
    """
    nan4 = (np.nan, np.nan, np.nan, np.nan)
    if t1 <= t0:
        return nan4
    try:
        part = sound.extract_part(t0, t1, window_shape, 1.0, False)
        spectrum = part.to_spectrum()
        return (
            spectrum.get_centre_of_gravity(power),
            spectrum.get_standard_deviation(power),
            spectrum.get_skewness(power),
            spectrum.get_kurtosis(power),
        )
    except Exception:
        return nan4


def _moments_from_power(freqs, power, moment_power=SPECTRAL_MOMENT_POWER):
    """Return (COG, SD, skew, kurt) from a power spectrum over *freqs* (Hz).

    Matches Praat's convention (verified against parselmouth): moments are
    scale-invariant ratios weighted by ``power ** (moment_power / 2)``, and
    kurtosis is EXCESS (a Gaussian spectrum yields 0).
    """
    w = np.asarray(power, dtype=float)
    if moment_power != 2.0:
        w = np.power(np.maximum(w, 0.0), moment_power / 2.0)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        return np.nan, np.nan, np.nan, np.nan
    f = np.asarray(freqs, dtype=float)
    cog = float((f * w).sum() / s)
    var = float(((f - cog) ** 2 * w).sum() / s)
    sd = math.sqrt(var) if var > 0 else 0.0
    if sd <= 0:
        return cog, sd, np.nan, np.nan
    skew = float(((f - cog) ** 3 * w).sum() / s / sd ** 3)
    kurt = float(((f - cog) ** 4 * w).sum() / s / sd ** 4) - 3.0
    return cog, sd, skew, kurt


def compute_spectral_moments_multitaper(sound, t0, t1, nw, k,
                                        power=SPECTRAL_MOMENT_POWER):
    """Multitaper spectral moments over [*t0*, *t1*] of *sound*.

    Averages the power spectra of *k* orthogonal DPSS (Slepian) tapers with
    time-bandwidth product *nw* to reduce estimation variance on short
    windows, then computes moments with the same convention as the
    single-taper path (§_moments_from_power).  Returns four NaNs on failure.
    """
    nan4 = (np.nan, np.nan, np.nan, np.nan)
    if t1 <= t0:
        return nan4
    try:
        from scipy.signal.windows import dpss
        part = sound.extract_part(
            t0, t1, parselmouth.WindowShape.RECTANGULAR, 1.0, False)
        samples = np.asarray(part.values[0], dtype=float)
        n = samples.size
        k_eff = int(min(k, n - 1))
        if n < 8 or k_eff < 1:
            return nan4
        sr = sound.sampling_frequency
        tapers = dpss(n, nw, k_eff)                 # (k_eff, n)
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        psd = np.zeros(freqs.size, dtype=float)
        for taper in tapers:
            spec = np.fft.rfft(samples * taper)
            psd += (spec.real ** 2 + spec.imag ** 2)
        psd /= k_eff
        return _moments_from_power(freqs, psd, power)
    except Exception:
        return nan4


def measure_window(sound, t0, t1, *, window_shape=None,
                   estimator=DEFAULT_SPECTRAL_ESTIMATOR,
                   mt_nw=DEFAULT_SPECTRAL_MT_NW, mt_k=DEFAULT_SPECTRAL_MT_K,
                   band_low=DEFAULT_BAND_LOW_HZ,
                   band_high=DEFAULT_BAND_HIGH_HZ,
                   ratio_low=DEFAULT_RATIO_LOW_BAND,
                   ratio_high=DEFAULT_RATIO_HIGH_BAND,
                   power=SPECTRAL_MOMENT_POWER):
    """Every per-window spectral measure, in :data:`SPECTRAL_TRACK_NAMES` order.

    Both estimators reach the same arithmetic here, differing only in how the
    spectrum was estimated, so a measure means the same thing whichever is
    chosen. The moments and the flatness are taken over [*band_low*,
    *band_high*] rather than to the file's Nyquist, which would otherwise
    make recordings of different sample rates incomparable. The high-band
    level is the level of the ratio's high band — the numerator of the ratio.

    Returns ``(cog, sd, skewness, kurtosis, band_ratio_db, flatness,
    high_band_db)``, NaN where a quantity could not be measured.
    """
    freqs, power_spec = spectrum_of(sound, t0, t1, window_shape,
                                    estimator, mt_nw, mt_k)
    if freqs is None:
        return (np.nan,) * len(SPECTRAL_TRACK_NAMES)
    ratio = band_energy_ratio(freqs, power_spec, ratio_low, ratio_high)
    hb_db = band_level_db(freqs, power_spec, ratio_high)
    m = band_mask(freqs, band_low, band_high)
    if m is None or not m.any():
        return (np.nan, np.nan, np.nan, np.nan, ratio, np.nan, hb_db)
    cog, sd, skew, kurt = _moments_from_power(freqs[m], power_spec[m], power)
    flat = spectral_flatness(power_spec[m])
    return (cog, sd, skew, kurt, ratio, flat, hb_db)


def compute_spectral_trajectory(sound, seg_xmin, seg_xmax, *,
                                win_ms=DEFAULT_TRAJ_WIN_MS,
                                hop_ms=DEFAULT_TRAJ_HOP_MS,
                                norm_points=DEFAULT_TRAJ_NORM_POINTS,
                                estimator=DEFAULT_SPECTRAL_ESTIMATOR,
                                window_shape=None,
                                mt_nw=DEFAULT_SPECTRAL_MT_NW,
                                mt_k=DEFAULT_SPECTRAL_MT_K,
                                band_low=DEFAULT_BAND_LOW_HZ,
                                band_high=DEFAULT_BAND_HIGH_HZ,
                                ratio_low=DEFAULT_RATIO_LOW_BAND,
                                ratio_high=DEFAULT_RATIO_HIGH_BAND):
    """Time-normalised spectral tracks across [*seg_xmin*, *seg_xmax*].

    Slides a narrow window (*win_ms*) by *hop_ms* across the segment, keeping
    every frame fully inside it, and takes every :func:`measure_window`
    measure per frame.
    Each raw track is then resampled to *norm_points* equally spaced samples
    over normalised time tau in [0, 1].

    Returns ``{moment_name: np.ndarray(norm_points)}`` — a moment maps to
    ``None`` when more than half its frames are unmeasurable.  Returns
    ``None`` when the segment cannot host at least ``MIN_TRAJ_FRAMES``
    frames.
    """
    win_s = win_ms / 1000.0
    hop_s = hop_ms / 1000.0
    if win_s <= 0 or hop_s <= 0:
        return None
    first = seg_xmin + win_s / 2.0
    last = seg_xmax - win_s / 2.0
    if last < first:
        return None
    n_frames = int(math.floor((last - first) / hop_s)) + 1
    if n_frames < MIN_TRAJ_FRAMES:
        return None

    centres = first + np.arange(n_frames) * hop_s
    tracks = {m: np.full(n_frames, np.nan) for m in SPECTRAL_TRACK_NAMES}
    for i, centre in enumerate(centres):
        t0, t1 = centre - win_s / 2.0, centre + win_s / 2.0
        vals = measure_window(
            sound, t0, t1, window_shape=window_shape, estimator=estimator,
            mt_nw=mt_nw, mt_k=mt_k, band_low=band_low, band_high=band_high,
            ratio_low=ratio_low, ratio_high=ratio_high)
        for name, val in zip(SPECTRAL_TRACK_NAMES, vals):
            tracks[name][i] = val

    src_tau = np.linspace(0.0, 1.0, n_frames)
    tgt_tau = np.linspace(0.0, 1.0, norm_points)
    out = {}
    for name, raw in tracks.items():
        valid = np.isfinite(raw)
        n_valid = int(valid.sum())
        # More than half the frames unmeasurable -> the track is unusable
        if n_valid < 2 or n_valid * 2 < n_frames:
            out[name] = None
            continue
        # np.interp fills interior gaps linearly and clamps at the edges
        filled = np.interp(src_tau, src_tau[valid], raw[valid])
        out[name] = np.interp(tgt_tau, src_tau, filled)
    return out


def dct_coefficients(track, n_coeffs, norm=TRAJ_DCT_NORM):
    """First *n_coeffs* DCT-II coefficients of a normalised track.

    k0 is the mean level, k1 the overall slope (does the moment rise or fall
    through the segment?), k2 curvature, k3 finer detail.  A fixed
    normalisation (*norm*) keeps coefficients comparable across segments of
    different original duration, since every track is resampled to the same
    length first.
    """
    from scipy.fft import dct
    coeffs = dct(np.asarray(track, dtype=float), type=2, norm=norm)
    out = np.full(n_coeffs, np.nan)
    take = min(n_coeffs, coeffs.size)
    out[:take] = coeffs[:take]
    return out


# ---------------------------------------------------------------------------
# CSV Export Helpers
# ---------------------------------------------------------------------------

# One CSV row's anchoring unit. Shares xmin/xmax/text with Interval so the
# measure/label helpers treat interval spans and points uniformly; a point
# is a zero-width unit (xmin == xmax == time, text == mark). prev/next hold
# the immediately adjacent unit's label on the primary tier ("" at an edge
# or an unlabelled neighbour), for optional context columns.
# *alignment* is None unless the phoneme and allophone tiers were reconciled;
# a unit whose alignment is "deletion" describes a sound that was not produced,
# so it has labels but nothing to measure.
_RowUnit = namedtuple(
    "_RowUnit", ["xmin", "xmax", "text", "is_point", "prev", "next",
                 "alignment", "realised"])
_RowUnit.__new__.__defaults__ = (None, None)


def _get_formant_at_time(fd, time_s):
    """Return (F1, F2, F3) at *time_s*, interpolating between nearest frames.

    If the exact time matches a frame (within half a time step), return that
    frame's values directly.  Otherwise linearly interpolate between the two
    bracketing frames.  Returns NaN for any formant that is NaN in both
    bracketing frames.
    """
    if fd is None or fd.n_frames == 0:
        return (np.nan, np.nan, np.nan)

    times = fd.times
    half_step = (fd.time_step or 0.005) / 2.0

    # Find nearest frame
    idx = int(np.argmin(np.abs(times - time_s)))

    # Close enough to an exact frame?
    if abs(times[idx] - time_s) <= half_step:
        return tuple(float(fd.values[f, idx]) for f in range(3))

    # Determine bracketing frames
    if time_s < times[idx]:
        lo, hi = max(0, idx - 1), idx
    else:
        lo, hi = idx, min(fd.n_frames - 1, idx + 1)

    if lo == hi:
        return tuple(float(fd.values[f, lo]) for f in range(3))

    # Linear interpolation factor
    t_lo, t_hi = times[lo], times[hi]
    frac = (time_s - t_lo) / (t_hi - t_lo) if t_hi != t_lo else 0.0

    result = []
    for f in range(3):
        v_lo = fd.values[f, lo]
        v_hi = fd.values[f, hi]
        if np.isnan(v_lo) and np.isnan(v_hi):
            result.append(np.nan)
        elif np.isnan(v_lo):
            result.append(float(v_hi))
        elif np.isnan(v_hi):
            result.append(float(v_lo))
        else:
            result.append(float(v_lo + frac * (v_hi - v_lo)))
    return tuple(result)


def _find_containing_interval(tier, xmin, xmax):
    """Return the Interval in *tier* that contains [xmin, xmax], or None."""
    for iv in tier.intervals:
        if iv.xmin <= xmin + TIME_EPS and iv.xmax >= xmax - TIME_EPS:
            return iv
    return None


def _find_containing_interval_for_point(tier, time_s):
    """Return the Interval in *tier* that contains *time_s*, or None."""
    for iv in tier.intervals:
        if iv.xmin - TIME_EPS <= time_s <= iv.xmax + TIME_EPS:
            return iv
    return None


# ---------------------------------------------------------------------------
# IPA / SAMPA / X-SAMPA classification helpers
# ---------------------------------------------------------------------------

def _load_ipa_chart(csv_path):
    """Parse the IPA symbol chart CSV into a dict keyed by notation system.

    Returns ``{'ipa': {symbol: props}, 'sampa': {...}, 'xsampa': {...}}``
    where *props* is a dict with keys: type, subtype, height, fronting,
    rounding, length, voicing, place, manner, status, note.

    *status* is blank for symbols on the official IPA chart, otherwise
    ``extended`` (in common use beyond it), ``extipa`` (extensions for
    disordered speech) or ``obsolete``; *note* says what a symbol is when
    its properties alone do not.  Symbols with no SAMPA form leave that
    column blank and appear only under ``'ipa'``.
    """
    with open(csv_path, "r", encoding="utf-8") as fh:
        raw_lines = [ln for ln in fh if not ln.strip().startswith("#")]
    reader = csv.DictReader(io.StringIO("".join(raw_lines)))
    chart = {"ipa": {}, "sampa": {}, "xsampa": {}}
    prop_keys = ["type", "subtype", "height", "fronting", "rounding",
                 "length", "voicing", "place", "manner", "status", "note"]
    for row in reader:
        # Rows written before the trailing columns existed leave them None.
        props = {k: (row.get(k) or "").strip() for k in prop_keys}
        for notation in ("ipa", "sampa", "xsampa"):
            sym = (row.get(notation) or "").strip()
            if sym:
                chart[notation][sym] = props
    return chart


def _chart_policy(notation):
    """A :class:`label_check.LabelPolicy` accepting *notation*'s symbols.

    Whatever the label classifier recognises passes: chart symbols, with
    diacritics stripped, and vowel sequences read as diphthongs.  Raises
    when the chart cannot be read.
    """
    lookup = _load_ipa_chart(_IPA_CHART_PATH)[notation]
    vowels = _build_known_vowels(lookup)

    def accept(label):
        return _classify_label(label, lookup, notation, vowels)[2]
    return label_check.LabelPolicy(accept, frozenset(lookup),
                                   label_check.UNKNOWN_SYMBOL)


def _build_known_vowels(chart_lookup):
    """Return set of single-character vowel symbols from *chart_lookup*."""
    return {sym for sym, props in chart_lookup.items()
            if props.get("type") == "vowel" and len(sym) == 1}


def _classify_label(label, chart_lookup, notation, known_vowels):
    """Classify a single TextGrid label using the IPA chart.

    Returns ``(properties_dict, modifiers_list, matched_bool)``.
    """
    label = label.strip()
    if is_empty_label(label):
        return {}, [], True

    # Exact lookup
    if label in chart_lookup:
        return dict(chart_lookup[label]), [], True

    # Diacritic stripping
    if notation == "ipa":
        diac_list = _IPA_COMBINING_DIACRITICS
    else:
        diac_list = _DIACRITIC_SUFFIXES

    modifiers = []
    base = label
    changed = True
    while changed:
        changed = False
        for suffix, feature in diac_list:
            if base.endswith(suffix) and len(base) > len(suffix):
                base = base[:-len(suffix)]
                feat_name = feature
                # Avoid duplicating "voiceless"/"long" if already a base property
                if feat_name == "voiceless":
                    feat_name = "voiceless_diac"
                elif feat_name == "long":
                    feat_name = "long_diac"
                elif feat_name == "dental":
                    feat_name = "dental_diac"
                if feat_name not in modifiers:
                    modifiers.append(feat_name)
                changed = True
                # Try lookup after each strip
                if base in chart_lookup:
                    return dict(chart_lookup[base]), modifiers, True
                break  # restart loop for greedy matching

    # After full stripping, try lookup once more
    if base in chart_lookup:
        return dict(chart_lookup[base]), modifiers, True

    # Auto-detect diphthong: remaining is 2+ chars all in known vowels
    if len(base) >= 2 and all(ch in known_vowels for ch in base):
        props = {"type": "vowel", "subtype": "diphthong",
                 "voicing": "voiced", "length": "short"}
        return props, modifiers, True

    # Unmatched
    return {}, modifiers, False


def _units_for(primary_tier, non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """Row units for a primary tier: labelled intervals, or all points.

    Each unit carries the label of its immediately adjacent neighbour on
    the primary tier (by time) — the previous/next interval (Praat tiers
    tile, so an empty neighbour is a real pause and reads as "") or the
    previous/next point.  Edges have "" for the missing side.  Intervals
    carrying a *non_speech* label are not units.
    """
    if primary_tier.tier_class == "IntervalTier":
        ivs = primary_tier.intervals
        units = []
        for i, iv in enumerate(ivs):
            if is_empty_label(iv.text, non_speech):
                continue
            prev = ivs[i - 1].text if i > 0 else ""
            nxt = ivs[i + 1].text if i + 1 < len(ivs) else ""
            units.append(_RowUnit(iv.xmin, iv.xmax, iv.text, False,
                                  prev, nxt))
        return units
    pts = primary_tier.points
    return [_RowUnit(p.time, p.time, p.mark, True,
                     pts[i - 1].mark if i > 0 else "",
                     pts[i + 1].mark if i + 1 < len(pts) else "")
            for i, p in enumerate(pts)]


def _labelled_within(unit, tier,
                     non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """Labelled intervals of *tier* lying inside *unit*.

    A tier finer than the row unit subdivides it — a stop's closure and
    release inside its phoneme — and each of those parts is worth
    reporting separately. Unlabelled stretches are skipped: they mark
    where the tier has nothing to say.
    """
    if tier is None or tier.tier_class != "IntervalTier":
        return []
    return [iv for iv in tier.intervals
            if not is_empty_label(iv.text, non_speech)
            and iv.xmin >= unit.xmin - TIME_EPS
            and iv.xmax <= unit.xmax + TIME_EPS]


def _subdividing_labels(tier_name, tmap_units,
                        non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """Distinct labels of *tier_name* where it subdivides a row unit.

    Empty when the tier matches the row unit one for one, or is coarser:
    that is a correspondence rather than a subdivision, and splitting on
    it would give a column for every label in the inventory.
    """
    labels = []
    for tmap, units in tmap_units:
        tier = tmap.get(tier_name)
        for u in units:
            inside = _labelled_within(u, tier, non_speech)
            if len(inside) < 2:
                continue
            for iv in inside:
                lab = iv.text.strip()
                if lab not in labels:
                    labels.append(lab)
    return labels


def _scan_row_units(textgrid_dir, primary_tier_name, max_files=5,
                    non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """(tier map, row units) pairs read from the first few TextGrids.

    The pairs are what ``_subdividing_labels`` consumes. Only *max_files*
    grids are read: this runs from a wizard page's validation, where a walk
    over a whole corpus would stall the UI, and a tier that subdivides the
    primary one does so in every file that carries it — a handful is ample
    to see it. Files without the primary tier, or with it as a point tier,
    are skipped; so is anything that will not parse.
    """
    scanned = []
    try:
        names = sorted(os.listdir(textgrid_dir))
    except OSError:
        return scanned
    for fn in names:
        if not fn.lower().endswith(".textgrid"):
            continue
        try:
            tg = TextGrid.from_file(os.path.join(textgrid_dir, fn))
        except Exception:
            continue
        tmap = {t.name: t for t in tg.tiers}
        pri = tmap.get(primary_tier_name)
        if pri is None or pri.tier_class != "IntervalTier":
            continue
        scanned.append((tmap, _units_for(pri, non_speech)))
        if len(scanned) >= max_files:
            break
    return scanned


def _tiers_subdividing_primary(textgrid_dir, primary_tier_name, tier_names,
                               max_files=5,
                               non_speech=corpus_profile.DEFAULT_NON_SPEECH):
    """Which of *tier_names* cut the primary tier's intervals into parts.

    The same test the export itself applies when it decides whether a tier
    earns a column per sub-segment, so the answer here and the answer there
    agree. Returns the names in the order given, each paired with the labels
    it would produce: ``[("acoustic_segments", ["closure", "release"])]``.
    """
    others = [n for n in tier_names if n and n != primary_tier_name]
    if not others:
        return []
    scanned = _scan_row_units(textgrid_dir, primary_tier_name, max_files,
                              non_speech)
    if not scanned:
        return []
    found = []
    for name in others:
        labels = _subdividing_labels(name, scanned, non_speech)
        if labels:
            found.append((name, labels))
    return found


def _cat_label_columns(headers, cat_tier_names, context_name,
                       cat_prev_segment, cat_next_segment):
    """Which column holds the label behind each block of categorisation columns.

    Returns ``[(prefix, label column index), ...]``, in the order the blocks
    were built. A categorised tier's label sits in its own label column; a
    flanking prefix *is* the name of the column it classified. Both are found
    by name, so a pass over the finished rows can reach the label behind any
    ``<prefix>_*`` block without re-deriving the header layout.
    """
    sources = list(cat_tier_names)
    if cat_prev_segment:
        sources.append(f"{context_name}_prev")
    if cat_next_segment:
        sources.append(f"{context_name}_next")
    return [(name, headers.index(name)) for name in sources if name in headers]


def _reclassify_rejected_diphthongs(headers, rows, cat_label_cols, rejected):
    """Rewrite the classification of labels rejected as diphthongs.

    A rejected candidate is a vowel combination rather than a diphthong, so
    its ``_type`` reads "vowel", its ``_V_subtype`` "vowel-combination", and
    the vowel/consonant detail columns are emptied. Diacritic columns describe
    the label itself and stand. Driven from *cat_label_cols*, so a label
    rejected once reads the same way in the flanking columns as in the main
    ones rather than "diphthong" in one and not the other.
    """
    for row in rows:
        for prefix, label_idx in cat_label_cols:
            label_text = row[label_idx] if label_idx < len(row) else ""
            lbl = label_text.split(";")[0].strip() if label_text else ""
            if lbl not in rejected:
                continue
            for hi, h in enumerate(headers):
                if hi >= len(row):
                    continue
                if h == f"{prefix}_type":
                    row[hi] = "vowel"
                elif h == f"{prefix}_V_subtype":
                    row[hi] = "vowel-combination"
                elif (h.startswith(f"{prefix}_V_")
                      or h.startswith(f"{prefix}_C_")):
                    row[hi] = ""


def _build_csv_data(audio_dir, textgrid_dir, formants_dir,
                    selected_tiers, extract_formants, formant_mode,
                    point_tier_name, segment_tier_name,
                    percentage_markers, extract_durations,
                    duration_tier_names, bounds_tier_names=None,
                    primary_tier_name=None,
                    reconcile_allophone_tier=None,
                    progress_callback=None,
                    include_point_times=False,
                    time_step_ms=None,
                    extract_spectral=False, spectral_markers=None,
                    spectral_tier_name=None,
                    spectral_window_mode=DEFAULT_SPECTRAL_WINDOW_MODE,
                    spectral_w_prop=DEFAULT_SPECTRAL_W_PROP,
                    spectral_window_ms=DEFAULT_SPECTRAL_WINDOW_MS,
                    spectral_window_type="Hamming",
                    spectral_estimator=DEFAULT_SPECTRAL_ESTIMATOR,
                    spectral_mt_nw=DEFAULT_SPECTRAL_MT_NW,
                    spectral_mt_k=DEFAULT_SPECTRAL_MT_K,
                    extract_trajectory=False,
                    band_low_hz=DEFAULT_BAND_LOW_HZ,
                    band_high_hz=DEFAULT_BAND_HIGH_HZ,
                    ratio_low_band=DEFAULT_RATIO_LOW_BAND,
                    ratio_high_band=DEFAULT_RATIO_HIGH_BAND,
                    traj_moments=None,
                    traj_win_ms=DEFAULT_TRAJ_WIN_MS,
                    traj_hop_ms=DEFAULT_TRAJ_HOP_MS,
                    traj_norm_points=DEFAULT_TRAJ_NORM_POINTS,
                    traj_dct_coeffs=DEFAULT_TRAJ_DCT_COEFFS,
                    traj_include_track=True,
                    spectral_highpass_hz=DEFAULT_SPECTRAL_HIGHPASS_HZ,
                    spectral_preemph_hz=DEFAULT_SPECTRAL_PREEMPH_HZ,
                    spectral_min_window_ms=MIN_SPECTRAL_WINDOW_MS,
                    spectral_win_max_ms=PROP_SPECTRAL_WIN_MAX_MS,
                    include_prev_segment=False, include_next_segment=False,
                    context_tier_name=None,
                    categorise=False, cat_chart=None,
                    cat_notation="ipa", cat_tier_names=None,
                    cat_prev_segment=False, cat_next_segment=False,
                    cat_vowel_props=None, cat_consonant_props=None,
                    auto_diphthong_candidates=None,
                    unmatched_labels=None,
                    skipped_files=None,
                    non_speech_labels=corpus_profile.DEFAULT_NON_SPEECH):
    """Build CSV header and rows for batch formant/duration export.

    One row per unit of the PRIMARY tier (*primary_tier_name*): each
    labelled interval, or each point when the primary is a point tier.
    Defaults to the last selected interval tier when unset.  Every other
    column is matched to the row unit purely by time: other interval tiers
    contribute the label of the interval encapsulating the unit, or the
    "; "-joined labels of the intervals subdividing it; point tiers
    contribute the marks falling inside it.  A point primary contributes a
    single ``<tier>_time`` column (a point has no width).

    *include_prev_segment*/*include_next_segment* add ``<primary>_prev`` /
    ``<primary>_next`` columns holding the label of the immediately adjacent
    unit on the primary tier ("" at a corpus edge or an unlabelled/pause
    neighbour).

    Duration extraction is per tier: every name in *duration_tier_names*
    yields a ``<tier>_dur`` column; names also in *bounds_tier_names* gain
    ``<tier>_start``/``<tier>_end`` columns before it, carrying the bounds
    of the interval the row unit resolved to on that tier.

    *formant_mode* can be ``"at_points"``, ``"for_segments"``, or ``"both"``.
    At-points formants are WIDE: numbered column sets (``F1_<tier>1`` …
    ``F1_<tier>N``), sized by the corpus-wide maximum of points in one row
    token, filled in time order.
    When *time_step_ms* is set, segment formant columns use fixed time offsets
    (ms from onset) instead of percentage markers.
    When *categorise* is True, classification columns are appended.
    *cat_prev_segment*/*cat_next_segment* extend that classification to the
    flanking labels, adding ``<context>_prev_*`` / ``<context>_next_*``
    columns alongside the ``<tier>_*`` ones.  Each needs its matching
    *include_prev_segment*/*include_next_segment* column to read from.
    Spectral extraction also adds four columns beside the filename, constant
    for every row a file contributed: ``hf_cutoff_hz``, the recording's own
    upper frequency limit (see ``estimate_hf_cutoff``);
    ``pre_emphasis_alpha``, the coefficient *spectral_preemph_hz* came to at
    the file's sampling rate (0 when off); ``speech_level_db``, the level the
    ``hbrel`` columns are relative to (see ``speech_level_db``); and
    ``clipped_pct`` (see ``clipped_percent``).  Pre-emphasis and the high-pass
    are applied once to the whole waveform, before any window or taper, and
    are shared by the moments and the trajectories.

    *auto_diphthong_candidates* and *unmatched_labels* are mutable sets
    that collect data for post-processing. *skipped_files* is a mutable
    list collecting (filename, reason) for audio files that produced no
    rows (no matching TextGrid, an unreadable one, or one lacking the
    row tier).
    Returns (headers: list[str], rows: list[list[str|float]]).
    """
    if cat_tier_names is None:
        cat_tier_names = []
    if cat_vowel_props is None:
        cat_vowel_props = []
    if cat_consonant_props is None:
        cat_consonant_props = []
    do_at_points = formant_mode in ("at_points", "both") if extract_formants else False
    do_for_segments = formant_mode in ("for_segments", "both") if extract_formants else False
    time_mode = time_step_ms is not None and do_for_segments

    if spectral_markers is None:
        spectral_markers = []
    spectral_shape = _spectral_window_shape(spectral_window_type)
    if traj_moments is None:
        traj_moments = list(DEFAULT_TRAJ_MOMENTS)
    # Keep a stable, canonical order regardless of how they were supplied
    traj_moments = [m for m in SPECTRAL_TRACK_NAMES if m in set(traj_moments)]

    audio_files = audio_files_in(audio_dir)

    bounds_set = set(bounds_tier_names or [])

    # The PRIMARY tier drives the rows. Default to the last selected
    # interval tier (preserves prior behaviour when unset).
    if primary_tier_name is None:
        for t in reversed(selected_tiers):
            if t.tier_class == "IntervalTier":
                primary_tier_name = t.name
                break
    primary_is_point = any(
        t.name == primary_tier_name and t.tier_class == "TextTier"
        for t in selected_tiers)

    def _spectral_segments(unit, tmap):
        """Labelled intervals on the spectral tier that lie inside *unit*.

        A stop marked with a closure and a release has two, and sampling one
        of them for the row would report numbers from an arbitrary half of the
        sound. When the spectral tier is the primary tier, or is coarser than
        it, this is the single containing interval as before.
        """
        if not spectral_tier_name or spectral_tier_name == primary_tier_name:
            return [unit]
        t = tmap.get(spectral_tier_name)
        if t is None or t.tier_class != "IntervalTier":
            return []
        inside = _labelled_within(unit, t, non_speech_labels)
        if inside:
            return inside
        # Coarser than the row unit: one containing interval, so nothing is
        # subdivided and the plain column names still apply.
        civ = _find_containing_interval(t, unit.xmin, unit.xmax)
        if civ is None:
            civ = _find_containing_interval_for_point(
                t, (unit.xmin + unit.xmax) / 2)
        if civ is None or is_empty_label(civ.text, non_speech_labels):
            return []
        return [civ]

    # Pre-scan TextGrids for corpus-dependent column counts: the longest
    # segment (time-step sampling columns) and the most target points in any
    # one row unit (wide FN_<tier>N at-point columns).
    time_offsets_ms = []
    max_targets = 0
    target_marks = []
    # Wide columns are named after the labels that fill them, so the corpus
    # has to be surveyed for which labels occur. First-appearance order keeps
    # them in the order they occur in the sound — a closure before its release.
    spectral_labels = []
    duration_labels = {}
    _scan_needed = [tn for tn in (duration_tier_names or [])
                    if tn != primary_tier_name] if extract_durations else []
    if _scan_needed or ((extract_spectral or extract_trajectory)
                        and spectral_tier_name
                        and spectral_tier_name != primary_tier_name):
        scanned = []
        for af in audio_files:
            bn = os.path.splitext(af)[0]
            tg_path = None
            for ext in (".TextGrid", ".textgrid"):
                candidate = os.path.join(textgrid_dir, bn + ext)
                if os.path.exists(candidate):
                    tg_path = candidate
                    break
            if tg_path is None:
                continue
            try:
                tg = TextGrid.from_file(tg_path)
            except Exception:
                continue
            tmap = {t.name: t for t in tg.tiers}
            pri = tmap.get(primary_tier_name)
            if pri is None or pri.tier_class != "IntervalTier":
                continue
            scanned.append((tmap, _units_for(pri, non_speech_labels)))

        if ((extract_spectral or extract_trajectory) and spectral_tier_name
                and spectral_tier_name != primary_tier_name):
            spectral_labels = _subdividing_labels(
                spectral_tier_name, scanned, non_speech_labels)
        for tn in _scan_needed:
            labels = _subdividing_labels(tn, scanned, non_speech_labels)
            if labels:
                duration_labels[tn] = labels

    if time_mode or do_at_points:
        max_dur_s = 0.0
        for af in audio_files:
            bn = os.path.splitext(af)[0]
            tg_path = None
            for ext in (".TextGrid", ".textgrid"):
                candidate = os.path.join(textgrid_dir, bn + ext)
                if os.path.exists(candidate):
                    tg_path = candidate
                    break
            if tg_path is None:
                continue
            try:
                tg = TextGrid.from_file(tg_path)
            except Exception:
                continue
            tmap = {t.name: t for t in tg.tiers}
            if time_mode:
                tier = tmap.get(segment_tier_name)
                if tier is not None and tier.tier_class == "IntervalTier":
                    for iv in tier.intervals:
                        if not is_empty_label(iv.text, non_speech_labels):
                            d = iv.xmax - iv.xmin
                            if d > max_dur_s:
                                max_dur_s = d
            if do_at_points:
                pri = tmap.get(primary_tier_name)
                ptt = tmap.get(point_tier_name)
                if (pri is not None and ptt is not None
                        and ptt.tier_class == "TextTier"):
                    for u in _units_for(pri, non_speech_labels):
                        n = 0
                        for pt in sorted(ptt.points, key=lambda x: x.time):
                            if not (u.xmin - 1e-6 <= pt.time <= u.xmax + 1e-6):
                                continue
                            n += 1
                            mark = pt.mark.strip()
                            if mark and mark not in target_marks:
                                target_marks.append(mark)
                        if n > max_targets:
                            max_targets = n

        if time_mode:
            step_s = time_step_ms / 1000.0
            t = 0.0
            while t <= max_dur_s + 1e-9:
                time_offsets_ms.append(round(t * 1000.0, 4))
                t += step_s
    if do_at_points:
        max_targets = max(1, max_targets)

    def _reconciled_units(primary, allophone_tier):
        """Row units from a phoneme tier read against an allophone tier.

        One unit per expected sound. A sound that survived a coalescence is
        given the whole span it was realised over rather than its own interval;
        one that was not produced keeps its interval so its labels still
        resolve, but is marked so nothing is measured for it.
        """
        ivs = primary.intervals
        records = divergence.resolve(
            [(iv.xmin, iv.xmax, iv.text) for iv in ivs],
            [(iv.xmin, iv.xmax, iv.text) for iv in allophone_tier.intervals],
            empty=non_speech_labels)

        units = []
        for i, rec in enumerate(records):
            if rec.kind in (divergence.NOT_ANALYSED, divergence.UNANNOTATED):
                continue
            prev = ivs[i - 1].text if i > 0 else ""
            nxt = ivs[i + 1].text if i + 1 < len(ivs) else ""
            if rec.kind == divergence.DELETION:
                xmin, xmax = ivs[i].xmin, ivs[i].xmax
            else:
                xmin, xmax = rec.xmin, rec.xmax
            units.append(_RowUnit(xmin, xmax, ivs[i].text, False, prev, nxt,
                                  rec.kind, rec.realised))
        return units

    def _context_labels(unit, tier):
        """Labels of the segments either side of *unit* on *tier*.

        Sounds that were never produced are stepped over: an arrow marks a
        phoneme with no segment of its own, so treating it as context would
        report a neighbour the speaker never uttered. A pause is kept, since
        silence really did occur there.
        """
        ivs = tier.intervals
        mid = (unit.xmin + unit.xmax) / 2.0
        here = None
        for i, iv in enumerate(ivs):
            if iv.xmin - TIME_EPS <= mid <= iv.xmax + TIME_EPS:
                here = i
                break
        if here is None:
            return "", ""

        def _walk(step):
            i = here + step
            while 0 <= i < len(ivs):
                if not divergence.is_arrow(ivs[i].text):
                    return ivs[i].text
                i += step
            return ""

        return _walk(-1), _walk(1)

    # --- Build header ---
    headers = ["filename"]

    # Recording bandwidth: a property of the file, repeated on every row it
    # contributed, so a lowpassed recording can be excluded before its
    # artificially low COGs contaminate a between-group comparison.
    if extract_spectral or extract_trajectory:
        headers.extend(FILE_SIGNAL_COLUMNS)

    # Tier label columns — interval tiers in hierarchy order
    interval_tier_names = [t.name for t in selected_tiers
                           if t.tier_class == "IntervalTier"]
    headers.extend(interval_tier_names)

    # Point tier label columns — always included if the user selected them
    point_tier_names = [t.name for t in selected_tiers
                        if t.tier_class == "TextTier"]
    headers.extend(point_tier_names)

    # How each expected sound turned out, when the tiers were reconciled
    if reconcile_allophone_tier:
        headers.append("alignment")

    # Flanking-segment context columns (labels of the adjacent units on the
    # primary tier)
    context_name = context_tier_name or primary_tier_name
    if include_prev_segment:
        headers.append(f"{context_name}_prev")
    if include_next_segment:
        headers.append(f"{context_name}_next")

    # A point primary contributes its own time column (a point has no
    # width, so a single time replaces start/end bounds). Interval-primary
    # bounds are available per tier via the durations option below.
    if primary_is_point:
        headers.append(f"{primary_tier_name}_time")

    # Formant columns — at-points, wide: one numbered set per target point
    # (F1_Target1 … F1_TargetN, sized by the corpus maximum per row segment)
    if do_at_points:
        # Named after the point's own mark, so a column says which target it
        # holds rather than where it happened to fall in the row.
        pt_keys = target_marks or [point_tier_name or "pt"]
        for key in pt_keys:
            if include_point_times:
                headers.append(f"{key}_time")
            headers.extend([f"F1_{key}", f"F2_{key}", f"F3_{key}"])

    # Formant columns — for-segments
    if do_for_segments:
        if time_mode:
            for ms in time_offsets_ms:
                ms_s = f"{ms:g}"
                headers.extend([f"F1_{ms_s}ms", f"F2_{ms_s}ms",
                                f"F3_{ms_s}ms"])
        else:
            for pct in percentage_markers:
                pct_s = f"{pct:g}"
                headers.extend([f"F1_{pct_s}%", f"F2_{pct_s}%",
                                f"F3_{pct_s}%"])

    # Duration columns — per tier: <tier>_dur, preceded by the resolved
    # interval's bounds when the tier was also ticked for start/end times
    if extract_durations:
        for tn in duration_tier_names:
            # A tier that subdivides the row unit gets a column per label,
            # since one duration cannot describe a closure and a release.
            for key in duration_labels.get(tn, [tn]):
                if tn in bounds_set:
                    headers.extend([f"{key}_start", f"{key}_end"])
                headers.append(f"{key}_dur")

    # Spectral-moment columns per marker: the four moments, the effective
    # window (ms), how that window was chosen, and its sample count
    # With more than one segment inside a row unit each gets its own block,
    # named by position and carrying its label; an unsplit set would not say
    # which part of the sound it came from.
    seg_suffixes = ([""] if not spectral_labels
                    else [f"_{lab}" for lab in spectral_labels])

    if extract_spectral:
        for sfx in seg_suffixes:
            for pct in spectral_markers:
                headers.extend(f"{col}{sfx}_{pct:g}%"
                               for col in SPECTRAL_MARKER_COLUMNS)

    # Trajectory columns — wide: per moment, the DCT coefficients then the
    # time-normalised track (so a grapher can draw the arc without an
    # inverse DCT).
    if extract_trajectory:
        for sfx in seg_suffixes:
            for m in traj_moments:
                headers.extend([f"{m}{sfx}_k{i}"
                                for i in range(traj_dct_coeffs)])
                if traj_include_track:
                    headers.extend([f"{m}{sfx}_t{i}"
                                    for i in range(traj_norm_points)])

    # Categorisation columns
    cat_col_start = len(headers)
    # [(header_name, source, col_type, prop_name), ...] where *source* is a
    # tier name for a main column, or the "<context>_prev"/"<context>_next"
    # flanking column the label is read from.
    cat_col_info = []
    known_vowels_set = None
    if categorise and cat_chart:
        lookup = cat_chart[cat_notation]
        known_vowels_set = _build_known_vowels(lookup)
        # A flanking label only exists if its label column was asked for,
        # and there is one flanking pair (from the context tier), not one
        # per categorised tier.
        cat_sources = list(cat_tier_names)
        if cat_prev_segment and include_prev_segment:
            cat_sources.append(f"{context_name}_prev")
        if cat_next_segment and include_next_segment:
            cat_sources.append(f"{context_name}_next")
        for tn in cat_sources:
            # Type column (always)
            cat_col_info.append((f"{tn}_type", tn, "type", "type"))
            # Vowel property columns
            for vp in cat_vowel_props:
                cat_col_info.append((f"{tn}_V_{vp}", tn, "vowel", vp))
            # Consonant property columns
            for cp in cat_consonant_props:
                cat_col_info.append((f"{tn}_C_{cp}", tn, "consonant", cp))
            # Diacritic modifier columns (all known — empty ones filtered later)
            for feat in _ALL_DIACRITIC_FEATURES:
                cat_col_info.append((f"{tn}_{feat}", tn, "modifier", feat))
        headers.extend([ci[0] for ci in cat_col_info])

    rows = []

    for file_idx, audio_file in enumerate(audio_files):
        if progress_callback:
            progress_callback(file_idx, len(audio_files), audio_file)

        basename = os.path.splitext(audio_file)[0]

        # Find matching TextGrid
        tg_path = None
        for ext in (".TextGrid", ".textgrid"):
            candidate = os.path.join(textgrid_dir, basename + ext)
            if os.path.exists(candidate):
                tg_path = candidate
                break

        if tg_path is None:
            if skipped_files is not None:
                skipped_files.append((
                    audio_file,
                    f"no TextGrid named {basename}.TextGrid found"))
            continue

        try:
            tg = TextGrid.from_file(tg_path)
        except Exception as e:
            if skipped_files is not None:
                skipped_files.append((
                    audio_file,
                    f"could not read {os.path.basename(tg_path)}: {e}"))
            continue

        # Map tier names → Tier objects for this file
        tier_map = {}
        for tier in tg.tiers:
            tier_map[tier.name] = tier

        # Load or extract formant data
        fd = None
        if extract_formants:
            fmt_path = None
            if formants_dir:
                candidate = os.path.join(formants_dir, basename + ".formants")
                if os.path.exists(candidate):
                    fmt_path = candidate
            if fmt_path:
                try:
                    fd = FormantData.load(fmt_path)
                except Exception:
                    fd = None
            if fd is None:
                audio_path = os.path.join(audio_dir, audio_file)
                try:
                    snd = parselmouth.Sound(audio_path)
                    fd = extract_formants_from_praat(snd)
                except Exception:
                    fd = None

        # Load the raw sound for spectral analysis (high-pass filtered once
        # per file if requested — cheaper and avoids per-window edge effects)
        spectral_sound = None
        hf_cutoff = np.nan
        preemph_alpha = np.nan
        speech_db = np.nan
        clipped = np.nan
        if extract_spectral or extract_trajectory:
            audio_path = os.path.join(audio_dir, audio_file)
            try:
                spectral_sound = parselmouth.Sound(audio_path)
                # Measured before any filtering: the cutoff describes the
                # recording, not what we did to it downstream.
                hf_cutoff = estimate_hf_cutoff(spectral_sound)
                speech_db = speech_level_db(spectral_sound)
                clipped = clipped_percent(spectral_sound)
                preemph_alpha = pre_emphasis_alpha(
                    spectral_preemph_hz, spectral_sound.sampling_frequency)
                spectral_sound = pre_emphasize(
                    highpass_sound(spectral_sound, spectral_highpass_hz),
                    spectral_preemph_hz)
            except Exception:
                spectral_sound = None

        # The primary tier drives the rows.
        primary = tier_map.get(primary_tier_name)
        if primary is None:
            if skipped_files is not None:
                skipped_files.append((
                    audio_file,
                    f"primary tier '{primary_tier_name}' not in this TextGrid"))
            continue
        if reconcile_allophone_tier:
            allo = tier_map.get(reconcile_allophone_tier)
            if allo is None:
                if skipped_files is not None:
                    skipped_files.append((
                        audio_file,
                        f"allophone tier '{reconcile_allophone_tier}' not in "
                        "this TextGrid"))
                continue
            problems = divergence.validate(
                [(iv.xmin, iv.xmax, iv.text) for iv in primary.intervals],
                [(iv.xmin, iv.xmax, iv.text) for iv in allo.intervals],
                empty=non_speech_labels)
            if problems:
                if skipped_files is not None:
                    skipped_files.append((
                        audio_file,
                        f"{primary_tier_name} and {reconcile_allophone_tier} "
                        f"do not reconcile: {problems[0]}"))
                continue
            units = _reconciled_units(primary, allo)
        else:
            units = _units_for(primary, non_speech_labels)

        # Resolve point tier for at-points formant extraction
        at_pt_tier = None
        if do_at_points and point_tier_name:
            at_pt_tier = tier_map.get(point_tier_name)
            if at_pt_tier and at_pt_tier.tier_class != "TextTier":
                at_pt_tier = None

        # Helper: build the common prefix columns for a row-tier interval.
        # Matching is purely time-based, in either direction: a tier's cell
        # holds the label of the interval that encapsulates the row token
        # (same span or wider), or the "; "-joined labels of the intervals
        # the token subdivides into (e.g. allophone "t0; tH" under a /t/
        # row), or the marks of the points falling inside the token.
        def _label_cols(iv):
            cols = []
            for t_name in interval_tier_names:
                t = tier_map.get(t_name)
                if t is None:
                    cols.append("")
                elif t_name == primary_tier_name:
                    cols.append(iv.text)
                elif (t_name == reconcile_allophone_tier
                      and iv.realised is not None):
                    cols.append(iv.realised)
                else:
                    civ = _find_containing_interval(t, iv.xmin, iv.xmax)
                    if civ is not None and not is_empty_label(
                            civ.text, non_speech_labels):
                        cols.append(civ.text)
                    else:
                        kids = [k.text for k in t.intervals
                                if not is_empty_label(k.text, non_speech_labels)
                                and k.xmin >= iv.xmin - TIME_EPS
                                and k.xmax <= iv.xmax + TIME_EPS]
                        cols.append("; ".join(kids))
            # Point tier labels — the unit's own mark when this is the
            # primary point tier, else the marks inside the unit's bounds
            for pt_name in point_tier_names:
                if pt_name == primary_tier_name:
                    cols.append(iv.text)
                    continue
                pt_tier = tier_map.get(pt_name)
                if pt_tier is None or pt_tier.tier_class != "TextTier":
                    cols.append("")
                    continue
                marks = [p.mark for p in pt_tier.points
                         if iv.xmin - TIME_EPS <= p.time <= iv.xmax + TIME_EPS]
                cols.append("; ".join(marks) if marks else "")
            return cols

        # Helper: duration (and optional start/end) columns per ticked tier
        def _dur_cols(iv):
            cols = []
            for tn in duration_tier_names:
                t = tier_map.get(tn)
                labels = duration_labels.get(tn)

                if labels:
                    # Each labelled part of the row unit reports its own span.
                    by_label = {}
                    for sub_iv in _labelled_within(iv, t, non_speech_labels):
                        by_label.setdefault(sub_iv.text.strip(), sub_iv)
                    spans = [
                        ((by_label[k].xmin, by_label[k].xmax)
                         if k in by_label else None)
                        for k in labels
                    ]
                elif t is None or t.tier_class != "IntervalTier":
                    spans = [None]
                elif tn == primary_tier_name and not iv.is_point:
                    spans = [(iv.xmin, iv.xmax)]
                else:
                    civ = _find_containing_interval(t, iv.xmin, iv.xmax)
                    if civ is None:
                        civ = _find_containing_interval_for_point(
                            t, (iv.xmin + iv.xmax) / 2)
                    spans = [(civ.xmin, civ.xmax) if civ else None]

                for span in spans:
                    if span is None:
                        cols.extend([""] * (3 if tn in bounds_set else 1))
                        continue
                    if tn in bounds_set:
                        cols.extend([f"{span[0]:.4f}", f"{span[1]:.4f}"])
                    cols.append(f"{span[1] - span[0]:.4f}")
            return cols

        def _resolve_sampling_interval(iv, tier_name):
            """Return the interval on *tier_name* containing row unit *iv*.

            Mirrors duration-tier resolution: the unit itself when
            *tier_name* is the primary tier (or unset), else the containing
            interval on that tier.

            Returns None when there is no containing interval or when it is
            unlabelled.  An unlabelled container means the row's unit is not
            inside a segment of interest on that tier — e.g. a tier of
            sub-phone allophones has long empty stretches between its labels,
            and sampling inside one of those would report numbers measured
            from an arbitrary, unrelated stretch of audio.
            """
            if not tier_name or tier_name == primary_tier_name:
                return iv
            t = tier_map.get(tier_name)
            if t is None or t.tier_class != "IntervalTier":
                return None
            civ = _find_containing_interval(t, iv.xmin, iv.xmax)
            if civ is None:
                civ = _find_containing_interval_for_point(
                    t, (iv.xmin + iv.xmax) / 2)
            if civ is None or is_empty_label(civ.text, non_speech_labels):
                return None
            return civ

        def _segment_formant_cols(iv):
            """Return formant value cells for one interval's segment sampling.

            Sampling positions are computed on the interval of the selected
            segment tier that contains the row token (the token itself when
            that tier drives the rows).
            """
            cols = []
            seg = _resolve_sampling_interval(iv, segment_tier_name)
            if seg is None:
                n = len(time_offsets_ms) if time_mode else len(percentage_markers)
                return [""] * (3 * n)
            dur = seg.xmax - seg.xmin
            if time_mode:
                for ms in time_offsets_ms:
                    offset_s = ms / 1000.0
                    if offset_s <= dur + 1e-9:
                        t = seg.xmin + offset_s
                        f1, f2, f3 = _get_formant_at_time(fd, t)
                        for v in (f1, f2, f3):
                            cols.append(
                                f"{v:.1f}" if not np.isnan(v) else "")
                    else:
                        cols.extend(["", "", ""])
            else:
                for pct in percentage_markers:
                    t = seg.xmin + dur * pct / 100.0
                    f1, f2, f3 = _get_formant_at_time(fd, t)
                    for v in (f1, f2, f3):
                        cols.append(
                            f"{v:.1f}" if not np.isnan(v) else "")
            return cols

        def _segment_spectral_cols(iv):
            """Spectral cells for one interval, one per marker column.

            Each window is symmetric about its percentage marker and never
            crosses a segment edge (see ``resolve_spectral_window``): it is a
            proportion of the segment falling back to the minimum window, or a
            fixed width, and ``too_short`` when it will not fit.
            Emits every ``SPECTRAL_MARKER_COLUMNS`` cell: the window's
            measures, the high band relative to the file's speech level, the
            effective window (ms), the window source, and the sample count;
            unmeasurable values are blank.
            """
            width = len(SPECTRAL_MARKER_COLUMNS)
            if iv is None or spectral_sound is None:
                return [""] * (width * len(spectral_markers))
            cols = []
            seg_min, seg_max = iv.xmin, iv.xmax
            dur = seg_max - seg_min
            sr = spectral_sound.sampling_frequency
            for pct in spectral_markers:
                t_center = seg_min + dur * pct / 100.0
                t0, t1, win_source = resolve_spectral_window(
                    t_center, seg_min, seg_max,
                    mode=spectral_window_mode, w_prop=spectral_w_prop,
                    fixed_s=spectral_window_ms / 1000.0,
                    win_min_s=spectral_min_window_ms / 1000.0,
                    win_max_s=spectral_win_max_ms / 1000.0)
                if win_source == "too_short":
                    cell = [""] * width
                    cell[SPECTRAL_MARKER_COLUMNS.index("winsource")] = (
                        "too_short")
                    cols.extend(cell)
                    continue
                measures = measure_window(
                    spectral_sound, t0, t1, window_shape=spectral_shape,
                    estimator=spectral_estimator,
                    mt_nw=spectral_mt_nw, mt_k=spectral_mt_k,
                    band_low=band_low_hz, band_high=band_high_hz,
                    ratio_low=ratio_low_band, ratio_high=ratio_high_band)
                hb_db = measures[SPECTRAL_TRACK_NAMES.index(HB_LEVEL_NAME)]
                values = measures + (hb_db - speech_db,)
                cols.extend(_fmt(v, SPECTRAL_CELL_FORMATS[name])
                            for name, v in zip(SPECTRAL_MARKER_COLUMNS,
                                               values))
                cols.extend([f"{(t1 - t0) * 1000.0:.1f}", win_source,
                             str(int(round((t1 - t0) * sr)))])
            return cols

        def _trajectory_cols(iv):
            """Wide trajectory cells: DCT coefficients then the track.

            Uses its own narrow sliding windows across the whole resolved
            segment (independent of the point-marker windows).  A segment too
            short to host the frames, or a moment whose track is mostly
            unmeasurable, yields blank cells.
            """
            per_moment = traj_dct_coeffs + (
                traj_norm_points if traj_include_track else 0)
            blank = [""] * (per_moment * len(traj_moments))
            seg = iv
            if seg is None or spectral_sound is None:
                return blank
            tracks = compute_spectral_trajectory(
                spectral_sound, seg.xmin, seg.xmax,
                win_ms=traj_win_ms, hop_ms=traj_hop_ms,
                norm_points=traj_norm_points,
                estimator=spectral_estimator, window_shape=spectral_shape,
                mt_nw=spectral_mt_nw, mt_k=spectral_mt_k,
                band_low=band_low_hz, band_high=band_high_hz,
                ratio_low=ratio_low_band, ratio_high=ratio_high_band)
            if tracks is None:
                return blank
            cols = []
            for m in traj_moments:
                track = tracks.get(m)
                if track is None:
                    cols.extend([""] * per_moment)
                    continue
                coeffs = dct_coefficients(track, traj_dct_coeffs)
                cols.extend(f"{c:.4f}" if np.isfinite(c) else ""
                            for c in coeffs)
                if traj_include_track:
                    # Flatness lives in [0, 1]; two places would flatten it
                    fmt = "{:.4f}" if m == FLATNESS_NAME else "{:.2f}"
                    cols.extend(_fmt(v, fmt) for v in track)
            return cols

        # Helper: categorisation columns for a row (given label_cols already built)
        def _cat_cols(label_cols_list, prev_label="", next_label=""):
            """Return list of categorisation cell values.

            *prev_label*/*next_label* are the flanking labels already worked
            out for this row; a flanking column classifies one of those
            rather than a tier label read out of the row.
            """
            if not categorise or not cat_col_info:
                return []
            flanking = {f"{context_name}_prev": prev_label,
                        f"{context_name}_next": next_label}
            cols = []
            for _hdr, tn, col_type, prop in cat_col_info:
                # Find the label for this source from the already-built row
                # Tier label is at index: interval_tier_names.index(tn) or
                # point_tier_names offset
                label_text = ""
                # A flanking label came off the context tier, so report an
                # unclassifiable one against that tier rather than naming
                # the same label once per flanking column.
                source_tier = tn
                if tn in flanking:
                    label_text = flanking[tn]
                    source_tier = context_name
                elif tn in interval_tier_names:
                    idx = interval_tier_names.index(tn)
                    if idx < len(label_cols_list):
                        label_text = label_cols_list[idx]
                elif tn in point_tier_names:
                    idx = len(interval_tier_names) + point_tier_names.index(tn)
                    if idx < len(label_cols_list):
                        label_text = label_cols_list[idx]

                if not label_text.strip():
                    cols.append("")
                    continue

                # For point tiers that may have "; " joined labels, classify first
                labels_to_classify = [l.strip() for l in label_text.split(";")
                                      if l.strip()]
                if not labels_to_classify:
                    cols.append("")
                    continue

                # Classify the primary (first) label
                lbl = labels_to_classify[0]
                props, mods, matched = _classify_label(
                    lbl, cat_chart[cat_notation], cat_notation,
                    known_vowels_set)

                if not matched:
                    if unmatched_labels is not None:
                        unmatched_labels.add((source_tier, lbl))
                    cols.append("")
                    continue

                if col_type == "type":
                    cols.append(props.get("type", ""))
                elif col_type == "vowel":
                    if props.get("type") == "vowel":
                        cols.append(props.get(prop, ""))
                    else:
                        cols.append("")
                elif col_type == "consonant":
                    if props.get("type") == "consonant":
                        cols.append(props.get(prop, ""))
                    else:
                        cols.append("")
                elif col_type == "modifier":
                    if prop in mods:
                        cols.append(prop)
                    else:
                        cols.append("")

                # Track all diphthong labels for review
                if (auto_diphthong_candidates is not None
                        and props.get("subtype") == "diphthong"):
                    auto_diphthong_candidates[lbl] = (
                        auto_diphthong_candidates.get(lbl, 0) + 1)

            return cols

        # --- Row generation: exactly one row per primary-tier unit ---
        for unit in units:
            lc = _label_cols(unit)
            row = [os.path.splitext(audio_file)[0]]
            if extract_spectral or extract_trajectory:
                row.extend(_fmt(v, f) for v, f in zip(
                    (hf_cutoff, preemph_alpha, speech_db, clipped),
                    ("{:.0f}", "{:.6f}", "{:.1f}", "{:.3f}")))
            row += lc
            if reconcile_allophone_tier:
                row.append(unit.alignment or "")

            prev = nxt = ""
            if include_prev_segment or include_next_segment:
                ctier = tier_map.get(context_name)
                if ctier is not None and ctier.tier_class == "IntervalTier":
                    prev, nxt = _context_labels(unit, ctier)
                else:
                    prev, nxt = unit.prev, unit.next
                if include_prev_segment:
                    row.append(prev)
                if include_next_segment:
                    row.append(nxt)

            if unit.alignment == divergence.DELETION:
                # Expected but not produced: there is no signal belonging to
                # it, so every measurement column stays empty. Its labels and
                # its context are still worth having.
                rows.append(row + [""] * (len(headers) - len(row)))
                continue
            if primary_is_point:
                row.append(f"{unit.xmin:.4f}")

            if do_at_points:
                pts = []
                if at_pt_tier is not None:
                    pts = sorted(
                        (p for p in at_pt_tier.points
                         if unit.xmin - TIME_EPS <= p.time <= unit.xmax + TIME_EPS),
                        key=lambda p: p.time)
                by_mark = {}
                for pt in pts:
                    by_mark.setdefault(pt.mark.strip(), pt)
                for k, key in enumerate(pt_keys):
                    pt = by_mark.get(key)
                    if pt is None and not target_marks and k < len(pts):
                        pt = pts[k]        # unmarked points: fall back to order
                    if pt is None:
                        if include_point_times:
                            row.append("")
                        row.extend(["", "", ""])
                        continue
                    if include_point_times:
                        row.append(f"{pt.time:.4f}")
                    f1, f2, f3 = _get_formant_at_time(fd, pt.time)
                    for v in (f1, f2, f3):
                        row.append(f"{v:.1f}" if not np.isnan(v) else "")

            if do_for_segments:
                row.extend(_segment_formant_cols(unit))

            if extract_durations:
                row.extend(_dur_cols(unit))

            if extract_spectral or extract_trajectory:
                segs = _spectral_segments(unit, tier_map)
                by_label = {}
                for seg in segs:
                    by_label.setdefault(seg.text.strip(), seg)
                ordered = ([by_label.get(lab) for lab in spectral_labels]
                           if spectral_labels
                           else [segs[0] if segs else None])

            if extract_spectral:
                for seg in ordered:
                    row.extend(_segment_spectral_cols(seg))

            if extract_trajectory:
                for seg in ordered:
                    row.extend(_trajectory_cols(seg))

            row.extend(_cat_cols(lc, prev, nxt))

            rows.append(row)

    return headers, rows


# ---------------------------------------------------------------------------
# Inline Label Editor
# ---------------------------------------------------------------------------

class LabelEdit(QLineEdit):
    """Inline label editor for TextGrid intervals/points.

    Positioned between the canvas and the scrollbar. Overrides Tab/Escape/Enter
    keys for playback and editing workflow.
    """

    escape_pressed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._play_callback = None
        self.setFixedHeight(36)
        self.setMaximumWidth(600)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setPlaceholderText("Select an interval to edit label")
        self.setEnabled(False)
        self.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                color: #000000;
                border: 1px solid #aaaaaa;
                border-radius: 4px;
                padding: 4px 8px;
                font-family: "Segoe UI", "Arial Unicode MS", "Noto Sans", sans-serif;
                font-size: 16px;
                font-weight: bold;
            }
            QLineEdit:disabled {
                background-color: #f0f0f0;
                color: #999999;
            }
            QLineEdit:focus {
                border-color: #3366cc;
                border-width: 2px;
            }
        """)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.clearFocus()
            self.escape_pressed.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clearFocus()
            event.accept()
            return
        # Delete key always clears focus and lets the main window handle it
        # (e.g. delete a TextTier point or boundary).  Use Backspace for
        # removing characters from the label text.
        if key == Qt.Key.Key_Delete:
            self.clearFocus()
            event.ignore()
            return
        # Ctrl+arrows navigate the annotation, not the text. The editor keeps
        # focus for a whole relabelling pass, so these have to travel up to
        # the main window; a QLineEdit would otherwise eat Ctrl+Left/Right as
        # word jumps, which are worth nothing in a one-token label.
        if (key in (Qt.Key.Key_Left, Qt.Key.Key_Right,
                    Qt.Key.Key_Up, Qt.Key.Key_Down)
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            event.ignore()
            return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Spectrogram Canvas (pyqtgraph embedded in Qt)
# ---------------------------------------------------------------------------

class _GLW(pg.GraphicsLayoutWidget):
    """Inner GraphicsLayoutWidget that forwards mouse events to the canvas."""

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        self.setBackground("#1e1e1e")
        self.setMouseTracking(True)

    def mousePressEvent(self, event):
        self._canvas._on_mouse_press(event)

    def mouseReleaseEvent(self, event):
        self._canvas._on_mouse_release(event)

    def mouseMoveEvent(self, event):
        self._canvas._on_mouse_move(event)

    def wheelEvent(self, event):
        self._canvas._on_scroll(event)

    def mouseDoubleClickEvent(self, event):
        self._canvas._on_mouse_double_click(event)


class SpectrogramCanvas(QWidget):
    """
    pyqtgraph-based canvas displaying:
      - Spectrogram (with adjustable display settings)
      - Formant overlay (color-coded dots/lines)
      - Interactive editing — no blitting needed (scene graph handles repaints)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._glw = _GLW(self)
        layout.addWidget(self._glw)

        # Plot items (created in _setup_axes)
        self._spec_plot = None   # PlotItem for spectrogram
        self._wave_plot = None   # PlotItem for waveform
        self._tier_plots = []    # list of PlotItem for visible TextGrid tiers
        self._tier_plot_indices = []  # maps _tier_plots[i] → tg.tiers index

        # pyqtgraph items (persistent, updated in-place)
        self._spec_image = None       # pg.ImageItem for spectrogram
        self._wave_line = None        # pg.PlotDataItem for waveform
        self._wave_zero = None        # pg.InfiniteLine for zero line
        self._wave_fill_pos = None    # pg.PlotDataItem for envelope
        self._wave_fill_neg = None    # pg.PlotDataItem for envelope
        self._formant_scatters = {}   # {f_idx: pg.ScatterPlotItem}
        self._transient_items = []    # items cleared each render
        self._overlay_items = []      # selection/boundary overlay items

        # Persistent TextGrid render items, updated in place each render
        # (creating/removing hundreds of QGraphicsItems per render is the
        # main scroll/zoom cost, so lines are batched and text is pooled).
        self._batched_lines = {}      # key → PlotDataItem ('pairs'-connected)
        self._tier_point_scatters = {}  # tier plot → ScatterPlotItem
        self._tier_text_pools = {}    # tier plot → [TextItem, ...]
        self._tier_style_cache = {}   # tier plot → (name, is_active)
        self._axes_layout = None      # layout key the current plots were built for
        self._wave_fill = None        # pg.FillBetweenItem for envelope

        # Cached pens/fonts shared across renders.  The spectrogram/waveform
        # marker pens are translucent SOLID width-1.0 lines: Qt's dash
        # stroker costs ~30 ms/frame on a few hundred full-height dashed
        # lines, and any width other than 1.0 skips the raster engine's
        # hairline fast path — both dominated scroll/zoom paint latency.
        self._tier_boundary_pen = pg.mkPen('#4444aa', width=0.8)
        self._tier_point_pen = pg.mkPen('#cc4400', width=1.0)
        self._marker_iv_pen = pg.mkPen((68, 136, 255, 170), width=1.0)
        self._marker_pt_pen = pg.mkPen((255, 102, 34, 150), width=1.0)
        self._tier_label_font = QFont("Segoe UI", 10, QFont.Weight.Bold)

        # Crosshair items
        self._crosshair_v = None      # InfiniteLine on spec
        self._crosshair_h = None      # InfiniteLine on spec
        self._crosshair_wave_v = None # InfiniteLine on wave
        self._crosshair_visible = False

        # Playback cursor items
        self._playback_cursors = []   # list of InfiniteLine on all plots

        # Greyscale LUT (reversed: dark=high intensity)
        self._gray_r_lut = np.zeros((256, 4), dtype=np.ubyte)
        for i in range(256):
            v = 255 - i
            self._gray_r_lut[i] = [v, v, v, 255]

        # Title label
        self._title_item = None

        # "Zoom in" text for when spectrogram is hidden
        self._zoom_text = None

        # Data
        self.sound = None
        self.spectrogram_data = None
        self._spec_db = None        # cached 10*log10(spectrogram_data)
        self.spec_times = None
        self.spec_freqs = None
        self._spec_cell = None      # (seconds, Hz) covered by one spectrogram pixel
        # Backing field: the property setter drops the edit history, and
        # there is none to drop before the stacks below exist.
        self._formant_data = None
        self.textgrid_data = None   # TextGrid object or None
        self.hidden_tiers = set()   # indices of tiers to hide
        self.tier_axes = []         # kept for API compat (list, same length as _tier_plots)
        self.wave_ax = None         # kept for API compat

        # Display settings
        self.dynamic_range = DEFAULT_DYNAMIC_RANGE
        self.brightness = 0.0  # offset in dB
        self.max_freq = DEFAULT_SPEC_MAX_FREQ
        self.spec_window_length = DEFAULT_SPEC_WINDOW
        # Seconds of silence the spectrogram and formant analyses see beyond
        # each end of the recording, so their frames reach its edges.
        self.edge_padding = 0.0
        self.show_formants = True
        self.display_n_formants = DEFAULT_NUM_FORMANTS

        # View (zoom/scroll)
        self.view_start = 0.0
        self.view_end = 0.0
        self.total_duration = 0.0

        # Edit state
        self.edit_mode = False
        self.active_formant = 0  # 0-indexed (0 = F1)
        self.is_drawing = False
        self._last_frame_idx = -1
        self._last_frame_freq = None
        self._stroke_scatter = None
        self._stroke_times = []
        self._stroke_freqs = []

        # Eraser state (right-click drag in edit mode)
        self._is_erasing = False

        # Undo/redo stacks
        self._undo_stack = []
        self._redo_stack = []
        self._stroke_changes = []  # accumulates per-frame changes during a stroke

        # Playback state
        self._playback_playing = False
        self._playback_start_time = 0.0
        self._playback_start_wall = 0.0
        self._playback_end_time = 0.0
        self._playback_audio_sink = None
        self._playback_audio_buf = None
        self._playback_timer = None
        self._click_time = None
        self._hover_time = None

        # TextGrid editing state
        self._selected_boundary = None
        self._dragging_boundary = False
        self._drag_active = False     # True once mouse moved past DRAG_START_PX
        self._drag_press_pos = None   # (x, y) widget coords at press
        self._drag_tier_index = None
        self._drag_original_time = None
        self._drag_min_time = 0.0
        self._drag_max_time = 0.0
        self._drag_aligned = []
        self._drag_lines = []         # InfiniteLine items for drag feedback

        # Interval/point selection state
        self._selected_interval = None
        self._label_edit = None

        # Spectrogram drag selection state
        self._selection_start = None
        self._selection_end = None
        self._spec_dragging = False
        self._spec_drag_start = None
        self._spec_sel_regions = []   # LinearRegionItem items for drag selection

        # Active tier state
        self._active_tier = None

        # Debounce timers
        self._last_render_time = 0.0
        self._render_timer = QTimer()
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(30)
        self._render_timer.timeout.connect(self._debounced_render)
        self._label_render_timer = QTimer()
        self._label_render_timer.setSingleShot(True)
        self._label_render_timer.setInterval(100)
        self._label_render_timer.timeout.connect(self._debounced_render)

        # Callbacks
        self._status_callback = None
        self._on_formant_edited = None
        self._on_textgrid_edited = None
        self._on_tiers_changed = None   # tier names/list changed
        self._on_view_changed_callback = None

        # Snap-to-boundary settings (set by MainWindow)
        self._snap_enabled_cb = None       # QCheckBox reference
        self._snap_tolerance_spin = None   # QDoubleSpinBox reference

        self._setup_empty_axes()

    # -------------------------------------------------------------------
    # Axes layout
    # -------------------------------------------------------------------

    def _setup_empty_axes(self):
        """Show an empty canvas with a message."""
        self._glw.clear()
        self._spec_plot = self._glw.addPlot(row=0, col=0, enableMenu=False)
        self._spec_plot.setMouseEnabled(x=False, y=False)
        self._spec_plot.hideButtons()
        self._spec_plot.setMenuEnabled(False)
        self._spec_plot.getAxis('bottom').setPen('#cccccc')
        self._spec_plot.getAxis('left').setPen('#cccccc')
        self._spec_plot.getAxis('bottom').setTextPen('#cccccc')
        self._spec_plot.getAxis('left').setTextPen('#cccccc')
        self._spec_plot.setLabel('bottom', 'Time (s)')
        self._spec_plot.setLabel('left', 'Frequency (Hz)')
        self._spec_plot.getViewBox().setBackgroundColor('#1a1a2e')
        t = pg.TextItem("Open a WAV file to begin", color='#eeeeee', anchor=(0.5, 0.5))
        t.setFont(QFont("Segoe UI", 11))
        self._spec_plot.addItem(t)
        t.setPos(0.5, 0.5)
        self._spec_plot.setXRange(0, 1)
        self._spec_plot.setYRange(0, 1)
        self._wave_plot = None
        self._tier_plots = []
        self._tier_plot_indices = []
        self.tier_axes = []
        self.wave_ax = None
        self._batched_lines = {}
        self._tier_point_scatters = {}
        self._tier_text_pools = {}
        self._tier_style_cache = {}
        self._wave_fill = None

    def _axes_layout_key(self):
        """What the plot layout is a function of.

        A row per visible tier, a waveform row when there is audio, and a left
        axis sized to the widest tier name. Nothing else about the data
        reaches the layout: the contents of the tiers are drawn on every
        render.
        """
        tg = self.textgrid_data
        names = ([t.name for i, t in enumerate(tg.tiers)
                  if i not in self.hidden_tiers]
                 if tg is not None else [])
        return (self.sound is not None, tuple(names))

    def _setup_axes(self, force=False):
        """Recreate the plot layout, unless the layout is already right.

        Rebuilding tears down every plot and builds nine fresh ones, which
        costs more than everything else a TextGrid load does put together.
        The render items all update in place, so a layout that already
        matches the data can simply be drawn into -- and stepping from one
        file to the next through a corpus asks for the same layout every
        time. Pass *force* to rebuild regardless.
        """
        key = self._axes_layout_key()
        if (not force and self._spec_plot is not None
                and key == self._axes_layout):
            return
        self._axes_layout = key
        self._glw.clear()
        self._tier_plots = []
        self._tier_plot_indices = []
        self.tier_axes = []
        self._wave_plot = None
        self.wave_ax = None
        self._spec_image = None
        self._wave_line = None
        self._wave_zero = None
        self._wave_fill_pos = None
        self._wave_fill_neg = None
        self._formant_scatters = {}
        self._transient_items = []
        self._overlay_items = []
        self._batched_lines = {}
        self._tier_point_scatters = {}
        self._tier_text_pools = {}
        self._tier_style_cache = {}
        self._wave_fill = None
        self._crosshair_v = None
        self._crosshair_h = None
        self._crosshair_wave_v = None
        self._playback_cursors = []
        self._title_item = None
        self._zoom_text = None
        self._stroke_scatter = None

        has_wave = self.sound is not None
        tg = self.textgrid_data
        has_tiers = tg is not None and len(tg.tiers) > 0

        if not has_wave and not has_tiers:
            self._spec_plot = self._glw.addPlot(row=0, col=0, enableMenu=False)
            self._configure_plot(self._spec_plot, '#1a1a2e')
            return

        # Build layout with row stretch factors
        row = 0

        visible_indices = ([i for i in range(len(tg.tiers))
                            if i not in self.hidden_tiers] if has_tiers else [])
        axis_width = self._left_axis_width(
            [tg.tiers[i].name for i in visible_indices])

        if has_wave:
            # Waveform on top
            self._wave_plot = self._glw.addPlot(row=row, col=0, enableMenu=False)
            self._configure_plot(self._wave_plot, '#1a1a2e')
            self._wave_plot.getAxis('left').setWidth(axis_width)
            self._wave_plot.getAxis('bottom').setStyle(showValues=False)
            self._wave_plot.getAxis('bottom').setHeight(0)
            self._wave_plot.setLabel('left', 'Amp', **{'font-size': '8pt', 'color': '#eeeeee'})
            self._glw.ci.layout.setRowStretchFactor(row, 25)
            self.wave_ax = self._wave_plot  # API compat
            row += 1

        # Spectrogram
        has_visible_tiers = (has_tiers and
                             any(i not in self.hidden_tiers for i in range(len(tg.tiers))))
        if has_visible_tiers:
            spec_stretch = 45
        else:
            spec_stretch = 75 if has_wave else 100
        self._spec_plot = self._glw.addPlot(row=row, col=0, enableMenu=False)
        self._configure_plot(self._spec_plot, '#1a1a2e')
        self._spec_plot.setLabel('left', 'Frequency (Hz)', **{'font-size': '9pt', 'color': '#eeeeee'})
        self._spec_plot.getAxis('left').setWidth(axis_width)
        self._glw.ci.layout.setRowStretchFactor(row, spec_stretch)
        row += 1

        # Link wave X to spec
        if self._wave_plot is not None:
            self._wave_plot.setXLink(self._spec_plot)

        # Tier plots (skip hidden tiers)
        if has_tiers:
            n_visible = len(visible_indices)
            if n_visible > 0:
                tier_share = max(3, 30 // n_visible)
                for vi, tier_i in enumerate(visible_indices):
                    tp = self._glw.addPlot(row=row + vi, col=0, enableMenu=False)
                    self._configure_plot(tp, '#ffffff')
                    tp.setXLink(self._spec_plot)
                    tp.setYRange(0, 1, padding=0)
                    # Left axis: tier name shown as a centered tick label
                    left_ax = tp.getAxis('left')
                    left_ax.setWidth(axis_width)
                    left_ax.setStyle(tickTextOffset=8)
                    # Only show x-axis on bottom visible tier
                    if vi < n_visible - 1:
                        tp.getAxis('bottom').setStyle(showValues=False)
                        tp.getAxis('bottom').setHeight(0)
                    else:
                        tp.setLabel('bottom', 'Time (s)', **{'font-size': '9pt', 'color': '#eeeeee'})
                    self._glw.ci.layout.setRowStretchFactor(row + vi, tier_share)
                    self._tier_plots.append(tp)
                    self._tier_plot_indices.append(tier_i)
                # Hide x-axis on spectrogram when visible tiers present
                self._spec_plot.getAxis('bottom').setStyle(showValues=False)
                self._spec_plot.getAxis('bottom').setHeight(0)
            else:
                # All tiers hidden — spec shows its own x-axis
                self._spec_plot.setLabel('bottom', 'Time (s)', **{'font-size': '9pt', 'color': '#eeeeee'})
        else:
            # No tiers — spec shows its own x-axis
            self._spec_plot.setLabel('bottom', 'Time (s)', **{'font-size': '9pt', 'color': '#eeeeee'})

        self.tier_axes = list(self._tier_plots)  # API compat

        # Create persistent items
        self._spec_image = pg.ImageItem()
        self._spec_image.setLookupTable(self._gray_r_lut)
        self._spec_plot.addItem(self._spec_image)

        # Persistent waveform items (updated in place each render)
        if self._wave_plot is not None:
            self._wave_line = self._wave_plot.plot(
                [], [], pen=pg.mkPen('#66ccff', width=0.5))
            self._wave_fill_pos = pg.PlotDataItem(pen=pg.mkPen(None))
            self._wave_fill_neg = pg.PlotDataItem(pen=pg.mkPen(None))
            self._wave_fill = pg.FillBetweenItem(
                self._wave_fill_pos, self._wave_fill_neg,
                brush=pg.mkBrush(102, 204, 255, 180))
            self._wave_plot.addItem(self._wave_fill_pos)
            self._wave_plot.addItem(self._wave_fill_neg)
            self._wave_plot.addItem(self._wave_fill)
            self._wave_zero = pg.InfiniteLine(
                pos=0, angle=0,
                pen=pg.mkPen('#555577', width=0.5,
                             style=Qt.PenStyle.SolidLine),
            )
            self._wave_plot.addItem(self._wave_zero)

        # Crosshair
        self._setup_crosshair()

    # Enough room for the spectrogram's frequency ticks and rotated label.
    MIN_LEFT_AXIS_WIDTH = 70

    def _left_axis_width(self, visible_tier_names):
        """The left-axis width shared by every stacked plot.

        The waveform, spectrogram and tier panes are separate PlotItems, so
        linking their x ranges only aligns the data if their plot areas also
        begin at the same pixel. Forcing one width on every left axis is what
        makes a boundary in a tier pane sit directly under the moment in the
        spectrogram it marks.
        """
        width = self.MIN_LEFT_AXIS_WIDTH
        if visible_tier_names:
            fm = QFontMetrics(QFont("Segoe UI", 10))
            width = max(width,
                        max(fm.horizontalAdvance(n) for n in visible_tier_names) + 20)
        return width

    def _configure_plot(self, plot, bg_color):
        """Apply common configuration to a PlotItem."""
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.getViewBox().setBackgroundColor(bg_color)
        for axis_name in ('bottom', 'left'):
            ax = plot.getAxis(axis_name)
            ax.setPen('#cccccc')
            ax.setTextPen('#cccccc')
            ax.setStyle(tickTextOffset=4)

    def _setup_crosshair(self):
        """Create crosshair InfiniteLine items on spec and wave plots."""
        pen = pg.mkPen('#00ffcc', width=0.7, style=Qt.PenStyle.SolidLine)
        self._crosshair_v = pg.InfiniteLine(angle=90, pen=pen)
        self._crosshair_h = pg.InfiniteLine(angle=0, pen=pen)
        self._crosshair_v.setVisible(False)
        self._crosshair_h.setVisible(False)
        self._spec_plot.addItem(self._crosshair_v)
        self._spec_plot.addItem(self._crosshair_h)
        self._crosshair_wave_v = None
        if self._wave_plot is not None:
            self._crosshair_wave_v = pg.InfiniteLine(angle=90, pen=pen)
            self._crosshair_wave_v.setVisible(False)
            self._wave_plot.addItem(self._crosshair_wave_v)
        self._crosshair_visible = False

    # -------------------------------------------------------------------
    # Data loading
    # -------------------------------------------------------------------

    def load_sound(self, filepath):
        """Load audio and compute spectrogram."""
        self.sound = parselmouth.Sound(filepath)
        self.total_duration = self.sound.duration
        self.view_start = 0.0
        self.view_end = self.total_duration
        self._compute_spectrogram()
        self._setup_axes()

    def _compute_spectrogram(self):
        """Compute spectrogram using Praat.

        With *edge_padding* set, the analysis runs on the recording padded
        with silence and keeps only the frames inside the recording.
        """
        if self.sound is None:
            return
        analysed = (_pad_with_silence(self.sound, self.edge_padding)
                    if self.edge_padding else self.sound)
        spec_obj = analysed.to_spectrogram(
            window_length=self.spec_window_length,
            maximum_frequency=self.max_freq,
            time_step=0.002,
            frequency_step=20.0,
        )
        times = np.array(spec_obj.xs())
        inside = (times >= self.sound.xmin) & (times <= self.sound.xmax)
        self.spectrogram_data = spec_obj.values[:, inside]  # (n_freq, n_time)
        self._spec_cell = (spec_obj.dx, spec_obj.dy)
        # Cache the dB conversion — doing 10*log10 over the visible slice on
        # every render dominates scroll/zoom cost.
        self._spec_db = (10.0 * np.log10(self.spectrogram_data + 1e-20)
                         ).astype(np.float32)
        self.spec_freqs = np.array(spec_obj.ys())
        self.spec_times = times[inside]

    @property
    def formant_data(self):
        """The formant track on display, or None."""
        return self._formant_data

    @formant_data.setter
    def formant_data(self, data):
        """Install a track, dropping the edit history describing the old one.

        An undo entry holds ``(formant, frame index, old value)`` triples that
        mean something only against the array they were recorded from. Once the
        track is replaced -- another file, a loaded .formants, a re-analysis --
        they describe frames that are no longer there, and replaying one would
        write the previous file's values into the new file's tracks, or run off
        the end of a shorter one.

        Editing a track edits it in place and never comes through here, so an
        ordinary stroke, erase or reset keeps its history.
        """
        self._formant_data = data
        self._undo_stack = []
        self._redo_stack = []

    @property
    def view_width(self):
        return self.view_end - self.view_start

    def set_view(self, start, end):
        """Set the visible time range, clamping to valid bounds."""
        width = end - start
        width = max(MIN_VIEW_WIDTH, min(width, self.total_duration))
        start = max(0.0, start)
        end = start + width
        if end > self.total_duration:
            end = self.total_duration
            start = max(0.0, end - width)
        self.view_start = start
        self.view_end = end

    def zoom(self, factor, center_time=None):
        """Zoom in/out by factor, centered on center_time."""
        if center_time is None:
            center_time = (self.view_start + self.view_end) / 2.0
        old_width = self.view_width
        new_width = old_width * factor
        new_width = max(MIN_VIEW_WIDTH, min(new_width, self.total_duration))
        if old_width > 0:
            ratio = (center_time - self.view_start) / old_width
        else:
            ratio = 0.5
        ratio = max(0.0, min(1.0, ratio))
        new_start = center_time - ratio * new_width
        self.set_view(new_start, new_start + new_width)

    # -------------------------------------------------------------------
    # Render
    # -------------------------------------------------------------------

    def _debounced_render(self):
        """Slot for debounce timers — just calls render()."""
        self.render()

    def request_render(self):
        """Render now if idle, otherwise debounce.

        The first scroll/zoom event of a gesture repaints immediately
        (no 30 ms debounce lag); rapid follow-up events coalesce onto
        the timer as before.
        """
        if _time.monotonic() - self._last_render_time > 0.08:
            self._render_timer.stop()
            self.render()
        else:
            self._render_timer.start()

    def render(self):
        """Full re-render of spectrogram + formants + TextGrid tiers."""
        if self._playback_playing:
            self.stop_playback()

        if self.spectrogram_data is None and not self._tier_plots:
            self._setup_empty_axes()
            return

        # Clear transient items from previous render
        self._clear_transient_items()
        self._clear_overlay_items()

        # Set view range (propagates via X link)
        self._spec_plot.setXRange(self.view_start, self.view_end, padding=0)

        # Draw components
        if self.spectrogram_data is None:
            self._draw_no_recording_note()
        else:
            self._spec_plot.setYRange(0, self.max_freq, padding=0)
            self._draw_spectrogram()
        if self._wave_plot is not None:
            self._draw_waveform()

        if self.show_formants and self.formant_data is not None:
            # Scatter items persist across renders and are updated in place
            self._draw_formants()
        else:
            for key, sc in self._formant_scatters.items():
                try:
                    self._spec_plot.removeItem(sc)
                except Exception:
                    pass
            self._formant_scatters = {}
        if self.textgrid_data is not None and len(self._tier_plots) > 0:
            self._draw_textgrid()

        # Title
        self._update_title()

        # Selection/boundary overlays
        self._draw_selection_overlay()

        self._last_render_time = _time.monotonic()

    def _draw_no_recording_note(self):
        """Say, where the spectrogram would be, how to add the recording."""
        self._spec_plot.setYRange(0, 1, padding=0)
        # Without a recording there is no frequency to scale; the axes are
        # rebuilt when one is attached, so the ticks come back with it.
        self._spec_plot.getAxis('left').setStyle(showValues=False)
        self._spec_plot.setLabel('left', '')
        note = pg.TextItem(
            "No recording open — File → Open Recording for TextGrid…",
            color='#aaaaaa', anchor=(0.5, 0.5))
        note.setFont(QFont("Segoe UI", 11))
        self._spec_plot.addItem(note)
        note.setPos((self.view_start + self.view_end) / 2.0, 0.5)
        self._transient_items.append((note, self._spec_plot))

    @property
    def has_timeline(self):
        """Whether there is a time axis to zoom and scroll.

        A recording gives one, and so does a TextGrid shown on its own.
        """
        return self.total_duration > 0

    def _clear_transient_items(self):
        """Remove transient items from all plots."""
        for item, plot in self._transient_items:
            try:
                plot.removeItem(item)
            except Exception:
                pass
        self._transient_items = []

    def _clear_overlay_items(self):
        """Remove overlay items (selection/boundary highlights)."""
        for item, plot in self._overlay_items:
            try:
                plot.removeItem(item)
            except Exception:
                pass
        self._overlay_items = []

    def _add_transient(self, item, plot):
        """Add a transient item to a plot, tracked for cleanup."""
        plot.addItem(item)
        self._transient_items.append((item, plot))

    def _add_overlay(self, item, plot):
        """Add an overlay item to a plot, tracked for cleanup."""
        plot.addItem(item)
        self._overlay_items.append((item, plot))

    # -------------------------------------------------------------------
    # Spectrogram drawing
    # -------------------------------------------------------------------

    def _draw_spectrogram(self):
        """Render spectrogram image into the spec plot."""
        if self._spec_image is None:
            return

        view_width = self.view_width
        show_spectrogram = view_width <= MAX_SPECTROGRAM_VIEW

        # Remove old zoom text if any
        if self._zoom_text is not None:
            try:
                self._spec_plot.removeItem(self._zoom_text)
            except Exception:
                pass
            self._zoom_text = None

        if show_spectrogram:
            if self._spec_db is None:
                self._spec_db = (10.0 * np.log10(self.spectrogram_data + 1e-20)
                                 ).astype(np.float32)

            # Slice spectrogram to visible time range (times are sorted, so
            # a contiguous slice avoids boolean-mask copies)
            i0 = int(np.searchsorted(self.spec_times, self.view_start,
                                     side='left'))
            i1 = int(np.searchsorted(self.spec_times, self.view_end,
                                     side='right'))
            vis_times = self.spec_times[i0:i1]

            if len(vis_times) > 0:
                power_db = self._spec_db[:, i0:i1]
                peak_db = float(power_db.max())
                vmax = peak_db + self.brightness
                vmin = vmax - self.dynamic_range

                # Normalize to 0-255 uint8 for LUT
                img = np.clip((power_db - vmin) * (255.0 / (vmax - vmin)),
                              0, 255).astype(np.uint8)

                # ImageItem expects (width, height) = (n_time, n_freq)
                self._spec_image.setImage(img.T, autoLevels=False)

                # Each pixel is one analysis cell centred on its frame time
                # and frequency bin.
                dt, df = self._spec_cell
                tr = QTransform()
                tr.translate(vis_times[0] - dt / 2, self.spec_freqs[0] - df / 2)
                tr.scale(dt, df)
                self._spec_image.setTransform(tr)
                self._spec_image.setVisible(True)
            else:
                self._spec_image.setVisible(False)
        else:
            self._spec_image.setVisible(False)
            # Show zoom message
            mid_t = (self.view_start + self.view_end) / 2
            mid_f = self.max_freq / 2
            self._zoom_text = pg.TextItem(
                f"Zoom in to view spectrogram\n"
                f"(current view: {view_width:.1f}s, max: {MAX_SPECTROGRAM_VIEW:.0f}s)\n\n"
                f"Use Ctrl+I to zoom in",
                color='#666688', anchor=(0.5, 0.5),
            )
            self._zoom_text.setFont(QFont("Segoe UI", 13))
            self._spec_plot.addItem(self._zoom_text)
            self._zoom_text.setPos(mid_t, mid_f)

    # -------------------------------------------------------------------
    # Waveform drawing
    # -------------------------------------------------------------------

    def _draw_waveform(self):
        """Draw waveform into the wave plot (persistent items, updated
        in place)."""
        if (self._wave_plot is None or self.sound is None
                or self._wave_line is None):
            return

        samples = self.sound.values[0]
        sr = self.sound.sampling_frequency
        total_samples = len(samples)

        i_start = max(0, int(self.view_start * sr))
        i_end = min(total_samples, int(self.view_end * sr))
        if i_end <= i_start:
            return

        vis_samples = samples[i_start:i_end]
        n_vis = len(vis_samples)

        # Target ~2000 points for performance
        target_chunks = 1000

        if n_vis <= target_chunks * 2:
            times = (i_start + np.arange(n_vis)) / sr
            self._wave_line.setData(times, vis_samples)
            self._wave_line.setVisible(True)
            self._wave_fill_pos.setData([], [])
            self._wave_fill_neg.setData([], [])
            self._wave_fill.setVisible(False)
        else:
            # Min/max envelope over chunks that cover every visible sample;
            # the last chunk may be shorter than the rest.
            chunk_size = -(-n_vis // target_chunks)
            starts = np.arange(0, n_vis, chunk_size)
            env_min = np.minimum.reduceat(vis_samples, starts)
            env_max = np.maximum.reduceat(vis_samples, starts)
            ends = np.append(starts[1:], n_vis)
            chunk_times = (i_start + (starts + ends - 1) / 2.0) / sr

            self._wave_fill_pos.setData(chunk_times, env_max)
            self._wave_fill_neg.setData(chunk_times, env_min)
            self._wave_fill.setVisible(True)
            self._wave_line.setData([], [])
            self._wave_line.setVisible(False)

        # Y limits
        vis_max = max(abs(vis_samples.min()), abs(vis_samples.max()), 0.01)
        self._wave_plot.setYRange(-vis_max, vis_max, padding=0)

    # -------------------------------------------------------------------
    # Formant drawing
    # -------------------------------------------------------------------

    def _draw_formants(self):
        """Draw formant overlay on the spectrogram.

        Scatter items persist across renders; only their data changes.
        """
        fd = self.formant_data

        # Visible slice (times are sorted) — avoids full-array boolean masks
        i0 = int(np.searchsorted(fd.times, self.view_start, side='left'))
        i1 = int(np.searchsorted(fd.times, self.view_end, side='right'))
        times = fd.times[i0:i1]

        # Display stride for unedited points: cap at ~2 points per pixel
        # column.  At wide views tens of thousands of points overlap on
        # screen; painting them all costs frames without adding detail.
        # Edited (user-drawn) points are never dropped.
        vb = self._spec_plot.getViewBox() if self._spec_plot is not None else None
        width_px = vb.width() if vb is not None else 0
        n_vis = i1 - i0
        if width_px > 0 and n_vis > 2 * width_px:
            stride = int(np.ceil(n_vis / (2.0 * width_px)))
        else:
            stride = 1

        # Drop scatters for formants beyond the current display count
        for key in [k for k in self._formant_scatters
                    if k[0] >= self.display_n_formants]:
            sc = self._formant_scatters.pop(key)
            try:
                self._spec_plot.removeItem(sc)
            except Exception:
                pass

        for f_idx in range(self.display_n_formants):
            fn = f_idx + 1
            color = FORMANT_COLORS.get(fn, "#ffffff")
            qcolor = QColor(color)

            vals = fd.values[f_idx][i0:i1]
            edited = fd.edited_mask[f_idx][i0:i1]
            valid = ~np.isnan(vals)

            unedited_mask = (valid & ~edited)[::stride]

            # (kind, x, y, mask, size, pen, brush): unedited = small dots
            # (display-strided), edited = larger with white edge (all kept)
            for kind, x, y, mask, size, pen, brush in (
                ('unedited', times[::stride], vals[::stride], unedited_mask,
                 3, pg.mkPen(None),
                 pg.mkBrush(qcolor.red(), qcolor.green(), qcolor.blue(), 180)),
                ('edited', times, vals, valid & edited,
                 4, pg.mkPen('white', width=0.3),
                 pg.mkBrush(qcolor.red(), qcolor.green(), qcolor.blue(), 255)),
            ):
                key = (f_idx, kind)
                sc = self._formant_scatters.get(key)
                if not np.any(mask):
                    if sc is not None:
                        sc.setData(x=[], y=[])
                    continue
                if sc is None:
                    sc = pg.ScatterPlotItem(size=size, pen=pen, brush=brush)
                    self._spec_plot.addItem(sc)
                    self._formant_scatters[key] = sc
                sc.setData(x=x[mask], y=y[mask])

    # -------------------------------------------------------------------
    # TextGrid drawing
    # -------------------------------------------------------------------

    def _decimate_to_pixels(self, times, plot, px_gap=1.0):
        """Drop lines closer than *px_gap* pixels apart at the current zoom.

        *times* must be sorted. Painting sub-pixel-spaced lines (especially
        dashed ones) costs real milliseconds and is invisible on screen.
        """
        n = len(times)
        if n < 2:
            return times
        vb = plot.getViewBox()
        width_px = vb.width() if vb is not None else 0
        view_width = self.view_width
        if width_px <= 0 or view_width <= 0 or n <= width_px / px_gap:
            return times
        t = np.asarray(times, dtype=float)
        px = ((t - self.view_start)
              * (width_px / (view_width * px_gap))).astype(np.int64)
        keep = np.ones(n, dtype=bool)
        keep[1:] = px[1:] != px[:-1]  # first line in each pixel bin wins
        return t[keep]

    def _set_batched_lines(self, key, plot, pen, times, y0, y1, px_gap=1.0):
        """Draw many vertical line segments as ONE PlotDataItem.

        Uses connect='pairs' so each (x, y0)-(x, y1) pair is a separate
        segment. The item is persistent (keyed) and updated in place —
        vastly cheaper than one InfiniteLine per boundary. *times* must be
        sorted.
        """
        item = self._batched_lines.get(key)
        if item is None:
            item = pg.PlotDataItem(pen=pen, connect='pairs')
            plot.addItem(item)
            self._batched_lines[key] = item
        times = self._decimate_to_pixels(times, plot, px_gap)
        n = len(times)
        if n == 0:
            item.setData([], [])
            return
        x = np.repeat(np.asarray(times, dtype=float), 2)
        y = np.tile(np.array([y0, y1], dtype=float), n)
        item.setData(x, y)

    def _draw_textgrid(self):
        """Render TextGrid tiers into their plots.

        All render items (batched boundary lines, point scatters, label
        TextItems) persist across renders and are updated in place.
        """
        tg = self.textgrid_data
        if tg is None or len(self._tier_plots) == 0:
            return

        view_start = self.view_start
        view_end = self.view_end
        view_width = view_end - view_start

        # Pixel width for text LOD
        vb = self._tier_plots[0].getViewBox()
        ax_width_px = vb.width() if vb is not None else 0

        spec_interval_boundaries = set()
        spec_point_times = []

        for plot_i, tier_plot in enumerate(self._tier_plots):
            tier_idx = self._tier_plot_indices[plot_i]
            tier = tg.tiers[tier_idx]
            is_active = (tier_idx == self._active_tier)

            # Restyle the tier header/background only when the name or
            # active state changed — these trigger full axis repaints.
            style_key = (tier.name, is_active)
            if self._tier_style_cache.get(tier_plot) != style_key:
                self._tier_style_cache[tier_plot] = style_key
                tier_plot.getViewBox().setBackgroundColor(
                    '#fff8c4' if is_active else '#ffffff')
                left_ax = tier_plot.getAxis('left')
                left_ax.setTicks([[(0.5, tier.name)]])
                label_color = '#cc2200' if is_active else '#5577aa'
                font = QFont("Segoe UI", 10)
                if is_active:
                    font.setBold(True)
                left_ax.setTickFont(font)
                left_ax.setTextPen(pg.mkPen(label_color))
            tier_plot.setYRange(0, 1, padding=0)

            labels = []  # (text, x, anchor) to show via the pool below

            if tier.tier_class == "IntervalTier":
                vis = [iv for iv in tier.intervals
                       if iv.xmax > view_start and iv.xmin < view_end]

                boundaries = set()
                for iv in vis:
                    boundaries.add(iv.xmin)
                    boundaries.add(iv.xmax)
                spec_interval_boundaries.update(boundaries)

                # Boundary lines on tier (batched)
                self._set_batched_lines(
                    tier_plot, tier_plot, self._tier_boundary_pen,
                    sorted(boundaries), 0.0, 1.0)

                # Labels
                for iv in vis:
                    if iv.text:
                        if ax_width_px > 0 and view_width > 0:
                            px_w = (iv.xmax - iv.xmin) / view_width * ax_width_px
                            if px_w < 20:
                                continue
                        mid_t = (iv.xmin + iv.xmax) / 2.0
                        if view_start <= mid_t <= view_end:
                            labels.append((iv.text, mid_t, (0.5, 0.5)))

            elif tier.tier_class == "TextTier":
                vis = [pt for pt in tier.points
                       if view_start <= pt.time <= view_end]
                times = [pt.time for pt in vis]
                spec_point_times.extend(times)

                # Point lines on tier (batched)
                self._set_batched_lines(
                    tier_plot, tier_plot, self._tier_point_pen,
                    times, 0.0, 1.0)

                # Diamond markers (persistent scatter)
                sc = self._tier_point_scatters.get(tier_plot)
                if sc is None:
                    sc = pg.ScatterPlotItem(
                        symbol='d', size=10,
                        pen=pg.mkPen('#cc4400'), brush=pg.mkBrush('#cc4400'),
                    )
                    tier_plot.addItem(sc)
                    self._tier_point_scatters[tier_plot] = sc
                sc.setData(x=times, y=[0.5] * len(times))

                # Labels — LOD: skip marks when points average under ~12 px
                # apart (they overlap into unreadable text and cost paint),
                # mirroring the 20 px LOD on interval labels.
                if (ax_width_px <= 0
                        or len(times) <= ax_width_px / 12.0):
                    for pt in vis:
                        if pt.mark:
                            labels.append(("  " + pt.mark, pt.time, (0.0, 0.5)))

            # Show labels through a pool of reusable TextItems.  setText
            # re-lays-out the text document and setPos rebuilds transforms,
            # so both are skipped when unchanged (common while zooming).
            pool = self._tier_text_pools.setdefault(tier_plot, [])
            for i, (text, x, anchor) in enumerate(labels):
                if i < len(pool):
                    t = pool[i]
                    if t._fs_text != text:
                        t.setText(text)
                        t._fs_text = text
                else:
                    t = pg.TextItem(text, color='#000000', anchor=anchor)
                    t._fs_text = text
                    t._fs_pos = None
                    t.setFont(self._tier_label_font)
                    tier_plot.addItem(t)
                    pool.append(t)
                if t._fs_pos != x:
                    t.setPos(x, 0.5)
                    t._fs_pos = x
                t.setVisible(True)
            for t in pool[len(labels):]:
                t.setVisible(False)
            # Trim a pool that grew far beyond current needs — even hidden
            # items pay per-paint transform bookkeeping.
            max_pool = 2 * len(labels) + 16
            if len(pool) > max_pool:
                for t in pool[max_pool:]:
                    try:
                        tier_plot.removeItem(t)
                    except Exception:
                        pass
                del pool[max_pool:]

        # Boundary/point marker lines on spectrogram + waveform (batched)
        b_sorted = sorted(spec_interval_boundaries)
        pt_sorted = sorted(spec_point_times)
        self._set_batched_lines('spec_iv', self._spec_plot,
                                self._marker_iv_pen, b_sorted,
                                0.0, self.max_freq, px_gap=2.5)
        self._set_batched_lines('spec_pt', self._spec_plot,
                                self._marker_pt_pen, pt_sorted,
                                0.0, self.max_freq, px_gap=2.5)
        if self._wave_plot is not None:
            wy0, wy1 = self._wave_plot.viewRange()[1]
            self._set_batched_lines('wave_iv', self._wave_plot,
                                    self._marker_iv_pen, b_sorted,
                                    wy0, wy1, px_gap=2.5)
            self._set_batched_lines('wave_pt', self._wave_plot,
                                    self._marker_pt_pen, pt_sorted,
                                    wy0, wy1, px_gap=2.5)

    # -------------------------------------------------------------------
    # Title
    # -------------------------------------------------------------------

    def _update_title(self):
        """Update title text on the topmost plot (persistent TextItem)."""
        title = os.path.basename(getattr(self, "_filepath", None) or "")
        if self.edit_mode:
            fn = self.active_formant + 1
            color = FORMANT_COLORS.get(fn, "#ffffff")
            title += f"  |  EDIT MODE — Drawing {FORMANT_LABELS[fn]}"
        else:
            color = "#eeeeee"

        target = self._wave_plot if self._wave_plot is not None else self._spec_plot
        if self._title_item is None:
            self._title_item = pg.TextItem(anchor=(0.5, 1.0))
            target.addItem(self._title_item)
        self._title_item.setText(title, color=color)
        font = QFont("Segoe UI", 11)
        if self.edit_mode:
            font.setBold(True)
        self._title_item.setFont(font)
        # Position at top-center of view
        vr = target.viewRange()
        mid_x = (vr[0][0] + vr[0][1]) / 2
        top_y = vr[1][1]
        self._title_item.setPos(mid_x, top_y)

    # -------------------------------------------------------------------
    # Selection overlay
    # -------------------------------------------------------------------

    def _draw_selection_overlay(self):
        """Draw selection/boundary highlights."""
        self._clear_overlay_items()

        # Time selection highlight
        if self._selection_start is not None and self._selection_end is not None:
            for plot in [self._spec_plot, self._wave_plot] + self._tier_plots:
                if plot is not None:
                    alpha = 40 if plot in self._tier_plots else 65
                    region = pg.LinearRegionItem(
                        values=[self._selection_start, self._selection_end],
                        movable=False,
                        brush=pg.mkBrush(51, 102, 204, alpha),
                        pen=pg.mkPen(None),
                    )
                    self._add_overlay(region, plot)

        # Selected interval / point highlight
        if self._selected_interval is not None:
            sel_tier_idx, sel_i = self._selected_interval
            if (self.textgrid_data is not None
                    and 0 <= sel_tier_idx < len(self.textgrid_data.tiers)):
                tier = self.textgrid_data.tiers[sel_tier_idx]
                if (tier.tier_class == "IntervalTier"
                        and sel_i < len(tier.intervals)):
                    iv = tier.intervals[sel_i]
                    sel_plot = self._plot_for_tier(sel_tier_idx)
                    if sel_plot is not None:
                        region = pg.LinearRegionItem(
                            values=[iv.xmin, iv.xmax],
                            movable=False,
                            brush=pg.mkBrush(51, 102, 204, 65),
                            pen=pg.mkPen(None),
                        )
                        self._add_overlay(region, sel_plot)
                elif (tier.tier_class == "TextTier"
                      and sel_i < len(tier.points)):
                    pt = tier.points[sel_i]
                    sel_plot = self._plot_for_tier(sel_tier_idx)
                    if sel_plot is not None:
                        red_pen = pg.mkPen('#ff0000', width=2.5)
                        line = pg.InfiniteLine(
                            pos=pt.time, angle=90, pen=red_pen)
                        self._add_overlay(line, sel_plot)
                    # Also show on spec and wave plots
                    for p in [self._spec_plot, self._wave_plot]:
                        if p is not None:
                            red_pen = pg.mkPen('#ff0000', width=2.5)
                            line = pg.InfiniteLine(
                                pos=pt.time, angle=90, pen=red_pen)
                            self._add_overlay(line, p)

        # Selected boundary highlight + shadows
        if self._selected_boundary is not None:
            sel_tier, sel_time = self._selected_boundary
            if self.view_start <= sel_time <= self.view_end:
                red_pen = pg.mkPen('#ff0000', width=2.5)
                # On spectrogram
                line = pg.InfiniteLine(pos=sel_time, angle=90, pen=red_pen)
                self._add_overlay(line, self._spec_plot)
                # On waveform
                if self._wave_plot is not None:
                    line2 = pg.InfiniteLine(pos=sel_time, angle=90, pen=red_pen)
                    self._add_overlay(line2, self._wave_plot)
                # On selected tier
                sel_tier_plot = self._plot_for_tier(sel_tier)
                if sel_tier_plot is not None:
                    line3 = pg.InfiniteLine(pos=sel_time, angle=90, pen=red_pen)
                    self._add_overlay(line3, sel_tier_plot)

                # Shadow boundaries on OTHER tiers
                for other_idx, other_plot in enumerate(self._tier_plots):
                    if self._tier_plot_indices[other_idx] == sel_tier:
                        continue
                    dash_pen = pg.mkPen('#888888', width=1.0, style=Qt.PenStyle.DashLine)
                    line = pg.InfiniteLine(pos=sel_time, angle=90, pen=dash_pen)
                    self._add_overlay(line, other_plot)
                    # Clickable circle
                    sc = pg.ScatterPlotItem(
                        x=[sel_time], y=[0.5], size=10,
                        pen=pg.mkPen('white', width=1.0),
                        brush=pg.mkBrush('#6688cc'),
                    )
                    self._add_overlay(sc, other_plot)

    # -------------------------------------------------------------------
    # TextGrid editing helpers
    # -------------------------------------------------------------------

    def rename_tier(self, tier_idx, new_name):
        """Rename a tier and refresh dependent UI. Returns True if renamed."""
        tg = self.textgrid_data
        if tg is None or not (0 <= tier_idx < len(tg.tiers)):
            return False
        new_name = new_name.strip()
        if not new_name or new_name == tg.tiers[tier_idx].name:
            return False
        tg.tiers[tier_idx].name = new_name
        if self._on_textgrid_edited is not None:
            self._on_textgrid_edited()
        if self._on_tiers_changed is not None:
            self._on_tiers_changed()
        # Rebuild axes so the left-axis width fits the new name
        self._setup_axes()
        self.render()
        return True

    def _prompt_rename_tier(self, tier_idx):
        """Ask for a new tier name (invoked by clicking the tier's name)."""
        tg = self.textgrid_data
        if tg is None or not (0 <= tier_idx < len(tg.tiers)):
            return
        name, ok = QInputDialog.getText(
            self, "Rename Tier", "Tier name:",
            text=tg.tiers[tier_idx].name)
        if ok:
            self.rename_tier(tier_idx, name)

    def _tier_index_for_plot(self, plot):
        """Return the actual tier index for a given PlotItem, or None."""
        for i, tp in enumerate(self._tier_plots):
            if tp is plot:
                return self._tier_plot_indices[i]
        return None

    def _plot_for_tier(self, tier_idx):
        """Return the PlotItem for a given tier index, or None if hidden."""
        try:
            pi = self._tier_plot_indices.index(tier_idx)
            return self._tier_plots[pi]
        except ValueError:
            return None

    # Keep the old name for backward compat with any internal usage
    def _tier_index_for_axes(self, axes):
        return self._tier_index_for_plot(axes)

    def _find_nearest_boundary(self, tier_idx, time):
        """Return (boundary_time, distance) for the nearest boundary in tier."""
        tier = self.textgrid_data.tiers[tier_idx]
        best_time = None
        best_dist = float('inf')
        if tier.tier_class == "IntervalTier":
            for iv in tier.intervals:
                for bt in (iv.xmin, iv.xmax):
                    d = abs(bt - time)
                    if d < best_dist:
                        best_dist = d
                        best_time = bt
        elif tier.tier_class == "TextTier":
            for pt in tier.points:
                d = abs(pt.time - time)
                if d < best_dist:
                    best_dist = d
                    best_time = pt.time
        return best_time, best_dist

    def _time_threshold_for_pixels(self, pixels=5):
        """Convert a pixel distance to time units for hit detection."""
        vb = self._spec_plot.getViewBox()
        r = vb.viewRange()
        view_w = r[0][1] - r[0][0]
        px_w = vb.width()
        return pixels * view_w / px_w if px_w > 0 else 0.01

    def _add_boundary(self, tier_idx, time):
        """Add a boundary at the given time in the specified tier."""
        tier = self.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "IntervalTier":
            for i, iv in enumerate(tier.intervals):
                if iv.xmin < time < iv.xmax:
                    old_text = iv.text
                    tier.intervals[i] = Interval(iv.xmin, time, old_text)
                    tier.intervals.insert(i + 1, Interval(time, iv.xmax, ""))
                    return True
        elif tier.tier_class == "TextTier":
            pt = Point(time, "")
            for i, existing in enumerate(tier.points):
                if time < existing.time:
                    tier.points.insert(i, pt)
                    return True
            tier.points.append(pt)
            return True
        return False

    def _move_boundary(self, tier_idx, old_time, new_time):
        """Move a boundary from old_time to new_time in the specified tier."""
        tier = self.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "IntervalTier":
            for iv in tier.intervals:
                if iv.xmax == old_time:
                    iv.xmax = new_time
                elif iv.xmin == old_time:
                    iv.xmin = new_time
        elif tier.tier_class == "TextTier":
            for pt in tier.points:
                if pt.time == old_time:
                    pt.time = new_time
                    break

    def _delete_boundary(self, tier_idx, boundary_time):
        """Delete a boundary, merging adjacent intervals."""
        tier = self.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "IntervalTier":
            if boundary_time == tier.xmin or boundary_time == tier.xmax:
                return False
            left_idx = None
            right_idx = None
            for i, iv in enumerate(tier.intervals):
                if iv.xmax == boundary_time:
                    left_idx = i
                if iv.xmin == boundary_time:
                    right_idx = i
            if left_idx is not None and right_idx is not None:
                # Merge labels from both sides of the deleted boundary
                left = tier.intervals[left_idx].text
                right = tier.intervals[right_idx].text
                left_text = "" if is_empty_label(left) else left.strip()
                right_text = "" if is_empty_label(right) else right.strip()
                if left_text and right_text:
                    merged = f"{left_text} {right_text}"
                else:
                    merged = left_text or right_text
                tier.intervals[left_idx] = Interval(
                    tier.intervals[left_idx].xmin,
                    tier.intervals[right_idx].xmax,
                    merged,
                )
                tier.intervals.pop(right_idx)
                return True
        elif tier.tier_class == "TextTier":
            for i, pt in enumerate(tier.points):
                if pt.time == boundary_time:
                    tier.points.pop(i)
                    return True
        return False

    def _compute_drag_constraints(self, tier_idx, boundary_time):
        """Compute min/max times for dragging a boundary."""
        tier = self.textgrid_data.tiers[tier_idx]
        epsilon = 0.001
        if tier.tier_class == "IntervalTier":
            prev_boundary = tier.xmin
            next_boundary = tier.xmax
            for iv in tier.intervals:
                if iv.xmax < boundary_time and iv.xmax > prev_boundary:
                    prev_boundary = iv.xmax
                if iv.xmin > boundary_time and iv.xmin < next_boundary:
                    next_boundary = iv.xmin
            self._drag_min_time = prev_boundary + epsilon
            self._drag_max_time = next_boundary - epsilon
        elif tier.tier_class == "TextTier":
            prev_time = tier.xmin
            next_time = tier.xmax
            for pt in tier.points:
                if pt.time < boundary_time and pt.time > prev_time:
                    prev_time = pt.time
                if pt.time > boundary_time and pt.time < next_time:
                    next_time = pt.time
            self._drag_min_time = prev_time + epsilon
            self._drag_max_time = next_time - epsilon

    def _find_aligned_boundaries(self, source_tier_idx, boundary_time):
        """Find boundaries on other tiers at exactly the same time."""
        aligned = []
        for i, tier in enumerate(self.textgrid_data.tiers):
            if i == source_tier_idx:
                continue
            if tier.tier_class == "IntervalTier":
                for iv in tier.intervals:
                    if iv.xmin == boundary_time and iv.xmin != tier.xmin:
                        aligned.append((i, boundary_time))
                        break
                    if iv.xmax == boundary_time and iv.xmax != tier.xmax:
                        aligned.append((i, boundary_time))
                        break
            elif tier.tier_class == "TextTier":
                for pt in tier.points:
                    if pt.time == boundary_time:
                        aligned.append((i, boundary_time))
                        break
        return aligned

    def _compute_multi_drag_constraints(self, all_tiers_times):
        """Compute drag constraints as intersection across multiple tiers."""
        overall_min = -float('inf')
        overall_max = float('inf')
        for tier_idx, bt in all_tiers_times:
            self._compute_drag_constraints(tier_idx, bt)
            overall_min = max(overall_min, self._drag_min_time)
            overall_max = min(overall_max, self._drag_max_time)
        self._drag_min_time = overall_min
        self._drag_max_time = overall_max

    # -------------------------------------------------------------------
    # Interval/point selection
    # -------------------------------------------------------------------

    def visible_tier_indices(self):
        """Indices of the tiers currently shown, in display order."""
        if self.textgrid_data is None:
            return []
        return [i for i in range(len(self.textgrid_data.tiers))
                if i not in self.hidden_tiers]

    def step_active_tier(self, delta):
        """Move the active tier *delta* places through the visible tiers.

        The selection travels with it: the segment on the new tier covering
        the same moment is selected, so stepping up and down a stack follows
        one point through the annotation instead of starting over. The moment
        is the middle of the current selection, or the centre of the view when
        nothing is selected -- the anchor ``step_selection`` already uses. A
        tier with nothing there (a point tier between its points) becomes
        active with no selection.
        """
        visible = self.visible_tier_indices()
        if not visible:
            return None
        if self._active_tier in visible:
            pos = visible.index(self._active_tier) + delta
            pos = max(0, min(len(visible) - 1, pos))
        else:
            pos = 0
        if (self._selection_start is not None
                and self._selection_end is not None):
            anchor = (self._selection_start + self._selection_end) / 2.0
        else:
            anchor = (self.view_start + self.view_end) / 2.0
        self._active_tier = visible[pos]
        self._clear_selection()
        self._select_interval(self._active_tier, anchor)
        self.render()
        return self.textgrid_data.tiers[self._active_tier].name

    def step_selection(self, delta):
        """Select the interval *delta* places along the active tier.

        With nothing selected yet this starts from whatever is at the centre
        of the view, so the keyboard picks up where the eye already is.
        """
        if self.textgrid_data is None or self._active_tier is None:
            return None
        tier = self.textgrid_data.tiers[self._active_tier]
        if tier.tier_class != "IntervalTier" or not tier.intervals:
            return None

        if (self._selected_interval is not None
                and self._selected_interval[0] == self._active_tier):
            index = self._selected_interval[1] + delta
        else:
            centre = (self.view_start + self.view_end) / 2.0
            index = 0
            for i, iv in enumerate(tier.intervals):
                if iv.xmin <= centre <= iv.xmax:
                    index = i
                    break
            else:
                index = 0 if delta > 0 else len(tier.intervals) - 1
                delta = 0
            index += delta

        index = max(0, min(len(tier.intervals) - 1, index))
        iv = tier.intervals[index]
        self._select_interval(self._active_tier, (iv.xmin + iv.xmax) / 2.0)
        # The highlight is cheap and wanted immediately; the view range only
        # reaches the plot through a render, so ask for one when the window
        # actually moved. request_render coalesces a held-down arrow key
        # rather than queueing a full redraw per repeat.
        moved = self.centre_view_on(iv.xmin, iv.xmax)
        self._draw_selection_overlay()
        if moved:
            self.request_render()
        return iv

    def show_item(self, tier_name, index, context_s=1.0):
        """Select item *index* of the tier called *tier_name* and zoom to it.

        The view is at least *context_s* wide, so the item is seen with its
        neighbours.  The tier becomes the active one.  Returns False, leaving
        the view alone, when the tier or the item is not there -- the file
        may have been edited since whoever named it looked.
        """
        tg = self.textgrid_data
        if tg is None:
            return False
        tier_idx = next((i for i, t in enumerate(tg.tiers)
                         if t.name == tier_name), None)
        if tier_idx is None:
            return False
        tier = tg.tiers[tier_idx]
        items = (tier.intervals if tier.tier_class == "IntervalTier"
                 else tier.points)
        if not 0 <= index < len(items):
            return False
        if tier.tier_class == "IntervalTier":
            xmin, xmax = items[index].xmin, items[index].xmax
        else:
            xmin = xmax = items[index].time

        width = min(self.total_duration, max(context_s, 3 * (xmax - xmin)))
        centre = (xmin + xmax) / 2.0
        start = max(0.0, min(self.total_duration - width, centre - width / 2))
        self.set_view(start, start + width)
        self._active_tier = tier_idx
        self._select_interval(tier_idx, centre)
        return True

    def centre_view_on(self, xmin, xmax):
        """Centre the view on [*xmin*, *xmax*], keeping its width.

        Centring on every step rather than only when the segment falls off
        the edge: a segment reached at the edge of the window is one you
        cannot see the context of, and context is the whole reason for
        looking. The view stops centring where it would run past either end
        of the recording, so the first and last segments sit off-centre.

        Returns whether the view actually moved, so a caller can skip a
        redraw that would show the same thing.
        """
        width = self.view_end - self.view_start
        centre = (xmin + xmax) / 2.0
        start = max(0.0, min(self.total_duration - width, centre - width / 2.0))
        if start == self.view_start:
            return False
        self.set_view(start, start + width)
        return True

    def _select_interval(self, tier_idx, click_time):
        """Select the interval or point containing/nearest to click_time."""
        tier = self.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "IntervalTier":
            for i, iv in enumerate(tier.intervals):
                if iv.xmin <= click_time <= iv.xmax:
                    self._selected_interval = (tier_idx, i)
                    self._selected_boundary = None
                    self._selection_start = iv.xmin
                    self._selection_end = iv.xmax
                    if self._label_edit is not None:
                        self._label_edit.setEnabled(True)
                        self._label_edit.setText(iv.text)
                    self._push_selection_status()
                    return True
        elif tier.tier_class == "TextTier":
            threshold = self._time_threshold_for_pixels(10)
            best_pt_idx = None
            best_dist = float('inf')
            for i, pt in enumerate(tier.points):
                d = abs(pt.time - click_time)
                if d < best_dist:
                    best_dist = d
                    best_pt_idx = i
            if best_pt_idx is not None and best_dist <= threshold:
                self._selected_interval = (tier_idx, best_pt_idx)
                self._selected_boundary = None
                pt = tier.points[best_pt_idx]
                self._selection_start = pt.time
                self._selection_end = pt.time
                if self._label_edit is not None:
                    self._label_edit.setEnabled(True)
                    self._label_edit.setText(pt.mark)
                self._push_selection_status()
                return True
        return False

    def focus_label_for_selection(self, tier_idx):
        """Put the caret in the label editor for the selection on *tier_idx*.

        An interval's label is selected whole, so the next keystroke replaces
        it; a point's caret goes to the end instead, where Delete removes the
        point rather than a character of its mark.
        """
        if self._label_edit is None or self.textgrid_data is None:
            return
        self._label_edit.setFocus()
        tier = self.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "TextTier":
            self._label_edit.deselect()
            self._label_edit.setCursorPosition(len(self._label_edit.text()))
        else:
            self._label_edit.selectAll()

    def _clear_selection(self):
        """Clear interval/boundary/time selection."""
        self._selected_interval = None
        self._selected_boundary = None
        self._selection_start = None
        self._selection_end = None
        if self._label_edit is not None:
            self._label_edit.setEnabled(False)
            self._label_edit.clear()

    def _selection_time_text(self):
        """Time portion of the status readout for the current selection.

        Returns None when nothing is selected (caller falls back to the
        cursor position).
        """
        if self._selected_interval is not None and self.textgrid_data is not None:
            tier_idx, item_idx = self._selected_interval
            if 0 <= tier_idx < len(self.textgrid_data.tiers):
                tier = self.textgrid_data.tiers[tier_idx]
                if (tier.tier_class == "TextTier"
                        and 0 <= item_idx < len(tier.points)):
                    pt = tier.points[item_idx]
                    return f"Point: {pt.time:.4f} s"
                if (tier.tier_class == "IntervalTier"
                        and 0 <= item_idx < len(tier.intervals)):
                    iv = tier.intervals[item_idx]
                    return (f"Start: {iv.xmin:.4f} s  |  "
                            f"End: {iv.xmax:.4f} s  |  "
                            f"Duration: {iv.xmax - iv.xmin:.4f} s")
        if (self._selection_start is not None
                and self._selection_end is not None
                and self._selection_end > self._selection_start):
            return (f"Start: {self._selection_start:.4f} s  |  "
                    f"End: {self._selection_end:.4f} s  |  "
                    f"Duration: {self._selection_end - self._selection_start:.4f} s")
        return None

    def _push_selection_status(self):
        """Show the current selection's time info in the status bar."""
        if self._status_callback is None:
            return
        text = self._selection_time_text()
        if text is not None:
            self._status_callback(text)

    # -------------------------------------------------------------------
    # Mouse event coordinate mapping
    # -------------------------------------------------------------------

    def _map_event_to_data(self, event):
        """Map a QMouseEvent to data coordinates.

        Returns (plot_name, plot, time, y_value, tier_idx) or
        (None, None, None, None, None) if outside all plots.

        plot_name: 'spec', 'wave', or 'tier'
        """
        pos = event.position() if hasattr(event, 'position') else event.pos()
        scene_pos = self._glw.mapToScene(pos.toPoint())

        # Check each plot
        for name, plot in self._iter_plots():
            vb = plot.getViewBox()
            if vb is None:
                continue
            scene_rect = vb.sceneBoundingRect()
            if scene_rect.contains(scene_pos):
                mouse_point = vb.mapSceneToView(scene_pos)
                tier_idx = self._tier_index_for_plot(plot) if name == 'tier' else None
                return name, plot, mouse_point.x(), mouse_point.y(), tier_idx

        return None, None, None, None, None

    def _iter_plots(self):
        """Yield (name, plot) for all active plots."""
        if self._wave_plot is not None:
            yield ('wave', self._wave_plot)
        if self._spec_plot is not None:
            yield ('spec', self._spec_plot)
        for tp in self._tier_plots:
            yield ('tier', tp)

    # -------------------------------------------------------------------
    # Mouse scroll — zoom
    # -------------------------------------------------------------------

    def _on_scroll(self, event):
        """Mouse wheel zoom — centered on cursor position."""
        if not self.has_timeline:
            return
        _, _, time, _, _ = self._map_event_to_data(event)
        if time is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom(1.0 / ZOOM_FACTOR, center_time=time)
        elif delta < 0:
            self.zoom(ZOOM_FACTOR, center_time=time)
        else:
            return
        if self._on_view_changed_callback:
            self._on_view_changed_callback()
        self.request_render()

    # -------------------------------------------------------------------
    # Mouse double click
    # -------------------------------------------------------------------

    def _on_mouse_double_click(self, event):
        """Handle double-click for label editing."""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.textgrid_data is None:
            return
        name, plot, time, y, tier_idx = self._map_event_to_data(event)
        if name == 'tier' and tier_idx is not None and time is not None:
            old_active = self._active_tier
            self._active_tier = tier_idx
            self._select_interval(tier_idx, time)
            self.focus_label_for_selection(tier_idx)
            if old_active != tier_idx:
                self.render()
            else:
                self._draw_selection_overlay()

    # -------------------------------------------------------------------
    # Mouse press
    # -------------------------------------------------------------------

    def _on_mouse_press(self, event):
        is_right = (event.button() == Qt.MouseButton.RightButton)
        is_left = (event.button() == Qt.MouseButton.LeftButton)

        if is_right:
            if not self.edit_mode:
                return
        elif not is_left:
            return

        # --- Click on a tier's name (left axis) → rename ---
        if is_left and self.textgrid_data is not None and self._tier_plots:
            pos = (event.position() if hasattr(event, 'position')
                   else event.pos())
            scene_pos = self._glw.mapToScene(pos.toPoint())
            for i, tp in enumerate(self._tier_plots):
                ax = tp.getAxis('left')
                if ax.sceneBoundingRect().contains(scene_pos):
                    self._prompt_rename_tier(self._tier_plot_indices[i])
                    return

        name, plot, time, y, tier_idx = self._map_event_to_data(event)

        # --- TextGrid tier click (left-click only) ---
        if is_left and self.textgrid_data is not None and name == 'tier' and tier_idx is not None and time is not None:
            old_active = self._active_tier
            self._active_tier = tier_idx

            # Check if clicking on a shadow boundary circle
            if self._selected_boundary is not None:
                sel_tier, sel_time = self._selected_boundary
                if tier_idx != sel_tier:
                    threshold = self._time_threshold_for_pixels(8)
                    if abs(time - sel_time) <= threshold:
                        if self._add_boundary(tier_idx, sel_time):
                            if self._on_textgrid_edited is not None:
                                self._on_textgrid_edited()
                            self._selected_boundary = (tier_idx, sel_time)
                            self._selected_interval = None
                            self.render()
                        return

            # Check if near a boundary
            tier = self.textgrid_data.tiers[tier_idx]
            bt, dist = self._find_nearest_boundary(tier_idx, time)
            threshold = self._time_threshold_for_pixels(5)

            if tier.tier_class == "TextTier":
                if bt is not None and dist <= threshold:
                    self._select_interval(tier_idx, time)
                    self._selected_boundary = None
                    # Don't auto-focus label edit for TextTier points —
                    # this allows Delete key to reach the main window for
                    # point deletion.  User can click the label field to
                    # edit if needed.
                    self._start_boundary_drag(tier_idx, bt, event)
                    if old_active != tier_idx:
                        self.render()
                    return
                else:
                    self._selected_interval = None
                    self._selected_boundary = None
                    if self._label_edit is not None:
                        self._label_edit.setEnabled(False)
                        self._label_edit.clear()
                    if old_active != tier_idx:
                        self.render()
                    else:
                        self._draw_selection_overlay()
                return

            # IntervalTier
            if bt is not None and dist <= threshold:
                self._selected_interval = None
                if self._label_edit is not None:
                    self._label_edit.setEnabled(False)
                    self._label_edit.clear()
                if tier.tier_class == "IntervalTier" and (bt == tier.xmin or bt == tier.xmax):
                    self._selected_boundary = (tier_idx, bt)
                    if old_active != tier_idx:
                        self.render()
                    else:
                        self._draw_selection_overlay()
                    return
                # Draggable boundary
                self._selected_boundary = None
                self._start_boundary_drag(tier_idx, bt, event)
                self.render()
                return
            else:
                self._select_interval(tier_idx, time)
                # Give focus to label edit so user can type immediately
                if self._label_edit is not None and self._label_edit.isEnabled():
                    self._label_edit.setFocus()
                    tier = self.textgrid_data.tiers[tier_idx]
                    if tier.tier_class == "TextTier":
                        self._label_edit.deselect()
                        self._label_edit.setCursorPosition(
                            len(self._label_edit.text()))
                if old_active != tier_idx:
                    self.render()
                else:
                    self._draw_selection_overlay()
                return

        # --- Spectrogram/waveform click (non-edit mode) ---
        if not self.edit_mode:
            if name in ('spec', 'wave') and time is not None:
                self._click_time = time
                self._selected_interval = None
                self._selected_boundary = None
                self._selection_start = None
                self._selection_end = None
                if self._label_edit is not None:
                    self._label_edit.setEnabled(False)
                    self._label_edit.clear()
                if self._crosshair_visible:
                    self._hide_crosshair()
                self._spec_dragging = True
                self._spec_drag_start = time
                if self._status_callback:
                    if name == 'spec':
                        self._status_callback(
                            f"Time: {time:.4f} s  |  Frequency: {y:.1f} Hz")
                    else:
                        self._status_callback(f"Time: {time:.4f} s")
            return

        # --- Edit mode: formant drawing/erasing (only on spectrogram) ---
        if name != 'spec' or time is None:
            return
        self.is_drawing = True
        self._is_erasing = is_right
        self._last_frame_idx = -1
        self._last_frame_freq = None
        self._stroke_times = []
        self._stroke_freqs = []
        self._stroke_changes = []

        # Create stroke scatter
        fn = self.active_formant + 1
        color = "#888888" if self._is_erasing else FORMANT_COLORS.get(fn, "#ffffff")
        qc = QColor(color)
        self._stroke_scatter = pg.ScatterPlotItem(
            size=5, pen=pg.mkPen('white', width=0.3),
            brush=pg.mkBrush(qc.red(), qc.green(), qc.blue(), 255),
        )
        self._spec_plot.addItem(self._stroke_scatter)
        self._apply_edit(time, y)

    def _snap_to_boundary(self, time, exclude_tier_indices, exclude_time):
        """If snap is enabled, return the nearest boundary on any tier NOT
        in *exclude_tier_indices* within tolerance, else return *time*."""
        if (self._snap_enabled_cb is None
                or not self._snap_enabled_cb.isChecked()):
            return time
        if isinstance(exclude_tier_indices, int):
            exclude_tier_indices = {exclude_tier_indices}
        tolerance = self._snap_tolerance_spin.value()
        best_t = time
        best_dist = tolerance
        for ti, tier in enumerate(self.textgrid_data.tiers):
            if ti in exclude_tier_indices:
                continue
            if tier.tier_class == "IntervalTier":
                for iv in tier.intervals:
                    for bt in (iv.xmin, iv.xmax):
                        d = abs(bt - time)
                        if d < best_dist:
                            best_dist = d
                            best_t = bt
            elif tier.tier_class == "TextTier":
                for pt in tier.points:
                    d = abs(pt.time - time)
                    if d < best_dist:
                        best_dist = d
                        best_t = pt.time
        return best_t

    def _start_boundary_drag(self, tier_idx, bt, event):
        """Arm a boundary drag operation.

        The marker does not move yet: dragging only becomes active once the
        mouse travels DRAG_START_PX from the press position, so a plain
        click selects without shifting the marker.
        """
        self._dragging_boundary = True
        self._drag_active = False
        pos = event.position() if hasattr(event, 'position') else event.pos()
        self._drag_press_pos = (pos.x(), pos.y())
        self._drag_tier_index = tier_idx
        self._drag_original_time = bt

        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift:
            aligned = self._find_aligned_boundaries(tier_idx, bt)
            self._drag_aligned = aligned
            self._compute_multi_drag_constraints([(tier_idx, bt)] + aligned)
        else:
            self._drag_aligned = []
            self._compute_drag_constraints(tier_idx, bt)

        # Create drag feedback lines
        self._drag_lines = []
        red_pen = pg.mkPen('#ff0000', width=2.5)
        for p in [self._spec_plot, self._wave_plot]:
            if p is not None:
                line = pg.InfiniteLine(pos=bt, angle=90, pen=red_pen, movable=False)
                p.addItem(line)
                self._drag_lines.append((p, line))
        drag_tier_plot = self._plot_for_tier(tier_idx)
        if drag_tier_plot is not None:
            line = pg.InfiniteLine(pos=bt, angle=90, pen=red_pen, movable=False)
            drag_tier_plot.addItem(line)
            self._drag_lines.append((drag_tier_plot, line))
        for a_tier_idx, _ in self._drag_aligned:
            a_plot = self._plot_for_tier(a_tier_idx)
            if a_plot is not None:
                line = pg.InfiniteLine(pos=bt, angle=90, pen=red_pen, movable=False)
                a_plot.addItem(line)
                self._drag_lines.append((a_plot, line))

    # -------------------------------------------------------------------
    # Mouse release
    # -------------------------------------------------------------------

    def _on_mouse_release(self, event):
        # --- End boundary drag ---
        if self._dragging_boundary:
            # Plain click (never crossed the drag threshold): select the
            # marker but do NOT move it or touch the TextGrid.
            if not self._drag_active:
                tier = self.textgrid_data.tiers[self._drag_tier_index]
                if tier.tier_class != "TextTier":
                    # Points were already selected on press; for interval
                    # boundaries, select so aligned-boundary circles appear.
                    self._selected_boundary = (self._drag_tier_index,
                                               self._drag_original_time)
                for p, line in self._drag_lines:
                    try:
                        p.removeItem(line)
                    except Exception:
                        pass
                self._drag_lines = []
                self._drag_aligned = []
                self._dragging_boundary = False
                self._drag_active = False
                self._drag_tier_index = None
                self._drag_original_time = None
                self.render()
                return

            _, _, time, _, _ = self._map_event_to_data(event)
            final_time = self._drag_original_time
            if time is not None:
                final_time = max(self._drag_min_time,
                                 min(self._drag_max_time, time))
                # Snap to nearest boundary on tiers NOT in the drag group
                exclude = {self._drag_tier_index}
                for a_ti, _ in self._drag_aligned:
                    exclude.add(a_ti)
                snapped = self._snap_to_boundary(
                    final_time, exclude,
                    self._drag_original_time)
                # Only snap if result is still within drag constraints
                if self._drag_min_time <= snapped <= self._drag_max_time:
                    final_time = snapped
            self._move_boundary(self._drag_tier_index,
                                self._drag_original_time, final_time)
            for a_tier_idx, a_time in self._drag_aligned:
                self._move_boundary(a_tier_idx, a_time, final_time)
            # For TextTier points, keep _selected_interval (set during
            # mouse press) so Delete key can find the point.  Only set
            # _selected_boundary for IntervalTier boundaries.
            tier = self.textgrid_data.tiers[self._drag_tier_index]
            if tier.tier_class == "TextTier":
                # Re-select the moved point so _selected_interval is up
                # to date with the (possibly dragged) new time.
                self._select_interval(self._drag_tier_index, final_time)
                # Focus the label edit with cursor at end so user can
                # edit text (Backspace) or delete the point (Delete).
                if self._label_edit is not None and self._label_edit.isEnabled():
                    self._label_edit.setFocus()
                    self._label_edit.deselect()
                    self._label_edit.setCursorPosition(
                        len(self._label_edit.text()))
            else:
                self._selected_boundary = (self._drag_tier_index, final_time)
            if self._on_textgrid_edited is not None:
                self._on_textgrid_edited()
            # Clean up drag lines
            for p, line in self._drag_lines:
                try:
                    p.removeItem(line)
                except Exception:
                    pass
            self._drag_lines = []
            self._drag_aligned = []
            self._dragging_boundary = False
            self._drag_active = False
            self._drag_tier_index = None
            self._drag_original_time = None
            self.render()
            return

        # --- End spectrogram drag selection ---
        if self._spec_dragging:
            self._spec_dragging = False
            # Remove drag selection regions
            for p, region in self._spec_sel_regions:
                try:
                    p.removeItem(region)
                except Exception:
                    pass
            self._spec_sel_regions = []
            # Determine if real drag or just click
            _, _, time, _, _ = self._map_event_to_data(event)
            if time is not None and self._spec_drag_start is not None:
                drag_dist = abs(time - self._spec_drag_start)
                threshold = self._time_threshold_for_pixels(5)
                if drag_dist > threshold:
                    self._selection_start = min(self._spec_drag_start, time)
                    self._selection_end = max(self._spec_drag_start, time)
                else:
                    self._selection_start = None
                    self._selection_end = None
            self._spec_drag_start = None
            self._draw_selection_overlay()
            self._push_selection_status()
            return

        # --- End formant edit stroke ---
        if not self.is_drawing:
            return
        self.is_drawing = False
        self._last_frame_idx = -1
        self._last_frame_freq = None

        if self._stroke_scatter is not None:
            try:
                self._spec_plot.removeItem(self._stroke_scatter)
            except Exception:
                pass
            self._stroke_scatter = None
        self._stroke_times = []
        self._stroke_freqs = []

        if self.edit_mode:
            if self._stroke_changes:
                desc = "Erase" if self._is_erasing else "Draw"
                entry = UndoEntry(desc, list(self._stroke_changes))
                self._undo_stack.append(entry)
                self._redo_stack.clear()
                if len(self._undo_stack) > MAX_UNDO_STEPS:
                    self._undo_stack.pop(0)
                self._stroke_changes = []
            self._is_erasing = False
            if self._on_formant_edited is not None:
                self._on_formant_edited()
            self.render()

    # -------------------------------------------------------------------
    # Mouse move
    # -------------------------------------------------------------------

    def _on_mouse_move(self, event):
        # --- Boundary drag ---
        if self._dragging_boundary:
            if not self._drag_active:
                pos = (event.position() if hasattr(event, 'position')
                       else event.pos())
                dx = pos.x() - self._drag_press_pos[0]
                dy = pos.y() - self._drag_press_pos[1]
                if dx * dx + dy * dy < DRAG_START_PX * DRAG_START_PX:
                    return  # still a click — don't move the marker
                self._drag_active = True
            _, _, time, _, _ = self._map_event_to_data(event)
            if time is not None:
                new_time = max(self._drag_min_time,
                               min(self._drag_max_time, time))
                for p, line in self._drag_lines:
                    line.setValue(new_time)
            return

        # --- Spectrogram drag selection ---
        if self._spec_dragging:
            _, _, time, _, _ = self._map_event_to_data(event)
            if time is not None:
                # Lazy init regions on first move
                if not self._spec_sel_regions:
                    x0 = min(self._spec_drag_start, time)
                    x1 = max(self._spec_drag_start, time)
                    for plot in [self._spec_plot, self._wave_plot] + self._tier_plots:
                        if plot is None:
                            continue
                        alpha = 40 if plot in self._tier_plots else 65
                        region = pg.LinearRegionItem(
                            values=[x0, x1], movable=False,
                            brush=pg.mkBrush(51, 102, 204, alpha),
                            pen=pg.mkPen(None),
                        )
                        plot.addItem(region)
                        self._spec_sel_regions.append((plot, region))
                else:
                    x0 = min(self._spec_drag_start, time)
                    x1 = max(self._spec_drag_start, time)
                    for _, region in self._spec_sel_regions:
                        region.setRegion([x0, x1])
            return

        # --- Crosshair + readout ---
        if self._playback_playing:
            return
        name, plot, time, y, tier_idx = self._map_event_to_data(event)

        if name == 'spec' and time is not None:
            self._hover_time = time
            self._update_crosshair(time, y, on_spectrogram=True)
            if self._status_callback and not self.is_drawing:
                time_part = (self._selection_time_text()
                             or f"Time: {time:.4f} s")
                self._status_callback(
                    f"{time_part}  |  Frequency: {y:.1f} Hz")
        elif name == 'wave' and time is not None:
            self._hover_time = time
            self._update_crosshair(time, y, on_spectrogram=False)
            if self._status_callback and not self.is_drawing:
                rms = self._get_rms_at_time(time)
                rms_db = 20 * np.log10(rms + 1e-20)
                time_part = (self._selection_time_text()
                             or f"Time: {time:.4f} s")
                self._status_callback(
                    f"{time_part}  |  RMS: {rms:.4f} ({rms_db:.1f} dB)")
        elif self._crosshair_visible:
            self._hide_crosshair()

        # Formant editing
        if not self.is_drawing or not self.edit_mode:
            return
        if name != 'spec' or time is None:
            return
        self._apply_edit(time, y)

    def _update_crosshair(self, xdata, ydata, on_spectrogram=True):
        """Move crosshair lines to cursor position."""
        if self._crosshair_v is None:
            return
        self._crosshair_v.setValue(xdata)
        if on_spectrogram and ydata is not None:
            self._crosshair_h.setValue(ydata)

        if not self._crosshair_visible:
            self._crosshair_v.setVisible(True)
            self._crosshair_h.setVisible(on_spectrogram)
            if self._crosshair_wave_v is not None:
                self._crosshair_wave_v.setVisible(True)
            self._crosshair_visible = True
        else:
            self._crosshair_h.setVisible(on_spectrogram)

        if self._crosshair_wave_v is not None:
            self._crosshair_wave_v.setValue(xdata)

    def _get_rms_at_time(self, time_s, window=0.01):
        """Compute RMS amplitude in a short window centered on time_s."""
        if self.sound is None:
            return 0.0
        sr = self.sound.sampling_frequency
        samples = self.sound.values[0]
        half_win = int(window * 0.5 * sr)
        center = int(time_s * sr)
        i0 = max(0, center - half_win)
        i1 = min(len(samples), center + half_win)
        if i1 <= i0:
            return 0.0
        chunk = samples[i0:i1]
        return float(np.sqrt(np.mean(chunk ** 2)))

    def _hide_crosshair(self):
        """Hide crosshair when cursor leaves."""
        if self._crosshair_h is None:
            return
        self._crosshair_h.setVisible(False)
        self._crosshair_v.setVisible(False)
        if self._crosshair_wave_v is not None:
            self._crosshair_wave_v.setVisible(False)
        self._crosshair_visible = False

    # -------------------------------------------------------------------
    # Audio playback
    # -------------------------------------------------------------------

    def play_audio(self, start_time, end_time):
        """Play audio from start_time to end_time with animated cursor."""
        if self.sound is None:
            return
        if self._playback_playing:
            self.stop_playback()

        sr = int(self.sound.sampling_frequency)
        samples = self.sound.values[0]
        start_sample = max(0, int(start_time * sr))
        end_sample = min(len(samples), int(end_time * sr))
        if end_sample <= start_sample:
            return

        audio_chunk = samples[start_sample:end_sample].astype('float32')
        self._playback_start_time = start_time
        self._playback_end_time = end_time
        self._playback_playing = True

        # Use Qt's native QAudioSink instead of sounddevice/PortAudio.
        # PortAudio's bundled DLL in the PyInstaller exe defaults to the
        # high-latency MME backend, causing short segments to be clipped.
        # QAudioSink uses the Windows audio stack directly and works
        # identically in both the Python script and the frozen exe.
        fmt = QAudioFormat()
        fmt.setSampleRate(sr)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)

        # Pad with ~50ms of silence so the audio sink fully flushes the
        # last real samples before transitioning to IdleState.  Without
        # this, short segments can appear to cut off early because the
        # sink stops before the tail of the buffer reaches the DAC.
        pad_samples = int(sr * 0.05)
        silence = np.zeros(pad_samples, dtype='float32')
        padded = np.concatenate([audio_chunk, silence])

        self._playback_audio_buf = QBuffer()
        self._playback_audio_buf.setData(QByteArray(padded.tobytes()))
        self._playback_audio_buf.open(QIODevice.OpenModeFlag.ReadOnly)

        self._playback_audio_sink = QAudioSink(fmt)
        self._playback_audio_sink.stateChanged.connect(self._on_audio_state_changed)
        self._playback_audio_sink.start(self._playback_audio_buf)
        self._playback_start_wall = _time.monotonic()

        # Create green cursor lines on all plots
        green_pen = pg.mkPen('#00ff44', width=1.5)
        self._playback_cursors = []
        for _, plot in self._iter_plots():
            line = pg.InfiniteLine(pos=start_time, angle=90, pen=green_pen, movable=False)
            plot.addItem(line)
            self._playback_cursors.append((plot, line))

        self._playback_timer = QTimer()
        self._playback_timer.timeout.connect(self._update_playback_cursor)
        self._playback_timer.start(30)

    def _on_audio_state_changed(self, state):
        """Called when QAudioSink transitions state (e.g. idle = done)."""
        from PyQt6.QtMultimedia import QAudio
        if state == QAudio.State.IdleState and self._playback_playing:
            self._cleanup_playback_visuals()

    def _cleanup_playback_visuals(self):
        """Remove cursor lines, timer, and audio resources."""
        self._playback_playing = False
        if self._playback_timer is not None:
            self._playback_timer.stop()
            self._playback_timer = None
        for p, line in self._playback_cursors:
            try:
                p.removeItem(line)
            except Exception:
                pass
        self._playback_cursors = []
        if self._playback_audio_sink is not None:
            self._playback_audio_sink.stop()
            self._playback_audio_sink = None
        if self._playback_audio_buf is not None:
            self._playback_audio_buf.close()
            self._playback_audio_buf = None
        self.render()

    def stop_playback(self):
        """Stop audio playback immediately (user-initiated)."""
        if not self._playback_playing:
            return
        self._cleanup_playback_visuals()

    def _update_playback_cursor(self):
        """Timer callback: update playback cursor position."""
        if not self._playback_playing:
            return
        elapsed = _time.monotonic() - self._playback_start_wall
        current_time = self._playback_start_time + elapsed
        current_time = min(current_time, self._playback_end_time)
        for _, line in self._playback_cursors:
            line.setValue(current_time)

    # -------------------------------------------------------------------
    # Formant editing
    # -------------------------------------------------------------------

    def _apply_edit(self, time_s, freq_hz):
        """Apply an edit at the given time/frequency position."""
        if self.formant_data is None:
            return
        fd = self.formant_data
        f_idx = self.active_formant
        frame_idx = np.argmin(np.abs(fd.times - time_s))
        if frame_idx == self._last_frame_idx:
            return

        if self._is_erasing:
            if (self._last_frame_idx >= 0
                    and abs(frame_idx - self._last_frame_idx) > 1):
                prev_fi = self._last_frame_idx
                step = 1 if frame_idx > prev_fi else -1
                n_steps = abs(frame_idx - prev_fi)
                for k in range(1, n_steps):
                    mid_fi = prev_fi + k * step
                    old_val = float(fd.values[f_idx, mid_fi])
                    old_mask = bool(fd.edited_mask[f_idx, mid_fi])
                    new_val = float(fd.original_values[f_idx, mid_fi])
                    fd.values[f_idx, mid_fi] = new_val
                    fd.edited_mask[f_idx, mid_fi] = False
                    self._stroke_changes.append(
                        (f_idx, mid_fi, old_val, old_mask, new_val, False))
                    self._quick_draw_edit_point(mid_fi, new_val)

            old_val = float(fd.values[f_idx, frame_idx])
            old_mask = bool(fd.edited_mask[f_idx, frame_idx])
            new_val = float(fd.original_values[f_idx, frame_idx])
            fd.values[f_idx, frame_idx] = new_val
            fd.edited_mask[f_idx, frame_idx] = False
            self._stroke_changes.append(
                (f_idx, frame_idx, old_val, old_mask, new_val, False))
            self._last_frame_idx = frame_idx
            self._last_frame_freq = new_val
            self._quick_draw_edit_point(frame_idx, new_val)
            return

        # Normal drawing
        if (self._last_frame_idx >= 0
                and abs(frame_idx - self._last_frame_idx) > 1
                and self._last_frame_freq is not None):
            prev_fi = self._last_frame_idx
            prev_freq = self._last_frame_freq
            step = 1 if frame_idx > prev_fi else -1
            n_steps = abs(frame_idx - prev_fi)
            for k in range(1, n_steps):
                mid_fi = prev_fi + k * step
                t = k / n_steps
                mid_freq = prev_freq + t * (freq_hz - prev_freq)
                old_val = float(fd.values[f_idx, mid_fi])
                old_mask = bool(fd.edited_mask[f_idx, mid_fi])
                fd.set_value(f_idx, mid_fi, mid_freq)
                self._stroke_changes.append(
                    (f_idx, mid_fi, old_val, old_mask, mid_freq, True))
                self._quick_draw_edit_point(mid_fi, mid_freq)

        old_val = float(fd.values[f_idx, frame_idx])
        old_mask = bool(fd.edited_mask[f_idx, frame_idx])
        fd.set_value(f_idx, frame_idx, freq_hz)
        self._stroke_changes.append(
            (f_idx, frame_idx, old_val, old_mask, freq_hz, True))
        self._last_frame_idx = frame_idx
        self._last_frame_freq = freq_hz
        self._quick_draw_edit_point(frame_idx, freq_hz)

    def _quick_draw_edit_point(self, frame_idx, freq_hz):
        """Draw edited point using scatter update."""
        if self._stroke_scatter is None:
            return
        t = self.formant_data.times[frame_idx]
        self._stroke_times.append(t)
        self._stroke_freqs.append(freq_hz)
        self._stroke_scatter.setData(
            x=self._stroke_times, y=self._stroke_freqs)

    # -------------------------------------------------------------------
    # Undo / Redo
    # -------------------------------------------------------------------

    def undo(self):
        """Undo the last formant edit."""
        if not self._undo_stack or self.formant_data is None:
            return False
        entry = self._undo_stack.pop()
        fd = self.formant_data
        for f_idx, frame_idx, old_val, old_mask, new_val, new_mask in entry.changes:
            fd.values[f_idx, frame_idx] = old_val
            fd.edited_mask[f_idx, frame_idx] = old_mask
        self._redo_stack.append(entry)
        self.render()
        return True

    def redo(self):
        """Redo the last undone formant edit."""
        if not self._redo_stack or self.formant_data is None:
            return False
        entry = self._redo_stack.pop()
        fd = self.formant_data
        for f_idx, frame_idx, old_val, old_mask, new_val, new_mask in entry.changes:
            fd.values[f_idx, frame_idx] = new_val
            fd.edited_mask[f_idx, frame_idx] = new_mask
        self._undo_stack.append(entry)
        self.render()
        return True




# ---------------------------------------------------------------------------
# Jump-to-click slider
# ---------------------------------------------------------------------------

class _JumpSlider(QSlider):
    """QSlider subclass that jumps directly to the clicked position.

    On click anywhere on the groove, the handle jumps to that position
    and then normal drag behaviour continues (so the user can fine-tune
    by holding and dragging after the initial jump).
    """

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # Jump the handle to the click position
            opt_width = self.width()
            click_x = event.position().x()
            val = self.minimum() + (self.maximum() - self.minimum()) * click_x / opt_width
            val = max(self.minimum(), min(self.maximum(), round(val)))
            self.setValue(int(val))
            # Emit sliderReleased so the spectrogram recomputes
            self.sliderReleased.emit()
        # Always call super so Qt starts handle tracking for drag
        super().mousePressEvent(event)


# Control Panel (sliders, settings)
# ---------------------------------------------------------------------------

class ControlPanel(QWidget):
    """Side panel with spectrogram and formant controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(260)
        self.setStyleSheet("""
            QWidget { background-color: #252530; color: #cccccc; }
            QGroupBox {
                font-weight: bold; border: 1px solid #444455;
                border-radius: 4px; margin-top: 8px; padding-top: 14px;
            }
            QGroupBox::title { padding: 0 6px; }
            QSlider::groove:horizontal {
                height: 6px; background: #444455; border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #6699cc; width: 14px; margin: -4px 0;
                border-radius: 7px;
            }
            QPushButton {
                background-color: #334455; border: 1px solid #556677;
                border-radius: 4px; padding: 6px 12px; color: #cccccc;
            }
            QPushButton:hover { background-color: #445566; }
            QPushButton:checked { background-color: #cc5544; border-color: #ee7766; }
            QLabel { font-size: 11px; }
            QCheckBox::indicator {
                width: 14px; height: 14px;
                border: 2px solid #888; border-radius: 3px;
                background-color: transparent;
            }
            QCheckBox::indicator:checked {
                border-color: #6699cc;
                background-color: #4477aa;
            }
            QComboBox, QDoubleSpinBox {
                background-color: #334455; border: 1px solid #556677;
                border-radius: 3px; padding: 3px; color: #cccccc;
            }
        """ + _checked_tick_qss())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # --- Spectrogram Display ---
        spec_group = QGroupBox("Spectrogram Display")
        spec_layout = QVBoxLayout(spec_group)

        self.dynamic_range_slider = self._make_slider(
            "Dynamic Range (dB)", 10, 100, int(DEFAULT_DYNAMIC_RANGE), spec_layout
        )
        self.brightness_slider = self._make_slider(
            "Brightness", -30, 30, 0, spec_layout
        )

        # Spectrogram window length (ms for display, stored as seconds)
        self.spec_window_slider = self._make_slider(
            "Window (ms)", 1, 20, int(DEFAULT_SPEC_WINDOW * 1000), spec_layout
        )

        # Max frequency
        freq_row = QHBoxLayout()
        freq_row.addWidget(QLabel("Max Freq (Hz):"))
        self.max_freq_spin = QDoubleSpinBox()
        self.max_freq_spin.setRange(1000, 20000)
        self.max_freq_spin.setValue(DEFAULT_SPEC_MAX_FREQ)
        self.max_freq_spin.setSingleStep(500)
        freq_row.addWidget(self.max_freq_spin)
        spec_layout.addLayout(freq_row)

        self.spec_defaults_btn = QPushButton("Reset to Defaults")
        self.spec_defaults_btn.setToolTip(
            f"Dynamic Range: {int(DEFAULT_DYNAMIC_RANGE)} dB, Brightness: 0, "
            f"Window: {int(DEFAULT_SPEC_WINDOW * 1000)} ms, "
            f"Max Freq: {int(DEFAULT_SPEC_MAX_FREQ)} Hz"
        )
        spec_layout.addWidget(self.spec_defaults_btn)

        layout.addWidget(spec_group)

        # --- Formant Settings ---
        fmt_group = QGroupBox("Formant Analysis")
        fmt_layout = QVBoxLayout(fmt_group)

        # Number of formants to display
        nf_row = QHBoxLayout()
        nf_row.addWidget(QLabel("Show formants:"))
        self.num_formants_combo = QComboBox()
        for n in range(1, 6):
            self.num_formants_combo.addItem(f"F1–F{n}", n)
        self.num_formants_combo.setCurrentIndex(2)  # F1–F3 default
        nf_row.addWidget(self.num_formants_combo)
        fmt_layout.addLayout(nf_row)

        # Max formant for analysis
        mf_row = QHBoxLayout()
        mf_row.addWidget(QLabel("Max formant (Hz):"))
        self.max_formant_spin = QDoubleSpinBox()
        self.max_formant_spin.setRange(3000, 8000)
        self.max_formant_spin.setValue(MAX_FORMANT_HZ)
        self.max_formant_spin.setSingleStep(500)
        mf_row.addWidget(self.max_formant_spin)
        fmt_layout.addLayout(mf_row)

        # Window length
        wl_row = QHBoxLayout()
        wl_row.addWidget(QLabel("Window (s):"))
        self.window_length_spin = QDoubleSpinBox()
        self.window_length_spin.setRange(0.005, 0.1)
        self.window_length_spin.setValue(DEFAULT_WINDOW_LENGTH)
        self.window_length_spin.setSingleStep(0.005)
        self.window_length_spin.setDecimals(3)
        wl_row.addWidget(self.window_length_spin)
        fmt_layout.addLayout(wl_row)

        # Pre-emphasis (affects formant analysis, not spectrogram)
        self.contrast_slider = self._make_slider(
            "Pre-emphasis (Hz)", 1, 200, int(DEFAULT_PRE_EMPHASIS), fmt_layout
        )

        self.edge_padding_cb = QCheckBox(
            f"Pad edges with {int(EDGE_PADDING_S * 1000)} ms silence")
        self.edge_padding_cb.setToolTip(
            "Analyse with silence added before and after the recording so "
            "the spectrogram and formant tracks reach the file edges.\n"
            "The silence is never shown, saved or exported: only frames "
            "inside the recording are kept.\n"
            "Frames near the edges are estimated partly from the silence — "
            "check them by hand."
        )
        fmt_layout.addWidget(self.edge_padding_cb)

        # Re-analyse button
        self.reanalyse_btn = QPushButton("Re-analyse Formants")
        fmt_layout.addWidget(self.reanalyse_btn)

        self.fmt_defaults_btn = QPushButton("Reset to Defaults")
        self.fmt_defaults_btn.setToolTip(
            f"Max Formant: {int(MAX_FORMANT_HZ)} Hz, "
            f"Window: {DEFAULT_WINDOW_LENGTH} s, "
            f"Pre-emphasis: {int(DEFAULT_PRE_EMPHASIS)} Hz, "
            "Edge padding: off"
        )
        fmt_layout.addWidget(self.fmt_defaults_btn)

        # Show/hide formants
        self.show_formants_cb = QCheckBox("Show formants")
        self.show_formants_cb.setChecked(True)
        fmt_layout.addWidget(self.show_formants_cb)

        layout.addWidget(fmt_group)

        # --- Edit Mode ---
        edit_group = QGroupBox("Formant Editing")
        edit_layout = QVBoxLayout(edit_group)

        self.edit_btn = QPushButton("✏  EDIT MODE  (Ctrl+E)")
        self.edit_btn.setCheckable(True)
        self.edit_btn.setStyleSheet("""
            QPushButton {
                font-weight: bold; font-size: 13px;
                padding: 8px; background-color: #334455;
            }
            QPushButton:checked {
                background-color: #cc4433; color: white;
            }
        """)
        edit_layout.addWidget(self.edit_btn)

        # Active formant indicator
        self.active_formant_label = QLabel("Active: F1")
        self.active_formant_label.setStyleSheet(
            f"font-weight: bold; font-size: 14px; color: {FORMANT_COLORS[1]};"
        )
        self.active_formant_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        edit_layout.addWidget(self.active_formant_label)

        edit_layout.addWidget(QLabel("Press F1–F5 to select formant"))

        # Undo button
        self.undo_btn = QPushButton("Undo Last Edit  (Ctrl+Z)")
        edit_layout.addWidget(self.undo_btn)

        # Reset buttons
        self.reset_current_btn = QPushButton("Reset Current Formant")
        self.reset_all_btn = QPushButton("Reset All Edits")
        edit_layout.addWidget(self.reset_current_btn)
        edit_layout.addWidget(self.reset_all_btn)

        layout.addWidget(edit_group)

        # --- TextGrid Tiers ---
        self._tier_group = QGroupBox("TextGrid Tiers")
        self._tier_group_layout = QVBoxLayout(self._tier_group)
        self._tier_checkboxes = []  # list of QCheckBox
        self._tier_group.setVisible(False)  # hidden until TextGrid loaded
        layout.addWidget(self._tier_group)

        # --- Boundary Snap ---
        snap_group = QGroupBox("Boundary Snap")
        snap_layout = QVBoxLayout(snap_group)

        self.snap_enabled_cb = QCheckBox("Snap to nearest boundary")
        self.snap_enabled_cb.setChecked(False)
        snap_layout.addWidget(self.snap_enabled_cb)

        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Tolerance (s):"))
        self.snap_tolerance_spin = QDoubleSpinBox()
        self.snap_tolerance_spin.setRange(0.001, 0.200)
        self.snap_tolerance_spin.setValue(0.010)
        self.snap_tolerance_spin.setSingleStep(0.005)
        self.snap_tolerance_spin.setDecimals(3)
        tol_row.addWidget(self.snap_tolerance_spin)
        snap_layout.addLayout(tol_row)

        layout.addWidget(snap_group)

        layout.addStretch()

    def _make_slider(self, label_text, min_val, max_val, default, parent_layout):
        lbl = QLabel(f"{label_text}: {default}")
        parent_layout.addWidget(lbl)
        slider = _JumpSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(default)
        slider.setPageStep(1)
        slider.valueChanged.connect(lambda v, l=lbl, t=label_text: l.setText(f"{t}: {v}"))
        parent_layout.addWidget(slider)
        return slider

    def populate_tier_checkboxes(self, tier_names, hidden_set):
        """Populate tier visibility checkboxes from tier names."""
        # Clear old checkboxes
        for cb in self._tier_checkboxes:
            self._tier_group_layout.removeWidget(cb)
            cb.deleteLater()
        self._tier_checkboxes = []

        if not tier_names:
            self._tier_group.setVisible(False)
            return

        for i, name in enumerate(tier_names):
            cb = QCheckBox(name)
            cb.setChecked(i not in hidden_set)
            self._tier_checkboxes.append(cb)
            self._tier_group_layout.addWidget(cb)
        self._tier_group.setVisible(True)

    def update_active_formant_display(self, formant_idx):
        """Update the active formant label (0-indexed input)."""
        fn = formant_idx + 1
        color = FORMANT_COLORS.get(fn, "#ffffff")
        self.active_formant_label.setText(f"Active: {FORMANT_LABELS[fn]}")
        self.active_formant_label.setStyleSheet(
            f"font-weight: bold; font-size: 14px; color: {color};"
        )


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class _TabPlayFilter(QObject):
    """Application event filter: intercepts Tab for audio playback
    and F4 for formant selection (F4 is otherwise consumed by combo boxes)."""

    def __init__(self, main_window):
        super().__init__(main_window)
        self._mw = main_window

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.KeyPress or not self._mw.isActiveWindow():
            return False
        key = event.key()
        if key == Qt.Key.Key_Tab:
            self._mw._play_selection()
            return True
        # F4 is a Windows combo-box shortcut; intercept it so our
        # keyPressEvent can route it to formant selection in edit mode.
        if key == Qt.Key.Key_F4 and self._mw.canvas.edit_mode:
            self._mw.keyPressEvent(event)
            return True
        return False


# ---------------------------------------------------------------------------
# Create TextGrid dialog
# ---------------------------------------------------------------------------

_TIER_TYPE_DISPLAY = {"Interval Tier": "IntervalTier", "Point Tier": "TextTier"}
_TIER_TYPE_LABELS = list(_TIER_TYPE_DISPLAY.keys())

_DIALOG_FIELD_STYLE = """
    QLineEdit, QComboBox {
        background-color: #ffffff; color: #000000;
    }
    QLineEdit:disabled, QComboBox:disabled {
        background-color: #3a3a4a; color: #666666;
    }
    QComboBox QAbstractItemView {
        background-color: #ffffff; color: #000000;
        selection-background-color: #d0d0d0; selection-color: #000000;
    }
    QLabel:disabled {
        color: #555555;
    }
    QCheckBox, QRadioButton {
        color: #cccccc;
        spacing: 6px;
    }
    QCheckBox::indicator, QRadioButton::indicator {
        width: 16px; height: 16px;
        border: 2px solid #8899aa;
        background-color: #2a2a3a;
    }
    QCheckBox::indicator { border-radius: 3px; }
    QRadioButton::indicator { border-radius: 9px; }
    QCheckBox::indicator:checked, QRadioButton::indicator:checked {
        background-color: #6699cc;
        border-color: #88bbee;
    }
    QListWidget {
        background-color: #252535; color: #cccccc;
        border: 1px solid #556677;
    }
    QListWidget::item { padding: 4px; }
    QListWidget::item:selected {
        background-color: #3a4a5a;
    }
    QListWidget::indicator, QTableView::indicator {
        width: 16px; height: 16px;
        border: 2px solid #8899aa;
        border-radius: 3px;
        background-color: #2a2a3a;
    }
    QListWidget::indicator:checked, QTableView::indicator:checked {
        background-color: #6699cc;
        border-color: #88bbee;
    }
"""


class CreateTextGridDialog(QDialog):
    """Dialog for creating a new TextGrid with user-defined tiers."""

    def __init__(self, duration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create TextGrid")
        self.setMinimumWidth(400)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())
        self._duration = duration
        self._tier_rows = []

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"No TextGrid found. Create one for this file?\n"
                                f"Duration: {duration:.3f} s"))

        # Tier list area
        self._tier_layout = QVBoxLayout()
        layout.addLayout(self._tier_layout)

        # Add initial default tier
        self._add_tier_row("phones", "Interval Tier")

        # Add Tier button
        add_btn = QPushButton("+ Add Tier")
        add_btn.clicked.connect(lambda: self._add_tier_row())
        layout.addWidget(add_btn)

        # OK/Cancel
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_tier_row(self, name="", tier_class="Interval Tier"):
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)

        name_edit = QLineEdit(name)
        name_edit.setPlaceholderText("Tier name")
        type_combo = QComboBox()
        type_combo.addItems(_TIER_TYPE_LABELS)
        type_combo.setCurrentText(tier_class)
        remove_btn = QPushButton("Remove")

        row_layout.addWidget(name_edit, 1)
        row_layout.addWidget(type_combo)
        row_layout.addWidget(remove_btn)

        self._tier_layout.addWidget(row_widget)
        row_data = {"widget": row_widget, "name": name_edit, "type": type_combo}
        self._tier_rows.append(row_data)

        remove_btn.clicked.connect(lambda: self._remove_tier_row(row_data))
        self._update_remove_buttons()

    def _remove_tier_row(self, row_data):
        if len(self._tier_rows) <= 1:
            return
        self._tier_rows.remove(row_data)
        row_data["widget"].deleteLater()
        self._update_remove_buttons()

    def _update_remove_buttons(self):
        enabled = len(self._tier_rows) > 1
        for row in self._tier_rows:
            # Find the remove button (last widget in layout)
            layout = row["widget"].layout()
            btn = layout.itemAt(layout.count() - 1).widget()
            btn.setEnabled(enabled)

    def get_textgrid(self):
        """Build a TextGrid from the dialog's current state."""
        tiers = []
        for row in self._tier_rows:
            name = row["name"].text().strip() or f"tier{len(tiers) + 1}"
            tc = _TIER_TYPE_DISPLAY[row["type"].currentText()]
            tiers.append(_new_tier(name, tc, self._duration))
        return TextGrid(0, self._duration, tiers)


# ---------------------------------------------------------------------------
# Add Tier dialog
# ---------------------------------------------------------------------------

class TierPairDialog(QDialog):
    """Pick which tier holds the expected sounds and which holds the produced."""

    def __init__(self, tier_names, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check Annotation")
        self.setMinimumWidth(380)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Read one tier against another to check they agree and to "
            "summarise\nwhat the speaker actually produced."))

        form = QFormLayout()
        self._phoneme = QComboBox()
        self._phoneme.addItems(tier_names)
        self._allophone = QComboBox()
        self._allophone.addItems(tier_names)
        if len(tier_names) > 1:
            self._allophone.setCurrentIndex(1)
        form.addRow("Expected sounds:", self._phoneme)
        form.addRow("Produced sounds:", self._allophone)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def tier_names(self):
        return self._phoneme.currentText(), self._allophone.currentText()


class TemplateOptionsDialog(QDialog):
    """Choose how a template's contents are carried onto the current file.

    Alignment needs a tier of phone-like labels to work from; the others are
    carried along by the same time warp, so whatever relationships they have
    with the driving tier survive untouched.
    """

    SCALED = "scaled"
    ALIGNED = "aligned"
    TIERS_ONLY = "tiers"

    def __init__(self, template, template_name, duration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Use Template")
        self.setMinimumWidth(460)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())

        self._tier_names = phone_aligner.alignable_tiers(template)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"<b>{template_name}</b> contains labels as well as tiers.<br>"
            f"{len(template.tiers)} tiers, {template.xmax:.2f} s &rarr; "
            f"this file is {duration:.2f} s."))

        self._group = QButtonGroup(self)

        self._aligned_rb = QRadioButton(
            "Align labels to the acoustics (first pass)")
        self._scaled_rb = QRadioButton(
            "Scale labels to this file's length")
        self._tiers_rb = QRadioButton("Tiers only, no labels")
        for i, rb in enumerate((self._aligned_rb, self._scaled_rb, self._tiers_rb)):
            self._group.addButton(rb, i)
            layout.addWidget(rb)
            if rb is self._aligned_rb:
                row = QHBoxLayout()
                row.addSpacing(24)
                row.addWidget(QLabel("Phoneme tier:"))
                self._tier_combo = QComboBox()
                self._tier_combo.addItems(self._tier_names)
                row.addWidget(self._tier_combo, 1)
                layout.addLayout(row)
                self._hint = QLabel(
                    "Boundaries are placed from the acoustics, then every "
                    "other tier is moved with them. Always check the result.")
                self._hint.setStyleSheet("color: #666666; font-size: 11px;")
                layout.addWidget(self._hint)

        if self._tier_names:
            self._aligned_rb.setChecked(True)
        else:
            self._aligned_rb.setEnabled(False)
            self._tier_combo.setEnabled(False)
            self._hint.setText("    No tier of phone-like labels to align from.")
            self._scaled_rb.setChecked(True)
        self._aligned_rb.toggled.connect(self._sync)
        self._sync()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _sync(self):
        on = self._aligned_rb.isChecked() and bool(self._tier_names)
        self._tier_combo.setEnabled(on)

    def mode(self):
        return [self.ALIGNED, self.SCALED, self.TIERS_ONLY][
            self._group.checkedId()]

    def tier_name(self):
        return self._tier_combo.currentText() if self._tier_names else None


class AddTierDialog(QDialog):
    """Dialog for adding a tier to an existing TextGrid."""

    def __init__(self, textgrid, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Tier")
        self.setMinimumWidth(350)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())
        self._tg = textgrid

        layout = QFormLayout(self)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Tier name")
        layout.addRow("Name:", self.name_edit)

        self.type_combo = QComboBox()
        self.type_combo.addItems(_TIER_TYPE_LABELS)
        layout.addRow("Type:", self.type_combo)

        self.position_combo = QComboBox()
        for i, tier in enumerate(textgrid.tiers):
            self.position_combo.addItem(f"Before \"{tier.name}\"", i)
        self.position_combo.addItem(
            f"After \"{textgrid.tiers[-1].name}\"" if textgrid.tiers
            else "At position 0",
            len(textgrid.tiers)
        )
        # Default to after last tier
        self.position_combo.setCurrentIndex(self.position_combo.count() - 1)
        layout.addRow("Position:", self.position_combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def get_tier(self):
        """Build a new Tier from the dialog's current state."""
        name = self.name_edit.text().strip() or "new_tier"
        tc = _TIER_TYPE_DISPLAY[self.type_combo.currentText()]
        xmin = self._tg.xmin
        xmax = self._tg.xmax
        if tc == "IntervalTier":
            return Tier(name, tc, xmin, xmax,
                        intervals=[Interval(xmin, xmax, "")])
        return Tier(name, tc, xmin, xmax, points=[])

    def get_position(self):
        return self.position_combo.currentData()


# ---------------------------------------------------------------------------
# Build CSV Wizard
# ---------------------------------------------------------------------------


class _PathsPage(QWizardPage):
    """Page 1: Select audio, TextGrid, and formants directories."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Select Directories")
        self.setSubTitle(
            "Choose the directories containing your audio files, "
            "TextGrids, and (optionally) formant files."
        )

        layout = QFormLayout(self)
        layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        # Audio directory
        audio_row = QHBoxLayout()
        self._audio_edit = QLineEdit()
        self._audio_edit.setPlaceholderText("Path to audio files...")
        self._audio_edit.setReadOnly(True)
        audio_btn = QPushButton("Browse...")
        audio_btn.clicked.connect(self._browse_audio)
        audio_row.addWidget(self._audio_edit, 1)
        audio_row.addWidget(audio_btn)
        layout.addRow("Audio directory:", audio_row)

        # TextGrid separate?
        self._tg_separate_cb = QCheckBox("TextGrids in a different directory")
        layout.addRow("", self._tg_separate_cb)

        tg_row = QHBoxLayout()
        self._tg_edit = QLineEdit()
        self._tg_edit.setPlaceholderText("Path to TextGrid files...")
        self._tg_edit.setReadOnly(True)
        self._tg_btn = QPushButton("Browse...")
        self._tg_btn.clicked.connect(self._browse_tg)
        tg_row.addWidget(self._tg_edit, 1)
        tg_row.addWidget(self._tg_btn)
        self._tg_edit.setVisible(False)
        self._tg_btn.setVisible(False)
        layout.addRow("TextGrid directory:", tg_row)
        self._tg_label = layout.labelForField(tg_row)
        self._tg_label.setVisible(False)

        self._tg_separate_cb.toggled.connect(self._toggle_tg)

        # Formants separate?
        self._fmt_separate_cb = QCheckBox("Formants in a different directory")
        layout.addRow("", self._fmt_separate_cb)

        fmt_row = QHBoxLayout()
        self._fmt_edit = QLineEdit()
        self._fmt_edit.setPlaceholderText("Path to .formants files...")
        self._fmt_edit.setReadOnly(True)
        self._fmt_btn = QPushButton("Browse...")
        self._fmt_btn.clicked.connect(self._browse_fmt)
        fmt_row.addWidget(self._fmt_edit, 1)
        fmt_row.addWidget(self._fmt_btn)
        self._fmt_edit.setVisible(False)
        self._fmt_btn.setVisible(False)
        layout.addRow("Formants directory:", fmt_row)
        self._fmt_label = layout.labelForField(fmt_row)
        self._fmt_label.setVisible(False)

        self._fmt_separate_cb.toggled.connect(self._toggle_fmt)

        # Non-speech labels, read from and saved to the TextGrid folder's
        # corpus profile, which Label Check shares.
        self._non_speech_edit = QLineEdit(
            corpus_profile.format_labels(corpus_profile.DEFAULT_NON_SPEECH))
        self._non_speech_edit.setPlaceholderText(
            "comma-separated \u2014 e.g.  -, <p:>, <noise>")
        layout.addRow("Non-speech labels:", self._non_speech_edit)
        ns_note = QLabel(
            "Separate labels with commas. On every tier, intervals labelled "
            "with any of these are left out of the CSV. To measure something "
            "such as pause length, keep its label off this list. Read from "
            "the corpus profile, which Label Check shares.")
        ns_note.setWordWrap(True)
        ns_note.setStyleSheet("color: #999; font-style: italic;")
        layout.addRow("", ns_note)
        self._save_ns_cb = QCheckBox("Save these labels to the corpus profile")
        self._save_ns_cb.setToolTip(
            "Unticked, a change here applies to this build only.")
        layout.addRow("", self._save_ns_cb)
        self._profile = None   # the profile read from the TextGrid folder
        self._profile_dir = None

        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())

    def _textgrid_dir(self):
        """The TextGrid folder as currently chosen, or ""."""
        if self._tg_separate_cb.isChecked():
            return self._tg_edit.text().strip()
        return self._audio_edit.text().strip()

    def _load_profile(self):
        """Show the non-speech labels saved with the chosen TextGrid folder.

        Read once per folder, so a choice the user has typed is not undone
        by browsing again.  A broken profile is reported and the field is
        left as it was.
        """
        folder = self._textgrid_dir()
        if not folder or folder == self._profile_dir \
                or not os.path.isdir(folder):
            return
        self._profile_dir = folder
        try:
            self._profile = CorpusProfile.for_folder(folder)
        except ProfileError as e:
            self._profile = None
            QMessageBox.warning(
                self, "Corpus Profile Unreadable",
                f"{e}\n\nThe non-speech labels shown are the defaults, not "
                "this corpus's. Building will replace the file with them.")
            return
        self._non_speech_edit.setText(
            corpus_profile.format_labels(self._profile.non_speech_labels))

    def _save_profile(self, folder, labels):
        """Keep *labels* with the corpus in *folder*, when they changed.

        Only the non-speech labels are touched; the rest of the profile
        (Label Check's settings) is written back as it was read.  An
        unreadable profile is replaced, as the warning on reading it said.
        """
        if folder == self._profile_dir:
            base = self._profile
        else:
            try:
                base = CorpusProfile.for_folder(folder)
            except ProfileError:
                base = None
        if base is not None and base.non_speech_labels == labels:
            return
        updated = dataclasses.replace(base or CorpusProfile(),
                                      non_speech_labels=labels)
        try:
            updated.save_to_folder(folder)
        except OSError as e:
            QMessageBox.warning(
                self, "Cannot Save Corpus Profile",
                f"The build will use these labels, but they could not be "
                f"saved with the corpus:\n{e}")
            return
        self._profile = updated
        self._profile_dir = folder

    # --- Browsing ---
    def _browse_audio(self):
        d = QFileDialog.getExistingDirectory(self, "Select Audio Directory")
        if d:
            self._audio_edit.setText(d)
            self.completeChanged.emit()
            self._load_profile()

    def _browse_tg(self):
        d = QFileDialog.getExistingDirectory(self, "Select TextGrid Directory")
        if d:
            self._tg_edit.setText(d)
            self._load_profile()

    def _browse_fmt(self):
        d = QFileDialog.getExistingDirectory(self, "Select Formants Directory")
        if d:
            self._fmt_edit.setText(d)

    def _toggle_tg(self, checked):
        self._tg_edit.setVisible(checked)
        self._tg_btn.setVisible(checked)
        self._tg_label.setVisible(checked)
        self._load_profile()

    def _toggle_fmt(self, checked):
        self._fmt_edit.setVisible(checked)
        self._fmt_btn.setVisible(checked)
        self._fmt_label.setVisible(checked)

    def isComplete(self):
        return bool(self._audio_edit.text().strip())

    def validatePage(self):
        audio_dir = self._audio_edit.text().strip()
        if not os.path.isdir(audio_dir):
            QMessageBox.warning(self, "Error", "Audio directory does not exist.")
            return False

        tg_dir = (self._tg_edit.text().strip()
                  if self._tg_separate_cb.isChecked() else audio_dir)
        if not os.path.isdir(tg_dir):
            QMessageBox.warning(self, "Error", "TextGrid directory does not exist.")
            return False

        # Check for at least one TextGrid
        has_tg = any(f.lower().endswith(".textgrid")
                     for f in os.listdir(tg_dir))
        if not has_tg:
            QMessageBox.warning(
                self, "Error",
                f"No .TextGrid files found in:\n{tg_dir}")
            return False

        fmt_dir = (self._fmt_edit.text().strip()
                   if self._fmt_separate_cb.isChecked() else audio_dir)

        labels = corpus_profile.parse_labels(self._non_speech_edit.text())
        if self._save_ns_cb.isChecked():
            self._save_profile(tg_dir, labels)

        # Store on wizard
        wiz = self.wizard()
        wiz.audio_dir = audio_dir
        wiz.textgrid_dir = tg_dir
        wiz.formants_dir = fmt_dir
        wiz.non_speech_labels = labels
        return True


class _TierSelectionPage(QWizardPage):
    """Page 2: Choose the primary tier and which tiers to include."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Primary Tier & Columns")
        self.setSubTitle("Pick the tier that defines a CSV row, then "
                         "include the tiers you want as columns.")
        layout = QVBoxLayout(self)

        prim_row = QHBoxLayout()
        prim_row.addWidget(QLabel("Primary tier:"))
        self._primary_combo = QComboBox()
        prim_row.addWidget(self._primary_combo, 1)
        layout.addLayout(prim_row)

        hint = QLabel(
            "The primary tier defines the rows — one row per labelled "
            "segment (interval tier) or per point (point tier). Typically "
            "this is your phoneme/phonetic segment tier or a target-point "
            "tier. Every included tier below adds a column matched to each "
            "row by time: the segment containing it, the sub-segments "
            "inside it (joined with ';'), or the points within it.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(hint)

        layout.addWidget(QLabel("Include tiers (uncheck to exclude):"))
        self._list = QListWidget()
        layout.addWidget(self._list)

        self._rows_label = QLabel()
        self._rows_label.setWordWrap(True)
        self._rows_label.setStyleSheet("font-weight: bold; color: #2a6fb0;")
        layout.addWidget(self._rows_label)

        self._example_label = QLabel()
        self._example_label.setWordWrap(True)
        layout.addWidget(self._example_label)

        self._primary_combo.currentIndexChanged.connect(
            self._on_primary_changed)
        self._list.itemChanged.connect(lambda _i: self._update_rows_label())

    def initializePage(self):
        self._list.clear()
        self._primary_combo.blockSignals(True)
        self._primary_combo.clear()
        wiz = self.wizard()
        tg_dir = wiz.textgrid_dir

        files = [os.path.join(tg_dir, f) for f in sorted(os.listdir(tg_dir))
                 if f.lower().endswith(".textgrid")]
        if not files:
            self._primary_combo.blockSignals(False)
            return

        # The tiers on offer come from one file, so check the rest agree
        # rather than discovering at build time that half the corpus was
        # skipped for want of the primary tier.
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            first, first_file, signature = None, None, None
            differing, unreadable = [], []
            for path in files:
                try:
                    tg = TextGrid.from_file(path)
                except Exception:
                    unreadable.append(os.path.basename(path))
                    continue
                sig = tuple((t.name, t.tier_class) for t in tg.tiers)
                if first is None:
                    first, first_file, signature = tg, os.path.basename(path), sig
                elif sig != signature:
                    differing.append(os.path.basename(path))
        finally:
            QApplication.restoreOverrideCursor()

        if first is None:
            self._example_label.setText(
                f"No readable TextGrid among {len(files)} files")
            self._primary_combo.blockSignals(False)
            return

        wiz.example_textgrid = first
        checked = len(files) - len(unreadable)
        summary = (f"Tiers from {first_file} — {checked} TextGrid"
                   f"{'s' if checked != 1 else ''} checked")
        if unreadable:
            summary += f", {len(unreadable)} unreadable"
        if differing:
            shown = ", ".join(differing[:3])
            if len(differing) > 3:
                shown += f" and {len(differing) - 3} more"
            noun = "file has" if len(differing) == 1 else "files have"
            summary += (f"\n⚠  {len(differing)} {noun} different tiers: "
                        f"{shown}. Skipped at build time.")
            self._example_label.setStyleSheet("color: #aa3300;")
        else:
            self._example_label.setStyleSheet("")
        self._example_label.setText(summary)

        # Tiers in TextGrid file order — reflects how the annotation was built
        default_primary = 0
        for idx, tier in enumerate(first.tiers):
            kind = "Interval" if tier.tier_class == "IntervalTier" else "Point"
            n = (len([iv for iv in tier.intervals
                      if not is_empty_label(iv.text, wiz.non_speech_labels)])
                 if tier.tier_class == "IntervalTier"
                 else len(tier.points))
            self._primary_combo.addItem(f"{tier.name}  [{kind}]", tier.name)
            item = QListWidgetItem(f"{tier.name}  [{kind}, {n} items]")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, tier.name)
            item.setData(Qt.ItemDataRole.UserRole + 1, tier.tier_class)
            self._list.addItem(item)
            # Default primary: the last interval tier (matches prior default)
            if tier.tier_class == "IntervalTier":
                default_primary = idx

        self._primary_combo.setCurrentIndex(default_primary)
        self._primary_combo.blockSignals(False)
        self._update_rows_label()

    def _on_primary_changed(self, _idx):
        # The primary tier must be included — re-check it if excluded
        name = self._primary_combo.currentData()
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == name:
                if item.checkState() != Qt.CheckState.Checked:
                    item.setCheckState(Qt.CheckState.Checked)
                break
        self._update_rows_label()

    def _update_rows_label(self):
        name = self._primary_combo.currentData()
        tc = None
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == name:
                tc = item.data(Qt.ItemDataRole.UserRole + 1)
                break
        if name is None:
            self._rows_label.setText("")
        elif tc == "TextTier":
            self._rows_label.setText(f"CSV rows: one per '{name}' point.")
        else:
            self._rows_label.setText(
                f"CSV rows: one per labelled '{name}' segment.")

    def validatePage(self):
        selected = self._get_selected_tiers()
        if not selected:
            QMessageBox.warning(self, "Error", "Include at least one tier.")
            return False
        wiz = self.wizard()
        wiz.primary_tier_name = self._primary_combo.currentData()
        wiz.selected_tier_info = selected  # list of (name, tier_class)
        # The primary must be among the included tiers
        if wiz.primary_tier_name not in [n for n, _ in selected]:
            QMessageBox.warning(
                self, "Error", "The primary tier must be included.")
            return False
        return True

    def _get_selected_tiers(self):
        result = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                name = item.data(Qt.ItemDataRole.UserRole)
                tc = item.data(Qt.ItemDataRole.UserRole + 1)
                result.append((name, tc))
        return result


class _DataOptionsPage(QWizardPage):
    """Page 3: Choose data extraction options."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Data Extraction Options")
        self.setSubTitle("Choose what data to extract for each segment.")

        # Content lives in a scroll area so that groups keep their natural
        # height instead of being compressed when many tiers are shown.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        outer.addWidget(scroll)
        container = QWidget()
        scroll.setWidget(container)
        layout = QVBoxLayout(container)

        # --- Segment context (flanking labels) ---
        ctx_group = QGroupBox("Segment context")
        ctx_layout = QVBoxLayout(ctx_group)
        self._prev_seg_cb = QCheckBox("Include preceding segment label")
        self._prev_seg_cb.setToolTip(
            "Adds a <tier>_prev column: the label of the segment immediately "
            "before each row on the tier chosen below.")
        self._next_seg_cb = QCheckBox("Include following segment label")
        self._next_seg_cb.setToolTip(
            "Adds a <tier>_next column: the label of the segment immediately "
            "after each row on the tier chosen below.")
        ctx_layout.addWidget(self._prev_seg_cb)
        ctx_layout.addWidget(self._next_seg_cb)

        ctx_form = QFormLayout()
        self._context_tier_combo = QComboBox()
        self._context_tier_combo.setToolTip(
            "Which tier the neighbouring labels are read from. A tier of "
            "what was expected gives the canonical context; a tier of what "
            "was produced gives what the speaker actually said either side. "
            "Sounds marked as not produced are stepped over.")
        ctx_form.addRow("Read context from:", self._context_tier_combo)
        ctx_layout.addLayout(ctx_form)

        def _sync_ctx():
            on = self._prev_seg_cb.isChecked() or self._next_seg_cb.isChecked()
            self._context_tier_combo.setEnabled(on)
        self._prev_seg_cb.toggled.connect(_sync_ctx)
        self._next_seg_cb.toggled.connect(_sync_ctx)
        _sync_ctx()

        layout.addWidget(ctx_group)

        # --- Formants ---
        self._fmt_cb = QCheckBox("Extract formant values (F1–F3)")
        layout.addWidget(self._fmt_cb)

        self._fmt_group = QGroupBox()
        fmt_layout = QVBoxLayout(self._fmt_group)

        # At points (checkbox, not radio)
        self._at_points_cb = QCheckBox("At points (from a point tier)")
        fmt_layout.addWidget(self._at_points_cb)

        pt_row = QHBoxLayout()
        self._pt_label = QLabel("Point tier:")
        pt_row.addWidget(self._pt_label)
        self._point_tier_combo = QComboBox()
        pt_row.addWidget(self._point_tier_combo, 1)
        fmt_layout.addLayout(pt_row)

        self._pt_time_cb = QCheckBox("Include point times in output")
        fmt_layout.addWidget(self._pt_time_cb)

        # For segments
        self._for_segments_cb = QCheckBox("For segments")
        self._for_segments_cb.setChecked(True)
        fmt_layout.addWidget(self._for_segments_cb)

        seg_row = QHBoxLayout()
        self._seg_label = QLabel("Segment tier:")
        seg_row.addWidget(self._seg_label)
        self._seg_tier_combo = QComboBox()
        seg_row.addWidget(self._seg_tier_combo, 1)
        fmt_layout.addLayout(seg_row)

        mode_row = QHBoxLayout()
        self._sampling_mode_label = QLabel("Sampling mode:")
        mode_row.addWidget(self._sampling_mode_label)
        self._sampling_mode_combo = QComboBox()
        self._sampling_mode_combo.addItems([
            "Percentage list", "Percentage step", "Time step (ms)",
        ])
        mode_row.addWidget(self._sampling_mode_combo, 1)
        fmt_layout.addLayout(mode_row)

        value_row = QHBoxLayout()
        self._sampling_value_label = QLabel("Percentage markers:")
        value_row.addWidget(self._sampling_value_label)
        self._sampling_value_edit = QLineEdit(
            "0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100")
        value_row.addWidget(self._sampling_value_edit, 1)
        fmt_layout.addLayout(value_row)

        layout.addWidget(self._fmt_group)
        self._fmt_group.setVisible(False)
        self._fmt_cb.toggled.connect(self._fmt_group.setVisible)
        self._at_points_cb.toggled.connect(self._update_fmt_ui)
        self._for_segments_cb.toggled.connect(self._update_fmt_ui)
        self._sampling_mode_combo.currentIndexChanged.connect(
            self._on_sampling_mode_changed)

        # --- Durations ---
        self._dur_cb = QCheckBox("Extract durations")
        layout.addWidget(self._dur_cb)

        self._dur_group = QGroupBox("Duration tiers")
        self._dur_layout = QGridLayout(self._dur_group)
        # Keep the two checkbox columns adjacent; stretch lives in a third
        # empty column so "+ start/end times" sits next to the tier name.
        self._dur_layout.setHorizontalSpacing(24)
        self._dur_layout.setColumnStretch(2, 1)
        self._dur_checks = []  # list of (dur_cb, bounds_cb, tier_name)
        layout.addWidget(self._dur_group)
        self._dur_group.setVisible(False)
        self._dur_cb.toggled.connect(self._dur_group.setVisible)

        # --- Reconcile expected against produced ---
        self._reconcile_cb = QCheckBox(
            "Reconcile phonemic and allophonic transcriptions")
        self._reconcile_cb.setToolTip(
            "Read the primary tier against a tier of what was actually "
            "produced. Adds an 'alignment' column saying whether each sound "
            "was a match, a substitution, an insertion or a deletion, and "
            "measures a sound that absorbed a neighbour over the whole span "
            "it was realised across.")
        layout.addWidget(self._reconcile_cb)

        self._reconcile_group = QGroupBox("Produced sounds")
        rec_form = QFormLayout(self._reconcile_group)
        self._reconcile_combo = QComboBox()
        rec_form.addRow("Allophone tier:", self._reconcile_combo)
        self._reconcile_note = QLabel(
            "The expected sounds come from the primary tier. Sounds that were "
            "not\nproduced are reported but carry no measurements.")
        self._reconcile_note.setStyleSheet("color: #666666; font-size: 11px;")
        rec_form.addRow(self._reconcile_note)
        layout.addWidget(self._reconcile_group)
        self._reconcile_group.setVisible(False)
        self._reconcile_cb.toggled.connect(self._reconcile_group.setVisible)

        # --- Spectral data: shared settings, then two sub-analyses ---
        self._spectral_data_cb = QCheckBox("Extract spectral data")
        self._spectral_data_cb.setToolTip(
            "Spectral analysis of one segment tier. Choose the tier and the "
            "shared analysis settings here, then tick the moments and/or the "
            "trajectory below — either can be used on its own.")
        layout.addWidget(self._spectral_data_cb)

        self._spectral_data_group = QGroupBox()
        data_layout = QVBoxLayout(self._spectral_data_group)

        stier_row = QHBoxLayout()
        stier_row.addWidget(QLabel("Segment tier:"))
        self._spectral_tier_combo = QComboBox()
        self._spectral_tier_combo.setToolTip(
            "The interval tier whose segments are measured — shared by both "
            "the moments and the trajectory.")
        stier_row.addWidget(self._spectral_tier_combo, 1)
        data_layout.addLayout(stier_row)

        est_row = QHBoxLayout()
        est_row.addWidget(QLabel("Estimator:"))
        self._spectral_est_combo = QComboBox()
        self._spectral_est_combo.addItems(["Single taper", "Multitaper"])
        self._spectral_est_combo.setToolTip(
            "<b>Multitaper</b> (default) averages several orthogonal DPSS "
            "tapers, cutting estimation variance on the short windows that "
            "short segments force on us, for a small loss of frequency "
            "resolution.<br><br>"
            "<b>Single taper</b> reproduces Praat exactly — use it to "
            "match legacy numbers.<br><br>"
            "Shared by both the moments and the trajectory.")
        est_row.addWidget(self._spectral_est_combo, 1)
        self._spectral_mtnw_label = QLabel("NW:")
        est_row.addWidget(self._spectral_mtnw_label)
        self._spectral_mtnw_spin = QDoubleSpinBox()
        self._spectral_mtnw_spin.setRange(2.0, 8.0)
        self._spectral_mtnw_spin.setSingleStep(0.5)
        self._spectral_mtnw_spin.setValue(DEFAULT_SPECTRAL_MT_NW)
        self._spectral_mtnw_spin.setToolTip(
            "Time-bandwidth product. Higher NW = more tapers usable and more "
            "variance reduction, but wider spectral smoothing.")
        est_row.addWidget(self._spectral_mtnw_spin)
        self._spectral_mtk_label = QLabel("Tapers:")
        est_row.addWidget(self._spectral_mtk_label)
        self._spectral_mtk_spin = QDoubleSpinBox()
        self._spectral_mtk_spin.setDecimals(0)
        self._spectral_mtk_spin.setRange(1, 15)
        self._spectral_mtk_spin.setSingleStep(1)
        self._spectral_mtk_spin.setValue(DEFAULT_SPECTRAL_MT_K)
        self._spectral_mtk_spin.setToolTip(
            "Number of DPSS tapers averaged (typically ≤ 2·NW−1).")
        est_row.addWidget(self._spectral_mtk_spin)
        self._spectral_wshape_label = QLabel("Window type:")
        est_row.addWidget(self._spectral_wshape_label)
        self._spectral_window_combo = QComboBox()
        self._spectral_window_combo.addItems(list(SPECTRAL_WINDOW_SHAPES))
        self._spectral_window_combo.setToolTip(
            "Taper shape for the single-taper estimator. Ignored when "
            "multitaper is selected, which uses DPSS tapers.")
        est_row.addWidget(self._spectral_window_combo)
        est_row.addStretch()
        data_layout.addLayout(est_row)
        self._spectral_est_combo.setCurrentIndex(
            1 if DEFAULT_SPECTRAL_ESTIMATOR == "multitaper" else 0)

        hp_row = QHBoxLayout()
        self._spectral_hp_cb = QCheckBox("High-pass filter (Hz):")
        self._spectral_hp_cb.setToolTip(
            "Removes low-frequency voicing energy that pulls the centre of "
            "gravity down. Recommended (~300 Hz) for voiced or noisy "
            "fricatives. Applied once per file, shared by both analyses.")
        # On by default — high-passing before spectral moments is standard
        # practice; unfiltered voicing makes COG unreliable.
        self._spectral_hp_cb.setChecked(True)
        hp_row.addWidget(self._spectral_hp_cb)
        self._spectral_hp_spin = QDoubleSpinBox()
        self._spectral_hp_spin.setRange(50.0, 2000.0)
        self._spectral_hp_spin.setSingleStep(50.0)
        self._spectral_hp_spin.setValue(300.0)
        hp_row.addWidget(self._spectral_hp_spin)
        hp_row.addStretch()
        data_layout.addLayout(hp_row)
        self._spectral_hp_cb.toggled.connect(self._spectral_hp_spin.setEnabled)

        pe_row = QHBoxLayout()
        self._spectral_pe_cb = QCheckBox("Pre-emphasis from (Hz):")
        self._spectral_pe_cb.setToolTip(
            "Tilts the spectrum up 6 dB/octave above this corner, so a weak "
            "high band is not swamped by the low one. Off by default; turn "
            "it on to match a pipeline that uses it. The corner converts to "
            "a coefficient α = exp(−2π·f/fs) per file — written to the "
            "pre_emphasis_alpha column — so e.g. α 0.98 at 44.1 kHz is a "
            "142 Hz corner. Applied to the waveform before any window, "
            "shared by both analyses.")
        self._spectral_pe_cb.setChecked(False)
        pe_row.addWidget(self._spectral_pe_cb)
        self._spectral_pe_spin = QDoubleSpinBox()
        self._spectral_pe_spin.setRange(1.0, 5000.0)
        self._spectral_pe_spin.setDecimals(1)
        self._spectral_pe_spin.setSingleStep(10.0)
        self._spectral_pe_spin.setValue(50.0)
        self._spectral_pe_spin.setEnabled(False)
        pe_row.addWidget(self._spectral_pe_spin)
        self._spectral_pe_alpha = QLabel()
        self._spectral_pe_alpha.setStyleSheet(
            "color: #888888; font-size: 11px;")
        pe_row.addWidget(self._spectral_pe_alpha)
        pe_row.addStretch()
        data_layout.addLayout(pe_row)
        self._spectral_pe_cb.toggled.connect(self._spectral_pe_spin.setEnabled)
        self._spectral_pe_spin.valueChanged.connect(
            self._update_spectral_pe_alpha)
        self._update_spectral_pe_alpha()

        # The band the moments are taken over. Distinct from the filter above:
        # a filter attenuates, a band decides which frequencies enter the sum
        # at all. Left unstated the ceiling is the file's Nyquist, so a 16 kHz
        # recording is not comparable with a 44.1 kHz one.
        band_row = QHBoxLayout()
        band_row.addWidget(QLabel("Analysis band (Hz):"))
        self._band_lo_spin = QDoubleSpinBox()
        self._band_lo_spin.setRange(0.0, 20000.0)
        self._band_lo_spin.setSingleStep(100.0)
        self._band_lo_spin.setValue(DEFAULT_BAND_LOW_HZ)
        self._band_hi_spin = QDoubleSpinBox()
        self._band_hi_spin.setRange(1000.0, 48000.0)
        self._band_hi_spin.setSingleStep(1000.0)
        self._band_hi_spin.setValue(DEFAULT_BAND_HIGH_HZ)
        for w in (self._band_lo_spin, QLabel("to"), self._band_hi_spin):
            band_row.addWidget(w)
        band_row.addStretch()
        band_tip = ("The frequencies the moments are computed over. Fixing it "
                    "keeps recordings of different sample rates comparable, "
                    "and it is recorded alongside the results.")
        self._band_lo_spin.setToolTip(band_tip)
        self._band_hi_spin.setToolTip(band_tip)
        data_layout.addLayout(band_row)

        # A blunter measure than a moment, and steadier for it: energy up
        # there over energy down here, which just indexes whether there is
        # frication rather than describing the spectrum's shape.
        # Each band carries its own edges. They need not meet: leaving a gap
        # between them sharpens the contrast, and a band need not start at
        # zero when the high-pass has already removed what is down there.
        ratio_tip = ("Reported in dB as power in the high band over power in "
                     "the low band. The two bands are independent — they may "
                     "leave a gap, and neither has to start at zero. The "
                     "high band is also the band the high-band level "
                     "(hblevel, hbrel) is measured in.")

        def _ratio_spin(value, ceiling=48000.0):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, ceiling)
            spin.setSingleStep(500.0)
            spin.setValue(value)
            spin.setToolTip(ratio_tip)
            return spin

        self._ratio_low_lo_spin = _ratio_spin(DEFAULT_RATIO_LOW_BAND[0])
        self._ratio_low_hi_spin = _ratio_spin(DEFAULT_RATIO_LOW_BAND[1])
        self._ratio_high_lo_spin = _ratio_spin(DEFAULT_RATIO_HIGH_BAND[0])
        self._ratio_high_hi_spin = _ratio_spin(DEFAULT_RATIO_HIGH_BAND[1])

        ratio_form = QFormLayout()
        for label, lo_spin, hi_spin in (
                ("Band ratio, low band (Hz):",
                 self._ratio_low_lo_spin, self._ratio_low_hi_spin),
                ("Band ratio, high band (Hz):",
                 self._ratio_high_lo_spin, self._ratio_high_hi_spin)):
            row = QHBoxLayout()
            row.addWidget(lo_spin)
            row.addWidget(QLabel("to"))
            row.addWidget(hi_spin)
            row.addStretch()
            ratio_form.addRow(label, row)
        data_layout.addLayout(ratio_form)

        # Sub-analysis 1 — moments at percentage markers
        self._spectral_cb = QCheckBox(
            "Spectral measures at markers (moments, band ratio, flatness, "
            "high-band level)")
        self._spectral_cb.setChecked(True)
        self._spectral_cb.setToolTip(
            "COG, SD, skewness, kurtosis, band ratio, spectral flatness and "
            "high-band level, measured at percentage markers through each "
            "segment — a few static snapshots.")
        data_layout.addWidget(self._spectral_cb)

        self._spectral_group = QGroupBox()
        spec_layout = QVBoxLayout(self._spectral_group)

        spec_note = QLabel(
            "Each window is centred on its marker and never crosses a "
            "segment edge. Proportional width scales with the segment; fixed "
            "width is used exactly or not at all. A marker too near an edge "
            "for a valid window is flagged too_short.")
        spec_note.setWordWrap(True)
        spec_note.setStyleSheet("color: #888888; font-size: 11px;")
        spec_layout.addWidget(spec_note)

        smk_row = QHBoxLayout()
        smk_row.addWidget(QLabel("Percentage markers:"))
        self._spectral_markers_edit = QLineEdit("20, 50, 80")
        smk_row.addWidget(self._spectral_markers_edit, 1)
        spec_layout.addLayout(smk_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Window:"))
        self._spectral_wmode_combo = QComboBox()
        self._spectral_wmode_combo.addItems(
            ["Proportional (% of segment)", "Fixed (ms)"])
        self._spectral_wmode_combo.setToolTip(
            "Proportional sizes each window to the segment (removes the "
            "confound between window width and segment duration). Fixed "
            "uses the same width everywhere: a marker too near an edge for "
            "the full width is too_short, never narrowed. At 20% or 80% a "
            "fixed window needs a segment 2.5× its width.")
        mode_row.addWidget(self._spectral_wmode_combo, 1)
        spec_layout.addLayout(mode_row)

        win_row = QHBoxLayout()
        self._spectral_wprop_label = QLabel("Width (% of segment):")
        win_row.addWidget(self._spectral_wprop_label)
        self._spectral_wprop_spin = QDoubleSpinBox()
        self._spectral_wprop_spin.setRange(5.0, 100.0)
        self._spectral_wprop_spin.setSingleStep(5.0)
        self._spectral_wprop_spin.setValue(DEFAULT_SPECTRAL_W_PROP * 100.0)
        win_row.addWidget(self._spectral_wprop_spin)
        self._spectral_window_label = QLabel("Window length (ms):")
        win_row.addWidget(self._spectral_window_label)
        self._spectral_window_spin = QDoubleSpinBox()
        self._spectral_window_spin.setRange(
            MIN_SPECTRAL_WINDOW_MS, MAX_SPECTRAL_WINDOW_MS)
        self._spectral_window_spin.setSingleStep(5.0)
        self._spectral_window_spin.setValue(DEFAULT_SPECTRAL_WINDOW_MS)
        win_row.addWidget(self._spectral_window_spin)
        win_row.addStretch()
        spec_layout.addLayout(win_row)

        # Window-size clamps (min floor / max ceiling), applied after the
        # proportional/fixed width is computed.
        clamp_row = QHBoxLayout()
        self._spectral_winmin_label = QLabel("Min window (ms):")
        clamp_row.addWidget(self._spectral_winmin_label)
        self._spectral_winmin_spin = QDoubleSpinBox()
        self._spectral_winmin_spin.setRange(1.0, 50.0)
        self._spectral_winmin_spin.setSingleStep(1.0)
        self._spectral_winmin_spin.setValue(MIN_SPECTRAL_WINDOW_MS)
        self._spectral_winmin_spin.setToolTip(
            "Smallest analysis window allowed. Frequency resolution is about "
            "1/window, so ~5 ms gives ~200 Hz — fine for COG/SD but marginal "
            "for skewness/kurtosis. A marker whose window cannot reach this "
            "floor while staying centred inside the segment is flagged "
            "too_short and left blank.")
        clamp_row.addWidget(self._spectral_winmin_spin)
        clamp_row.addSpacing(12)
        self._spectral_winmax_label = QLabel("Max window (ms):")
        clamp_row.addWidget(self._spectral_winmax_label)
        self._spectral_winmax_spin = QDoubleSpinBox()
        self._spectral_winmax_spin.setRange(5.0, 200.0)
        self._spectral_winmax_spin.setSingleStep(5.0)
        self._spectral_winmax_spin.setValue(PROP_SPECTRAL_WIN_MAX_MS)
        self._spectral_winmax_spin.setToolTip(
            "Largest analysis window allowed (proportional mode). Caps the "
            "window on long segments so each marker stays a local estimate "
            "rather than averaging a big chunk of the segment; a capped "
            "window is flagged clamped_max.")
        clamp_row.addWidget(self._spectral_winmax_spin)
        clamp_row.addStretch()
        spec_layout.addLayout(clamp_row)

        self._spectral_wmode_combo.currentIndexChanged.connect(
            self._update_spectral_wmode_ui)
        self._update_spectral_wmode_ui()

        data_layout.addWidget(self._spectral_group)
        self._spectral_cb.toggled.connect(self._spectral_group.setVisible)

        # Sub-analysis 2 — trajectory across the whole segment
        self._traj_cb = QCheckBox(
            "Spectral trajectory (DCT coefficients + track)")
        self._traj_cb.setToolTip(
            "Slides a narrow window across the whole segment to capture how "
            "the spectrum evolves, rather than a few static points. Adds, per "
            "moment, DCT coefficients (k0 = mean level, k1 = overall slope, "
            "k2 = curvature) and the time-normalised track for plotting.")
        data_layout.addWidget(self._traj_cb)

        self._traj_group = QGroupBox()
        traj_layout = QVBoxLayout(self._traj_group)

        traj_note = QLabel(
            "Uses its own narrow sliding windows, independent of the "
            "percentage markers above. Can be used on its own — the moments "
            "above are not required.")
        traj_note.setWordWrap(True)
        traj_note.setStyleSheet("color: #888888; font-size: 11px;")
        traj_layout.addWidget(traj_note)

        tm_row = QHBoxLayout()
        tm_row.addWidget(QLabel("Measures:"))
        self._traj_moment_cbs = []
        for name in SPECTRAL_TRACK_NAMES:
            cb = QCheckBox(name)
            cb.setChecked(name in DEFAULT_TRAJ_MOMENTS)
            tm_row.addWidget(cb)
            self._traj_moment_cbs.append((cb, name))
        tm_row.addStretch()
        traj_layout.addLayout(tm_row)

        tw_row = QHBoxLayout()
        tw_row.addWidget(QLabel("Window (ms):"))
        self._traj_win_spin = QDoubleSpinBox()
        self._traj_win_spin.setRange(2.0, 50.0)
        self._traj_win_spin.setSingleStep(1.0)
        self._traj_win_spin.setValue(DEFAULT_TRAJ_WIN_MS)
        self._traj_win_spin.setToolTip(
            "<b>Window (ms)</b> — width of each sliding frame.<br><br>"
            "<b>Smaller</b>: sharper in time, so fast events (a burst) stay "
            "crisp — but each frame sees fewer samples, so the moments get "
            "noisier and frequency resolution coarsens (~1/window: 6 ms "
            "≈ 170 Hz).<br>"
            "<b>Larger</b>: steadier, better-resolved moments — but smears "
            "the track in time and shortens it, because every frame must fit "
            "inside the segment (the track is inset by half a window at each "
            "edge). Too large and short segments produce no trajectory at "
            "all.<br><br>"
            "Default 6 ms. Use the multitaper estimator at these widths — it "
            "is what makes short frames usable.")
        tw_row.addWidget(self._traj_win_spin)
        tw_row.addWidget(QLabel("Hop (ms):"))
        self._traj_hop_spin = QDoubleSpinBox()
        self._traj_hop_spin.setRange(0.5, 25.0)
        self._traj_hop_spin.setSingleStep(0.5)
        self._traj_hop_spin.setValue(DEFAULT_TRAJ_HOP_MS)
        self._traj_hop_spin.setToolTip(
            "<b>Hop (ms)</b> — how far the window advances between frames.<br>"
            "<br>"
            "<b>Smaller</b>: more frames, so a denser, smoother raw track "
            "before normalising — costs processing time, and adjacent frames "
            "overlap heavily so they are not independent measurements.<br>"
            "<b>Larger</b>: fewer frames and a faster run, but the raw track "
            "is coarser and may miss brief events. Below three frames a "
            "segment gets no trajectory at all.<br><br>"
            "Default 1 ms. Does not change the number of output columns — "
            "that is fixed by Track points — only how finely the underlying "
            "track is sampled before resampling.")
        tw_row.addWidget(self._traj_hop_spin)
        tw_row.addStretch()
        traj_layout.addLayout(tw_row)

        tp_row = QHBoxLayout()
        tp_row.addWidget(QLabel("DCT coefficients:"))
        self._traj_dct_spin = QSpinBox()
        self._traj_dct_spin.setRange(1, 10)
        self._traj_dct_spin.setValue(DEFAULT_TRAJ_DCT_COEFFS)
        self._traj_dct_spin.setToolTip(
            "<b>DCT coefficients</b> — how many shape numbers to keep per "
            "moment, adding one column each (k0 upward).<br><br>"
            "Each describes the track's shape:<br>"
            "<b>k0</b> = overall level (the mean, scaled). A high COG k0 "
            "means a high-frequency segment throughout.<br>"
            "<b>k1</b> = overall slope. <i>Negative = rising</i>, positive = "
            "falling. The single most useful dynamic number.<br>"
            "<b>k2</b> = curvature — an arch (rise then fall) or a dip.<br>"
            "<b>k3+</b> = progressively finer wiggle, increasingly noise.<br>"
            "<br>"
            "<b>Fewer</b> (1–2): just level and direction; compact and "
            "robust.<br>"
            "<b>More</b> (5+): captures finer shape, but the high "
            "coefficients are mostly estimation noise on short segments.<br>"
            "<br>Default 4 (k0–k3). Cannot exceed Track points — extra "
            "coefficients would be blank.")
        tp_row.addWidget(self._traj_dct_spin)
        tp_row.addWidget(QLabel("Track points:"))
        self._traj_points_spin = QSpinBox()
        self._traj_points_spin.setRange(3, 50)
        self._traj_points_spin.setValue(DEFAULT_TRAJ_NORM_POINTS)
        self._traj_points_spin.setToolTip(
            "<b>Track points</b> — how many samples the track is resampled "
            "to, adding one column each (&lt;moment&gt;_t0, _t1 …).<br><br>"
            "Every segment is resampled to this same number of points over "
            "normalised time 0–1, which is what makes segments of different "
            "duration comparable.<br><br>"
            "<b>Fewer</b> (5–7): fewer columns, a coarser arc — fine for a "
            "simple rise/fall picture.<br>"
            "<b>More</b> (20+): a smoother plotted curve, but many more "
            "columns, and past the number of underlying frames it only "
            "interpolates — it invents smoothness rather than detail.<br>"
            "<br>Default 11. Only used when the track columns below are "
            "ticked.")
        tp_row.addWidget(self._traj_points_spin)
        tp_row.addStretch()
        traj_layout.addLayout(tp_row)

        self._traj_track_cb = QCheckBox(
            "Include time-normalised track columns (for plotting arcs)")
        self._traj_track_cb.setChecked(True)
        self._traj_track_cb.setToolTip(
            "<b>Track columns</b> — the trajectory's actual values over "
            "normalised time (&lt;moment&gt;_t0 … _t{N-1}).<br><br>"
            "<b>Ticked</b>: you get both the DCT coefficients and the raw "
            "shape. Needed to <i>plot the arc</i>, because a graphing tool "
            "cannot reconstruct a curve from DCT coefficients (that needs an "
            "inverse DCT). Also lets you average trajectories across tokens "
            "point by point.<br>"
            "<b>Unticked</b>: DCT coefficients only — far fewer columns, and "
            "enough for statistics, grouping and comparing shapes. You just "
            "cannot draw the curve itself.<br><br>"
            "The measurement is identical either way; this only controls "
            "whether the track is written out.")
        traj_layout.addWidget(self._traj_track_cb)
        self._traj_track_cb.toggled.connect(
            self._traj_points_spin.setEnabled)

        data_layout.addWidget(self._traj_group)
        self._traj_group.setVisible(False)
        self._traj_cb.toggled.connect(self._traj_group.setVisible)

        layout.addWidget(self._spectral_data_group)
        self._spectral_data_group.setVisible(False)
        self._spectral_data_cb.toggled.connect(
            self._spectral_data_group.setVisible)
        # Estimator controls live in the parent, so wire their enable state
        # once both they and the sub-groups exist.
        self._spectral_est_combo.currentIndexChanged.connect(
            self._update_spectral_est_ui)
        self._update_spectral_est_ui()

        layout.addStretch()
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())

    def initializePage(self):
        wiz = self.wizard()
        selected = wiz.selected_tier_info  # list of (name, tier_class)

        # Populate combos
        self._point_tier_combo.clear()
        self._seg_tier_combo.clear()
        self._reconcile_combo.clear()
        self._context_tier_combo.clear()

        # Clear duration checkboxes
        for dur_cb, bounds_cb, _ in self._dur_checks:
            self._dur_layout.removeWidget(dur_cb)
            self._dur_layout.removeWidget(bounds_cb)
            dur_cb.deleteLater()
            bounds_cb.deleteLater()
        self._dur_checks = []

        self._spectral_tier_combo.clear()
        grid_row = 0
        for name, tc in selected:
            if tc == "TextTier":
                self._point_tier_combo.addItem(name)
            else:
                self._seg_tier_combo.addItem(name)
                self._spectral_tier_combo.addItem(name)
                self._reconcile_combo.addItem(name)
                self._context_tier_combo.addItem(name)
                dur_cb = QCheckBox(name)
                dur_cb.setChecked(True)
                bounds_cb = QCheckBox("+ start/end times")
                bounds_cb.setChecked(False)
                dur_cb.toggled.connect(bounds_cb.setEnabled)
                self._dur_layout.addWidget(dur_cb, grid_row, 0)
                self._dur_layout.addWidget(bounds_cb, grid_row, 1)
                self._dur_checks.append((dur_cb, bounds_cb, name))
                grid_row += 1

        # Default both segment-tier combos to the PRIMARY tier — sampling
        # then matches the rows the user asked for. Falls back to the last
        # interval tier when the primary is a point tier.
        primary = getattr(wiz, "primary_tier_name", None)
        for combo in (self._seg_tier_combo, self._spectral_tier_combo):
            if combo.count() == 0:
                continue
            idx = combo.findText(primary) if primary else -1
            combo.setCurrentIndex(idx if idx >= 0 else combo.count() - 1)

        # Context has always come from the primary tier, so start there.
        idx = self._context_tier_combo.findText(primary) if primary else -1
        if idx >= 0:
            self._context_tier_combo.setCurrentIndex(idx)

        # The produced-sounds tier is read against the primary one, so it must
        # be a different tier; start on the first that is.
        for i in range(self._reconcile_combo.count()):
            if self._reconcile_combo.itemText(i) != primary:
                self._reconcile_combo.setCurrentIndex(i)
                break

        self._update_fmt_ui()

    def _update_fmt_ui(self):
        at_pts = self._at_points_cb.isChecked()
        for_seg = self._for_segments_cb.isChecked()

        # Enable/disable + visual feedback for dark theme
        for widget in (self._point_tier_combo, self._pt_label,
                       self._pt_time_cb):
            widget.setEnabled(at_pts)
            widget.setStyleSheet("" if at_pts else "color: #555555;")
        for widget in (self._seg_tier_combo, self._seg_label,
                       self._sampling_mode_combo, self._sampling_mode_label,
                       self._sampling_value_edit, self._sampling_value_label):
            widget.setEnabled(for_seg)
            widget.setStyleSheet("" if for_seg else "color: #555555;")

    def _on_sampling_mode_changed(self, _index):
        mode = self._sampling_mode_combo.currentText()
        if mode == "Percentage list":
            self._sampling_value_label.setText("Percentage markers:")
            self._sampling_value_edit.setPlaceholderText(
                "e.g. 0, 10, 20, ..., 100")
            self._sampling_value_edit.setText(
                "0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100")
        elif mode == "Percentage step":
            self._sampling_value_label.setText("Step size (%):")
            self._sampling_value_edit.setPlaceholderText("e.g. 5")
            self._sampling_value_edit.setText("10")
        elif mode == "Time step (ms)":
            self._sampling_value_label.setText("Step size (ms):")
            self._sampling_value_edit.setPlaceholderText("e.g. 5")
            self._sampling_value_edit.setText("5")

    def _update_spectral_est_ui(self):
        """Swap the multitaper NW/Tapers controls and the taper-shape combo.

        The window shape only applies to the single-taper estimator;
        multitaper uses DPSS tapers defined by NW and the taper count.
        """
        mt = self._spectral_est_combo.currentIndex() == 1
        for w in (self._spectral_mtnw_label, self._spectral_mtnw_spin,
                  self._spectral_mtk_label, self._spectral_mtk_spin):
            w.setVisible(mt)
        for w in (self._spectral_wshape_label, self._spectral_window_combo):
            w.setVisible(not mt)

    def _update_spectral_pe_alpha(self):
        """Show the coefficient the pre-emphasis corner gives at 44.1 kHz."""
        alpha = pre_emphasis_alpha(self._spectral_pe_spin.value(), 44100.0)
        self._spectral_pe_alpha.setText(f"α = {alpha:.4f} at 44.1 kHz")

    def _update_spectral_wmode_ui(self):
        """Show the proportional-% or the fixed-ms width control.

        The min floor and max ceiling only bite in proportional mode: a fixed
        window is the width the user typed or nothing.
        """
        proportional = self._spectral_wmode_combo.currentIndex() == 0
        self._spectral_wprop_label.setVisible(proportional)
        self._spectral_wprop_spin.setVisible(proportional)
        self._spectral_window_label.setVisible(not proportional)
        self._spectral_window_spin.setVisible(not proportional)
        for w in (self._spectral_winmin_label, self._spectral_winmin_spin,
                  self._spectral_winmax_label, self._spectral_winmax_spin):
            w.setVisible(proportional)

    def _confirm_whole_interval_spectra(self, primary, finer):
        """Warn that spectra will span the whole primary interval.

        Returns True to go on with the export, False to return to the page.
        *finer* is what ``_tiers_subdividing_primary`` gave back: (tier name,
        labels) pairs for the tiers that cut the primary tier into parts.
        """
        detail = "\n".join(
            "    {} \u2014 {}{}".format(
                name, ", ".join(labels[:6]),
                " ..." if len(labels) > 6 else "")
            for name, labels in finer)
        example = finer[0][1][0] if finer[0][1] else "part"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Spectral Segment Tier")
        box.setText("Spectral measurements will span the whole "
                    f"'{primary}' interval.")
        box.setInformativeText(
            f"The spectral segment tier is '{primary}' \u2014 the tier that "
            "defines a row \u2014 so each row gets one set of spectral "
            f"columns measured across all of '{primary}'.\n\n"
            "These tiers subdivide it, and are not being used:\n"
            f"{detail}\n\n"
            "Choose one of them as the spectral segment tier to measure each "
            f"part on its own (COG_{example}_20%, \u2026). Left as it is, the "
            "columns carry no region name (COG_20%) and every measurement "
            "mixes the parts together.\n\n"
            "Duration columns come from their own tick boxes and stay "
            "per-part either way, so the CSV can look right when it is not.")
        cont = box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        back = box.addButton("Go back", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(back)
        box.exec()
        return box.clickedButton() is cont

    def validatePage(self):
        wiz = self.wizard()

        wiz.extract_formants = self._fmt_cb.isChecked()
        wiz.extract_durations = self._dur_cb.isChecked()

        wiz.reconcile_allophone_tier = None
        if self._reconcile_cb.isChecked():
            allophone = self._reconcile_combo.currentText()
            if not allophone:
                QMessageBox.warning(
                    self, "Reconciliation",
                    "Choose the tier holding the sounds that were produced.")
                return False
            if allophone == wiz.primary_tier_name:
                QMessageBox.warning(
                    self, "Reconciliation",
                    "The expected and produced tiers must be different.\n\n"
                    f"The primary tier is '{wiz.primary_tier_name}', so pick "
                    "a different tier for what was produced.")
                return False
            wiz.reconcile_allophone_tier = allophone
        # Both spectral analyses hang off the shared parent
        spectral_on = self._spectral_data_cb.isChecked()
        wiz.extract_spectral = spectral_on and self._spectral_cb.isChecked()
        wiz.extract_trajectory = spectral_on and self._traj_cb.isChecked()
        wiz.include_prev_segment = self._prev_seg_cb.isChecked()
        wiz.include_next_segment = self._next_seg_cb.isChecked()
        wiz.context_tier_name = (self._context_tier_combo.currentText()
                                 or None)

        if spectral_on and not (wiz.extract_spectral
                                or wiz.extract_trajectory):
            QMessageBox.warning(
                self, "Error",
                "Spectral data is ticked but neither analysis is selected — "
                "choose spectral moments and/or the trajectory.")
            return False

        if not (wiz.extract_formants or wiz.extract_durations
                or wiz.extract_spectral or wiz.extract_trajectory
                or wiz.include_prev_segment or wiz.include_next_segment):
            QMessageBox.warning(
                self, "Error",
                "Select at least one thing to extract "
                "(formants, durations, spectral data, or segment "
                "context).")
            return False

        if wiz.extract_formants:
            at_pts = self._at_points_cb.isChecked()
            for_seg = self._for_segments_cb.isChecked()

            if not at_pts and not for_seg:
                QMessageBox.warning(
                    self, "Error",
                    "Select at least one formant extraction mode "
                    "(at points and/or for segments).")
                return False

            # Build formant_mode
            if at_pts and for_seg:
                wiz.formant_mode = "both"
            elif at_pts:
                wiz.formant_mode = "at_points"
            else:
                wiz.formant_mode = "for_segments"

            # Point tier
            if at_pts:
                wiz.point_tier_name = self._point_tier_combo.currentText()
                if not wiz.point_tier_name:
                    QMessageBox.warning(
                        self, "Error", "No point tier available.")
                    return False
                wiz.include_point_times = self._pt_time_cb.isChecked()
            else:
                wiz.point_tier_name = None
                wiz.include_point_times = False

            # Segment tier + sampling
            if for_seg:
                wiz.segment_tier_name = self._seg_tier_combo.currentText()
                if not wiz.segment_tier_name:
                    QMessageBox.warning(
                        self, "Error", "No segment tier available.")
                    return False

                mode_text = self._sampling_mode_combo.currentText()
                raw = self._sampling_value_edit.text().strip()

                if mode_text == "Percentage list":
                    wiz.sampling_mode = "pct_list"
                    wiz.time_step_ms = None
                    try:
                        pcts = [float(x.strip())
                                for x in raw.split(",") if x.strip()]
                        if not pcts:
                            raise ValueError("empty")
                        for p in pcts:
                            if p < 0 or p > 100:
                                raise ValueError(f"{p} out of range")
                        wiz.percentage_markers = pcts
                    except ValueError as e:
                        QMessageBox.warning(
                            self, "Error",
                            f"Invalid percentage markers: {e}\n"
                            "Enter comma-separated numbers 0\u2013100.")
                        return False

                elif mode_text == "Percentage step":
                    wiz.sampling_mode = "pct_step"
                    wiz.time_step_ms = None
                    try:
                        step = float(raw)
                        if step <= 0 or step > 100:
                            raise ValueError(
                                "step must be > 0 and \u2264 100")
                        pcts = []
                        v = 0.0
                        while v <= 100.0 + 1e-9:
                            pcts.append(round(v, 4))
                            v += step
                        if pcts[-1] < 100.0:
                            pcts.append(100.0)
                        wiz.percentage_markers = pcts
                    except ValueError as e:
                        QMessageBox.warning(
                            self, "Error",
                            f"Invalid percentage step: {e}\n"
                            "Enter a number > 0 and \u2264 100.")
                        return False

                elif mode_text == "Time step (ms)":
                    wiz.sampling_mode = "time_step"
                    wiz.percentage_markers = []
                    try:
                        step_ms = float(raw)
                        if step_ms <= 0:
                            raise ValueError(
                                "time step must be positive")
                        wiz.time_step_ms = step_ms
                    except ValueError as e:
                        QMessageBox.warning(
                            self, "Error",
                            f"Invalid time step: {e}\n"
                            "Enter a positive number (ms).")
                        return False
            else:
                wiz.segment_tier_name = None
                wiz.sampling_mode = "pct_list"
                wiz.percentage_markers = []
                wiz.time_step_ms = None
        else:
            wiz.formant_mode = None
            wiz.point_tier_name = None
            wiz.include_point_times = False
            wiz.segment_tier_name = None
            wiz.sampling_mode = "pct_list"
            wiz.percentage_markers = []
            wiz.time_step_ms = None

        if wiz.extract_durations:
            dur_names = [name for dur_cb, _, name in self._dur_checks
                         if dur_cb.isChecked()]
            if not dur_names:
                QMessageBox.warning(
                    self, "Error",
                    "Select at least one tier for duration extraction.")
                return False
            wiz.duration_tier_names = dur_names
            wiz.bounds_tier_names = [
                name for dur_cb, bounds_cb, name in self._dur_checks
                if dur_cb.isChecked() and bounds_cb.isChecked()]
        else:
            wiz.duration_tier_names = []
            wiz.bounds_tier_names = []

        if spectral_on:
            # Shared settings — used by whichever sub-analyses are on
            wiz.spectral_tier_name = self._spectral_tier_combo.currentText()
            if not wiz.spectral_tier_name:
                QMessageBox.warning(
                    self, "Error",
                    "No interval tier available for spectral analysis.")
                return False
            wiz.spectral_window_type = self._spectral_window_combo.currentText()
            wiz.spectral_estimator = (
                "multitaper" if self._spectral_est_combo.currentIndex() == 1
                else "single_taper")
            wiz.spectral_mt_nw = self._spectral_mtnw_spin.value()
            wiz.spectral_mt_k = int(self._spectral_mtk_spin.value())
            wiz.spectral_highpass_hz = (
                self._spectral_hp_spin.value()
                if self._spectral_hp_cb.isChecked() else 0.0)
            wiz.spectral_preemph_hz = (
                self._spectral_pe_spin.value()
                if self._spectral_pe_cb.isChecked() else 0.0)
            wiz.band_low_hz = self._band_lo_spin.value()
            wiz.band_high_hz = self._band_hi_spin.value()
            wiz.ratio_low_band = (self._ratio_low_lo_spin.value(),
                                  self._ratio_low_hi_spin.value())
            wiz.ratio_high_band = (self._ratio_high_lo_spin.value(),
                                   self._ratio_high_hi_spin.value())
            if wiz.band_high_hz <= wiz.band_low_hz:
                QMessageBox.warning(
                    self, "Analysis Band",
                    "The band's upper edge must be above its lower edge.")
                return False
            for name, (lo, hi) in (("low", wiz.ratio_low_band),
                                   ("high", wiz.ratio_high_band)):
                if hi <= lo:
                    QMessageBox.warning(
                        self, "Band Ratio",
                        f"The {name} band's upper edge must be above its "
                        "lower edge.")
                    return False

            # A spectral tier that IS the primary tier measures each row over
            # the whole primary interval: no split into parts, and no region
            # name on the columns. That is a legitimate choice, but it is also
            # the default, so it is easy to make by accident — warn when a
            # finer tier is sitting there that would have split the
            # measurements. Duration columns come from their own per-tier tick
            # boxes and stay per-part either way, which is what makes the
            # mistake so hard to spot in the finished CSV.
            if (wiz.spectral_tier_name == wiz.primary_tier_name
                    and (wiz.extract_spectral or wiz.extract_trajectory)):
                finer = _tiers_subdividing_primary(
                    wiz.textgrid_dir, wiz.primary_tier_name,
                    [n for n, tc in wiz.selected_tier_info
                     if tc == "IntervalTier"],
                    non_speech=wiz.non_speech_labels)
                if finer and not self._confirm_whole_interval_spectra(
                        wiz.primary_tier_name, finer):
                    return False
        else:
            wiz.spectral_tier_name = None
            wiz.spectral_window_type = "Hamming"
            wiz.spectral_estimator = DEFAULT_SPECTRAL_ESTIMATOR
            wiz.spectral_mt_nw = DEFAULT_SPECTRAL_MT_NW
            wiz.spectral_mt_k = DEFAULT_SPECTRAL_MT_K
            wiz.spectral_highpass_hz = 0.0
            wiz.spectral_preemph_hz = 0.0
            wiz.band_low_hz = DEFAULT_BAND_LOW_HZ
            wiz.band_high_hz = DEFAULT_BAND_HIGH_HZ
            wiz.ratio_low_band = DEFAULT_RATIO_LOW_BAND
            wiz.ratio_high_band = DEFAULT_RATIO_HIGH_BAND

        if wiz.extract_spectral:
            raw = self._spectral_markers_edit.text().strip()
            try:
                marks = [float(x.strip())
                         for x in raw.split(",") if x.strip()]
                if not marks:
                    raise ValueError("empty")
                for m in marks:
                    if m < 0 or m > 100:
                        raise ValueError(f"{m} out of range")
                wiz.spectral_markers = marks
            except ValueError as e:
                QMessageBox.warning(
                    self, "Error",
                    f"Invalid spectral markers: {e}\n"
                    "Enter comma-separated percentages 0–100.")
                return False
            wiz.spectral_window_mode = (
                "proportional" if self._spectral_wmode_combo.currentIndex() == 0
                else "fixed")
            wiz.spectral_w_prop = self._spectral_wprop_spin.value() / 100.0
            wiz.spectral_window_ms = self._spectral_window_spin.value()
            wiz.spectral_win_min_ms = self._spectral_winmin_spin.value()
            wiz.spectral_win_max_ms = self._spectral_winmax_spin.value()
            if wiz.spectral_win_max_ms < wiz.spectral_win_min_ms:
                QMessageBox.warning(
                    self, "Error",
                    "Max window must be at least the min window.")
                return False
        else:
            wiz.spectral_markers = []
            wiz.spectral_window_mode = DEFAULT_SPECTRAL_WINDOW_MODE
            wiz.spectral_w_prop = DEFAULT_SPECTRAL_W_PROP
            wiz.spectral_window_ms = DEFAULT_SPECTRAL_WINDOW_MS
            wiz.spectral_win_min_ms = MIN_SPECTRAL_WINDOW_MS
            wiz.spectral_win_max_ms = PROP_SPECTRAL_WIN_MAX_MS

        if wiz.extract_trajectory:
            wiz.traj_moments = [name for cb, name in self._traj_moment_cbs
                                if cb.isChecked()]
            if not wiz.traj_moments:
                QMessageBox.warning(
                    self, "Error",
                    "Select at least one moment for the trajectory.")
                return False
            wiz.traj_win_ms = self._traj_win_spin.value()
            wiz.traj_hop_ms = self._traj_hop_spin.value()
            wiz.traj_dct_coeffs = int(self._traj_dct_spin.value())
            wiz.traj_norm_points = int(self._traj_points_spin.value())
            wiz.traj_include_track = self._traj_track_cb.isChecked()
        else:
            wiz.traj_moments = list(DEFAULT_TRAJ_MOMENTS)
            wiz.traj_win_ms = DEFAULT_TRAJ_WIN_MS
            wiz.traj_hop_ms = DEFAULT_TRAJ_HOP_MS
            wiz.traj_dct_coeffs = DEFAULT_TRAJ_DCT_COEFFS
            wiz.traj_norm_points = DEFAULT_TRAJ_NORM_POINTS
            wiz.traj_include_track = True

        return True


class _DiphthongReviewDialog(QDialog):
    """Review diphthong classifications for confirmation."""

    def __init__(self, candidates, parent=None):
        """*candidates* is a dict {label_str: count_int}."""
        super().__init__(parent)
        self.setWindowTitle("Review Diphthongs")
        self.setMinimumSize(420, 380)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "The following labels were classified as diphthongs.\n"
            "Uncheck any that should NOT be treated as diphthongs:"))

        self._list = QListWidget()
        for label in sorted(candidates, key=lambda x: -candidates[x]):
            item = QListWidgetItem(f"{label}  ({candidates[label]}×)")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, label)
            self._list.addItem(item)
        layout.addWidget(self._list)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def confirmed(self):
        """Return set of labels the user confirmed as diphthongs."""
        result = set()
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                result.add(item.data(Qt.ItemDataRole.UserRole))
        return result


class _CheckablePopup(QWidget):
    """Frameless popup containing checkboxes. Auto-closes on outside click."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setStyleSheet(
            "_CheckablePopup { background: #2a2a3a; border: 1px solid #555; }")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(0)
        self._checkboxes = []

    def add_item(self, key, display_text):
        """Add a checkable item. Returns the QCheckBox."""
        cb = QCheckBox(display_text)
        cb.setChecked(True)
        cb.setProperty("item_key", key)
        cb.setStyleSheet("""
            QCheckBox {
                color: #cccccc; font-size: 13px; padding: 5px 8px;
            }
            QCheckBox:hover { background-color: #3a3a4a; }
            QCheckBox::indicator { width: 15px; height: 15px; }
            QCheckBox::indicator:checked {
                border: 2px solid #6699cc; border-radius: 3px;
                background-color: #4477aa;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #666; border-radius: 3px;
                background-color: transparent;
            }
        """ + _checked_tick_qss())
        self._layout.addWidget(cb)
        self._checkboxes.append(cb)
        return cb

    def set_items(self, items):
        """Replace every item with *items*, a list of (key, display) pairs."""
        for cb in self._checkboxes:
            self._layout.removeWidget(cb)
            cb.deleteLater()
        self._checkboxes = []
        return [self.add_item(key, display) for key, display in items]

    def checked_keys(self):
        return [cb.property("item_key") for cb in self._checkboxes
                if cb.isChecked()]

    def popup(self, pos, min_width=200):
        self.setMinimumWidth(min_width)
        self.adjustSize()
        self.move(pos)
        self.show()


class _MultiSelectDropdown(QWidget):
    """A button that opens a checkable dropdown. Shows selected count.

    Emits :attr:`changed` whenever the selection or the items change.

    Uses a custom ``_CheckablePopup`` (``Qt.WindowType.Popup``) which
    auto-closes on any click outside the popup — including clicking the
    button itself, clicking elsewhere in the wizard, or clicking another
    application window.
    """

    changed = pyqtSignal()

    def __init__(self, label, items, parent=None):
        """*items* is a list of (key, display_text) tuples."""
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._label = QLabel(label)
        self._label.setMinimumWidth(130)
        layout.addWidget(self._label)

        self._button = QPushButton("All selected  \u25BC")
        self._button.setMinimumWidth(250)
        self._button.setStyleSheet(
            "QPushButton { text-align: left; padding: 4px 8px; }")
        self._button.clicked.connect(self._toggle_popup)
        layout.addWidget(self._button, 1)

        self._popup = _CheckablePopup()
        for key, display in items:
            cb = self._popup.add_item(key, display)
            cb.toggled.connect(self._update_button_text)

        self._update_button_text()

    def _toggle_popup(self):
        if self._popup.isVisible():
            self._popup.hide()
            return
        pos = self._button.mapToGlobal(self._button.rect().bottomLeft())
        self._popup.popup(pos, self._button.width())

    def _update_button_text(self):
        checked = self.selected_keys()
        total = len(self._popup._checkboxes)
        if len(checked) == total:
            self._button.setText(f"All selected ({total})  \u25BC")
        elif len(checked) == 0:
            self._button.setText("None selected  \u25BC")
        else:
            self._button.setText(f"{len(checked)} of {total} selected  \u25BC")
        self.changed.emit()

    def set_items(self, items):
        """Repopulate the dropdown; everything starts selected, as on build."""
        for cb in self._popup.set_items(items):
            cb.toggled.connect(self._update_button_text)
        self._update_button_text()

    def selected_keys(self):
        return self._popup.checked_keys()

    def selection(self):
        """The selected keys, or None when every item is selected.

        None rather than the full list, so a saved "everything" still means
        everything once more items appear.
        """
        keys = self.selected_keys()
        return None if len(keys) == len(self._popup._checkboxes) else tuple(keys)

    def set_selection(self, keys):
        """Select exactly *keys*; None selects everything."""
        for cb in self._popup._checkboxes:
            cb.setChecked(keys is None or cb.property("item_key") in keys)


class _LabelRulesTable(QTableWidget):
    """One row per tier: what its labels are allowed to be.

    Each tier may carry any label (not checked), the symbols of a notation
    -- optionally only an inventory of them -- or exactly a list of labels
    of its own.  Rules for tiers this corpus does not have, as when a
    profile comes from another corpus, are kept and given back by
    :meth:`rules`, so saving does not lose them.  Emits :attr:`changed`
    whenever a rule is edited.
    """

    changed = pyqtSignal()

    KINDS = [
        ("Any label (not checked)", ""),
        ("IPA symbols", "ipa"),
        ("SAMPA symbols", "sampa"),
        ("X-SAMPA symbols", "xsampa"),
        ("Only these labels", corpus_profile.ONLY_LISTED),
    ]
    _HINTS = {
        "": "",
        corpus_profile.ONLY_LISTED:
            "comma-separated, case-sensitive \u2014 e.g.  T, T1, T2",
    }
    _SYMBOL_HINT = ("optional inventory \u2014 e.g.  p t k a e i o u  "
                    "(empty: any symbol)")

    def __init__(self, parent=None):
        super().__init__(0, 3, parent)
        self.setHorizontalHeaderLabels(["Tier", "Allowed labels",
                                        "Labels / inventory"])
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch)
        self.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.setMaximumHeight(170)
        self._tiers = []
        self._hidden = ()

    def set_tiers(self, tiers):
        """Show a row for each ``(name, tier_class)``, keeping their rules."""
        keep = self.rules()
        self._tiers = [name for name, _ in tiers]
        self.setRowCount(len(tiers))
        for row, (name, tier_class) in enumerate(tiers):
            kind_text = "points" if tier_class == "TextTier" else "intervals"
            item = QTableWidgetItem(f"{name}  ({kind_text})")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.setItem(row, 0, item)
            combo = QComboBox()
            for text, key in self.KINDS:
                combo.addItem(text, key)
            combo.currentIndexChanged.connect(
                lambda _i, r=row: self._kind_changed(r))
            self.setCellWidget(row, 1, combo)
            edit = QLineEdit()
            edit.textChanged.connect(self.changed.emit)
            self.setCellWidget(row, 2, edit)
            self._kind_changed(row)
        self.set_rules(keep)
        self.resizeColumnToContents(0)
        self.resizeColumnToContents(1)

    def set_rules(self, rules):
        """Show *rules*; tiers without one carry any label."""
        by_tier = {r.tier: r for r in rules}
        for row, name in enumerate(self._tiers):
            rule = by_tier.get(name)
            combo, edit = self.cellWidget(row, 1), self.cellWidget(row, 2)
            combo.setCurrentIndex(max(0, combo.findData(
                rule.kind if rule else "")))
            if rule is None:
                edit.clear()
            elif rule.kind == corpus_profile.ONLY_LISTED:
                edit.setText(corpus_profile.format_labels(rule.labels))
            else:
                edit.setText(" ".join(rule.labels))
        self._hidden = tuple(r for r in rules if r.tier not in self._tiers)

    def rules(self):
        """Every tier's rule, those for tiers not shown included."""
        shown = []
        for row, name in enumerate(self._tiers):
            kind = self.cellWidget(row, 1).currentData()
            if not kind:
                continue
            text = self.cellWidget(row, 2).text()
            labels = (corpus_profile.parse_labels(text)
                      if kind == corpus_profile.ONLY_LISTED
                      else corpus_profile.parse_inventory(text))
            shown.append(corpus_profile.LabelRule(name, kind, labels))
        return tuple(shown) + self._hidden

    def _kind_changed(self, row):
        kind = self.cellWidget(row, 1).currentData()
        edit = self.cellWidget(row, 2)
        edit.setEnabled(bool(kind))
        edit.setPlaceholderText(self._HINTS.get(kind, self._SYMBOL_HINT))
        self.changed.emit()


class _PlaceholderDelegate(QStyledItemDelegate):
    """Draws an empty cell's placeholder in grey italics.

    The placeholder is stored under :attr:`ROLE` and only painted, so a
    cell that is edited starts empty rather than holding the hint.
    """

    ROLE = Qt.ItemDataRole.UserRole + 1

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        hint = index.data(self.ROLE)
        if hint and not index.data(Qt.ItemDataRole.DisplayRole):
            option.text = hint
            option.font.setItalic(True)
            option.palette.setColor(option.palette.ColorRole.Text,
                                    QColor("#888888"))


class _IPAChartDialog(QDialog):
    """Floating IPA / SAMPA symbol reference panel.

    Lays out every symbol in the chart CSV as a button.  The official IPA
    chart comes first: vowels by height and backness, pulmonic consonants
    by place and manner, the consonants that fit no cell of that grid
    beneath it.  A cell holds every symbol the CSV classifies there -- the
    chart's five vowel heights fold the near-close and near-open vowels in
    with their neighbours -- so no symbol is left without a button.
    Diacritics and suprasegmentals have a tab of their own, as do the
    symbols beyond the official chart: common extensions, extIPA, and
    obsolete letters a corpus may still contain.

    Clicking a symbol copies it to the clipboard and types it into the
    label editor, replacing any selected text, exactly as a keystroke
    would.  A notation dropdown switches every button between IPA and
    SAMPA; symbols with no SAMPA form are disabled under SAMPA.
    """

    _VOWEL_HEIGHTS = ["high", "mid-high", "mid", "mid-low", "low"]
    _VOWEL_FRONTINGS = ["front", "centre", "back"]
    _VOWEL_ROUNDINGS = ["unrounded", "rounded"]

    _CONSONANT_MANNERS = [
        "plosive", "nasal", "trill", "tap", "fricative",
        "lateral-fricative", "approximant", "lateral-approximant",
        "affricate",
    ]
    _CONSONANT_PLACES = [
        "bilabial", "labiodental", "dental", "alveolar",
        "postalveolar", "retroflex", "alveolo-palatal", "palatal",
        "velar", "uvular", "pharyngeal", "glottal",
    ]
    _PLACE_ABBREV = {
        "bilabial": "Bilab", "labiodental": "Labdn", "dental": "Dent",
        "alveolar": "Alv", "postalveolar": "PAlv", "retroflex": "Retr",
        "alveolo-palatal": "AlvPl", "palatal": "Pal", "velar": "Vel",
        "uvular": "Uvu", "pharyngeal": "Phar", "glottal": "Glot",
    }
    _MANNER_LABELS = {
        "plosive": "Plosive", "nasal": "Nasal", "trill": "Trill",
        "tap": "Tap/Flap", "fricative": "Fricative",
        "lateral-fricative": "Lat. Fric.", "approximant": "Approximant",
        "lateral-approximant": "Lat. Approx.", "affricate": "Affricate",
    }
    _EXTENDED_SECTIONS = [
        ("extended", "Beyond the IPA chart, in common use"),
        ("extipa", "extIPA (disordered speech)"),
        ("obsolete", "Obsolete and non-standard"),
    ]
    _FLOW_COLUMNS = 12   # buttons per row in a symbol list
    _MARK_COLUMNS = 3    # diacritics per row

    _BTN_STYLE = """
        QPushButton {
            background: #2a2a3a; color: #ddd; border: 1px solid #444;
            border-radius: 3px; padding: 2px 4px; font-size: 14px;
            min-width: 30px; min-height: 22px;
        }
        QPushButton:hover { background: #3a3a5a; border-color: #6699cc; }
        QPushButton:pressed { background: #4a4a6a; }
        QPushButton:disabled { color: #555; border-color: #333; }
    """
    _HDR_STYLE = "color: #999; font-weight: bold; font-size: 12px;"
    _SECTION_STYLE = "font-weight: bold; font-size: 13px; color: #aaa;"

    def __init__(self, main_window):
        # Owned by the main window: it floats above FormantStudio, so a
        # click on the spectrogram does not bury it, yet other applications
        # can still come in front of both.
        super().__init__(main_window)
        self._main_window = main_window
        self.setWindowTitle("IPA Symbol Chart")
        self.setWindowFlags(Qt.WindowType.Window)
        self.setMinimumSize(700, 480)
        self.setStyleSheet(
            "QDialog { background: #1e1e2e; }"
            "QLabel { color: #cccccc; }"
            "QTabWidget::pane { border: 1px solid #444; background: #1e1e2e; }"
            "QTabBar::tab { background: #2a2a3a; color: #ccc; padding: 6px 14px;"
            "  border: 1px solid #444; border-bottom: none; border-radius: 4px 4px 0 0; }"
            "QTabBar::tab:selected { background: #1e1e2e; color: #fff; }"
            "QComboBox { background: #2a2a3a; color: #ddd; border: 1px solid #555;"
            "  padding: 3px 8px; min-width: 80px; }"
            "QComboBox QAbstractItemView { background: #2a2a3a; color: #ddd; }"
        )

        self._symbol_buttons = []

        chart = _load_ipa_chart(_IPA_CHART_PATH)
        # Rows share one props dict across notations; pair them back up.
        sampa_of = {id(p): s for s, p in chart["sampa"].items()}
        symbols = [(ipa, sampa_of.get(id(p), ""), p)
                   for ipa, p in chart["ipa"].items()]
        self._symbols = [s for s in symbols if not s[2]["status"]]
        self._extended = [s for s in symbols if s[2]["status"]]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Notation:"))
        self._notation_combo = QComboBox()
        self._notation_combo.addItems(["IPA", "SAMPA"])
        self._notation_combo.currentIndexChanged.connect(self._switch_notation)
        top.addWidget(self._notation_combo)
        top.addStretch()
        hint = QLabel("Click a symbol to copy / insert")
        hint.setStyleSheet("color: #777; font-style: italic;")
        top.addWidget(hint)
        layout.addLayout(top)

        tabs = QTabWidget()
        tabs.addTab(self._build_vowel_tab(), "Vowels")
        tabs.addTab(self._build_consonant_tab(), "Consonants")
        tabs.addTab(self._build_marks_tab(), "Diacritics")
        tabs.addTab(self._build_extended_tab(), "Extended")
        layout.addWidget(tabs)

    # ------------------------------------------------------------------
    # Vowel tab
    # ------------------------------------------------------------------
    def _build_vowel_tab(self):
        container, outer = self._tab_body()

        mono_label = QLabel("Monophthongs (click two vowels for a diphthong)")
        mono_label.setStyleSheet(self._SECTION_STYLE)
        outer.addWidget(mono_label)

        grid = QGridLayout()
        grid.setSpacing(2)
        grid.setContentsMargins(0, 0, 0, 0)

        # Two-level column headers: fronting on top, unrounded / rounded below
        for fi, fronting in enumerate(self._VOWEL_FRONTINGS):
            c = 1 + fi * 2
            lbl = QLabel(fronting.title())
            lbl.setStyleSheet(self._HDR_STYLE)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(lbl, 0, c, 1, 2)
            for si, sub in enumerate(["unrnd", "rnd"]):
                sl = QLabel(sub)
                sl.setStyleSheet("color: #777; font-size: 10px;")
                sl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(sl, 1, c + si)

        cells = {}
        for ipa, sampa, props in self._symbols:
            if (props["type"] == "vowel"
                    and props["subtype"] == "monophthong"
                    and props["length"] == "short"):
                key = (props["height"], props["fronting"], props["rounding"])
                cells.setdefault(key, []).append((ipa, sampa, props))

        for row, height in enumerate(self._VOWEL_HEIGHTS):
            lbl = QLabel(height.title())
            lbl.setStyleSheet(self._HDR_STYLE)
            lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(lbl, row + 2, 0)
            for fi, fronting in enumerate(self._VOWEL_FRONTINGS):
                for ri, rounding in enumerate(self._VOWEL_ROUNDINGS):
                    entries = cells.get((height, fronting, rounding))
                    if entries:
                        grid.addWidget(self._button_row([entries]),
                                       row + 2, 1 + fi * 2 + ri,
                                       alignment=Qt.AlignmentFlag.AlignCenter)

        outer.addLayout(grid)
        outer.addStretch()
        return self._scrolled(container)

    # ------------------------------------------------------------------
    # Consonant tab
    # ------------------------------------------------------------------
    def _build_consonant_tab(self):
        container, outer = self._tab_body()

        pul_label = QLabel("Pulmonic Consonants")
        pul_label.setStyleSheet(self._SECTION_STYLE)
        outer.addWidget(pul_label)

        grid = QGridLayout()
        grid.setSpacing(3)

        cells = {}   # (manner, place) -> {voicing: [(ipa, sampa)]}
        other = []   # (ipa, sampa, props) for symbols with no grid cell
        for ipa, sampa, props in self._symbols:
            if props["type"] != "consonant":
                continue
            manner, place = props["manner"], props["place"]
            if (manner in self._CONSONANT_MANNERS
                    and place in self._CONSONANT_PLACES):
                cell = cells.setdefault((manner, place), {})
                cell.setdefault(props["voicing"], []).append((ipa, sampa, props))
            else:
                other.append((ipa, sampa, props))

        for col, place in enumerate(self._CONSONANT_PLACES):
            lbl = QLabel(self._PLACE_ABBREV[place])
            lbl.setStyleSheet(self._HDR_STYLE + " font-size: 10px;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(lbl, 0, col + 1)

        for row, manner in enumerate(self._CONSONANT_MANNERS):
            lbl = QLabel(self._MANNER_LABELS[manner])
            lbl.setStyleSheet(self._HDR_STYLE)
            lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(lbl, row + 1, 0)
            for col, place in enumerate(self._CONSONANT_PLACES):
                cell = cells.get((manner, place), {})
                groups = [cell[v] for v in ("voiceless", "voiced") if v in cell]
                grid.addWidget(self._button_row(groups), row + 1, col + 1)

        outer.addLayout(grid)

        if other:
            outer.addSpacing(12)
            np_label = QLabel(
                "Other consonants (clicks, implosives, ejectives, "
                "co-articulated, epiglottal)")
            np_label.setStyleSheet(self._SECTION_STYLE)
            outer.addWidget(np_label)
            outer.addLayout(self._symbol_flow(other))

        outer.addStretch()
        return self._scrolled(container)

    # ------------------------------------------------------------------
    # Extended tab
    # ------------------------------------------------------------------
    def _build_extended_tab(self):
        container, outer = self._tab_body()
        for status, title in self._EXTENDED_SECTIONS:
            entries = [s for s in self._extended if s[2]["status"] == status]
            if not entries:
                continue
            lbl = QLabel(title)
            lbl.setStyleSheet(self._SECTION_STYLE)
            outer.addWidget(lbl)
            outer.addLayout(self._symbol_flow(entries))
            outer.addSpacing(14)
        outer.addStretch()
        return self._scrolled(container)

    # ------------------------------------------------------------------
    # Diacritics tab
    # ------------------------------------------------------------------
    def _build_marks_tab(self):
        container, outer = self._tab_body()
        for title, marks in (("Diacritics", _DIACRITICS),
                             ("Suprasegmentals", _SUPRASEGMENTALS)):
            lbl = QLabel(title)
            lbl.setStyleSheet(self._SECTION_STYLE)
            outer.addWidget(lbl)
            grid = QGridLayout()
            grid.setSpacing(3)
            for i, mark in enumerate(marks):
                r, c = divmod(i, self._MARK_COLUMNS)
                grid.addWidget(self._mark_cell(mark), r, c)
            outer.addLayout(grid)
            outer.addSpacing(14)
        outer.addStretch()
        return self._scrolled(container)

    def _mark_cell(self, mark):
        """A diacritic's button, shown on a dotted circle, with its name."""
        # Stress marks precede the syllable they mark; the rest follow.
        if mark.ipa in ("\u02C8", "\u02CC"):
            ipa_display = mark.ipa + "\u25CC"
        else:
            ipa_display = "\u25CC" + mark.ipa
        btn = self._make_btn(mark.ipa, mark.sampa, description=mark.description,
                             ipa_display=ipa_display)
        btn.setMinimumWidth(40)
        cell = QHBoxLayout()
        cell.setSpacing(4)
        cell.setContentsMargins(0, 0, 0, 0)
        cell.addWidget(btn)
        lbl = QLabel(mark.description)
        lbl.setStyleSheet("color: #888; font-size: 11px;")
        cell.addWidget(lbl)
        cell.addStretch()
        w = QWidget()
        w.setLayout(cell)
        return w

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _tab_body():
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(8, 8, 8, 8)
        return container, outer

    @staticmethod
    def _scrolled(container):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { border: none; background: #1e1e2e; }")
        scroll.setWidget(container)
        return scroll

    def _button_row(self, groups):
        """One chart cell: a run of buttons per group, dots between groups.

        *groups* is a list of ``[(ipa, sampa, props), ...]`` -- voiceless then
        voiced for a consonant cell, a single group for a vowel cell.
        """
        cell = QHBoxLayout()
        cell.setSpacing(1)
        cell.setContentsMargins(0, 0, 0, 0)
        for gi, group in enumerate(groups):
            if gi:
                dot = QLabel("\u00B7")
                dot.setStyleSheet("color: #555; font-size: 10px;")
                dot.setFixedWidth(6)
                cell.addWidget(dot)
            for entry in group:
                cell.addWidget(self._make_btn(*entry))
        if not groups:
            cell.addStretch()
        w = QWidget()
        w.setLayout(cell)
        return w

    def _symbol_flow(self, entries):
        """A wrapping grid of buttons for symbols outside the chart grids."""
        flow = QGridLayout()
        flow.setSpacing(4)
        entries = sorted(entries, key=lambda s: (
            s[2]["type"], s[2]["manner"], s[2]["place"], s[0]))
        for i, entry in enumerate(entries):
            r, c = divmod(i, self._FLOW_COLUMNS)
            flow.addWidget(self._make_btn(*entry), r, c)
        flow.setColumnStretch(self._FLOW_COLUMNS, 1)
        return flow

    @staticmethod
    def _describe(props):
        """What a symbol stands for, from its chart properties."""
        if props["type"] == "vowel":
            what = (f"{props['height']} {props['fronting']} "
                    f"{props['rounding']} vowel")
        else:
            what = f"{props['voicing']} {props['place']} {props['manner']}"
        return f"{what}\n{props['note']}" if props["note"] else what

    def _make_btn(self, ipa, sampa, props=None, *, description=None,
                  ipa_display=None):
        """Create a symbol button storing both notations.

        *ipa_display* is what the button shows under IPA when that differs
        from what it types -- a diacritic shown on a dotted circle.
        """
        btn = QPushButton()
        btn.setProperty("ipa", ipa)
        btn.setProperty("sampa", sampa)
        btn.setProperty("ipa_display", ipa_display or ipa)
        if description is None and props is not None:
            description = self._describe(props)
        sampa_text = sampa or "(none)"
        tip = f"IPA: {ipa_display or ipa}   SAMPA: {sampa_text}"
        btn.setToolTip(f"{description}\n{tip}" if description else tip)
        btn.setStyleSheet(self._BTN_STYLE)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda checked, b=btn: self._on_symbol_click(b))
        self._symbol_buttons.append(btn)
        self._show_notation(btn, self._is_ipa())
        return btn

    def _is_ipa(self):
        return self._notation_combo.currentIndex() == 0

    @staticmethod
    def _show_notation(btn, is_ipa):
        """Label *btn* in the chosen notation.

        A symbol with no SAMPA form keeps its IPA face under SAMPA but is
        disabled: there is nothing to type.  ``&`` is doubled because a
        button reads a lone one as its keyboard-accelerator marker and
        shows nothing -- which is what hid SAMPA ``&``.
        """
        typable = is_ipa or bool(btn.property("sampa"))
        btn.setEnabled(typable)
        text = (btn.property("sampa") if not is_ipa and typable
                else btn.property("ipa_display"))
        btn.setText(text.replace("&", "&&"))

    def _on_symbol_click(self, btn):
        """Copy the symbol to the clipboard and type it into the label.

        ``insert`` rather than ``setText``: it replaces the selection and
        counts as the user's edit, so the label editor writes it through
        to the TextGrid.  ``setText`` is how the editor is refilled when
        the selection moves, and the editor deliberately ignores it.
        """
        symbol = btn.property("ipa" if self._is_ipa() else "sampa")
        QApplication.clipboard().setText(symbol)

        le = self._main_window.label_edit
        if le.isEnabled():
            le.insert(symbol)
            self._main_window.activateWindow()
            le.setFocus()

        self._main_window.status.showMessage(f"Copied: {symbol}", 2000)

    def _switch_notation(self):
        """Update all buttons to show the selected notation."""
        is_ipa = self._is_ipa()
        for btn in self._symbol_buttons:
            self._show_notation(btn, is_ipa)


class _LabelCheckDialog(QDialog):
    """Batch integrity check over a directory of TextGrids.

    Run before an export: each fault it looks for corrupts a CSV quietly
    rather than loudly, and finding them one file at a time in the editor is
    how they get missed.  Nothing is written until the user ticks a proposed
    fix and presses Apply, so running the check itself is always safe.
    """

    ISSUE_LABELS = {
        label_check.UNLABELLED: "Unlabelled",
        label_check.UNKNOWN_SYMBOL: "Unknown symbol",
        label_check.NOT_IN_INVENTORY: "Not in inventory",
        label_check.NOT_ALLOWED: "Not an allowed label",
        label_check.BOUNDARY_DRIFT: "Boundary drift",
    }
    COLUMNS = ["Fix?", "File", "Tier", "Time", "Issue", "Current",
               "Proposed", "Detail"]
    _PROPOSED_COL = COLUMNS.index("Proposed")
    _NO_FIX_HINT = "(no suggestion — double-click to type)"
    _NO_SNAP_HINT = "(cannot snap safely)"

    # A TextGrid path, the issue's tier name and item index, and the folder
    # holding the recordings: show it.
    open_requested = pyqtSignal(str, str, int, str)
    # Paths of the TextGrids that Apply has just rewritten.
    files_changed = pyqtSignal(list)

    def __init__(self, textgrid_dir="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check Label Files")
        self.resize(1040, 700)
        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())
        self._issues = []
        # The corpus's profile as last read or saved, None when it has none;
        # the status line compares what is on screen with it.
        self._saved_profile = None
        self._profile_broken = False

        layout = QVBoxLayout(self)

        # --- Where ---
        where = QGridLayout()
        where.addWidget(QLabel("TextGrid folder:"), 0, 0)
        self._dir_edit = QLineEdit(textgrid_dir)
        self._dir_edit.setPlaceholderText("Folder of .TextGrid files to check")
        self._dir_edit.editingFinished.connect(self._rescan_tiers)
        where.addWidget(self._dir_edit, 0, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        where.addWidget(browse, 0, 2)

        where.addWidget(QLabel("Audio folder:"), 1, 0)
        self._audio_dir_edit = QLineEdit()
        self._audio_dir_edit.setPlaceholderText(
            "optional — leave empty when the recordings sit beside the "
            "TextGrids")
        self._audio_dir_edit.setToolTip(
            "Where the recordings are kept, if not with the TextGrids. Used "
            "only to open an issue together with its recording; the check "
            "itself reads the TextGrids alone.")
        where.addWidget(self._audio_dir_edit, 1, 1)
        browse_audio = QPushButton("Browse...")
        browse_audio.clicked.connect(self._browse_audio)
        where.addWidget(browse_audio, 1, 2)

        where.addWidget(QLabel("Non-speech labels:"), 2, 0)
        self._non_speech_edit = QLineEdit(
            corpus_profile.format_labels(corpus_profile.DEFAULT_NON_SPEECH))
        self._non_speech_edit.setPlaceholderText(
            "comma-separated \u2014 e.g.  -, <p:>, <noise>, <speech noise>")
        where.addWidget(self._non_speech_edit, 2, 1, 1, 2)
        ns_note = QLabel(
            "Separate labels with commas. On every tier, intervals labelled "
            "with any of these have nothing to analyse: Label Check accepts "
            "them as deliberate, and Build CSV leaves them out. To measure "
            "something such as pause length, keep its label off this list.")
        ns_note.setWordWrap(True)
        ns_note.setStyleSheet("color: #999; font-style: italic;")
        where.addWidget(ns_note, 3, 1, 1, 2)

        profile_label = QLabel("Profile:")
        profile_tip = (
            "A profile keeps every setting in this window with the corpus, "
            f"as {corpus_profile.PROFILE_NAME} beside the TextGrids. It is "
            "loaded whenever this folder is chosen, and Build CSV uses its "
            "non-speech labels.")
        profile_label.setToolTip(profile_tip)
        where.addWidget(profile_label, 4, 0)
        profile_row = QHBoxLayout()
        self._profile_status = QLabel("choose a TextGrid folder")
        self._profile_status.setStyleSheet("color: #999;")
        self._profile_status.setToolTip(profile_tip)
        profile_row.addWidget(self._profile_status, 1)
        save_corpus = QPushButton("Save to Corpus")
        save_corpus.setToolTip(profile_tip)
        save_corpus.clicked.connect(self._save_to_corpus)
        profile_row.addWidget(save_corpus)
        load_profile = QPushButton("Load...")
        load_profile.setToolTip(
            "Use the settings from a profile saved elsewhere, such as "
            "another corpus's. Save to Corpus keeps them with this one.")
        load_profile.clicked.connect(self._load_profile_from)
        profile_row.addWidget(load_profile)
        save_profile = QPushButton("Save As...")
        save_profile.setToolTip(
            "Save these settings as a profile file somewhere else, to load "
            "into another corpus.")
        save_profile.clicked.connect(self._save_profile_as)
        profile_row.addWidget(save_profile)
        where.addLayout(profile_row, 4, 1, 1, 2)
        layout.addLayout(where)

        # --- What to check ---
        self._unlabelled_cb = QCheckBox("Unlabelled segments and points")
        self._unlabelled_cb.setToolTip(
            "Blank intervals lying inside the annotated stretch of a tier. "
            "Silence before the first label and after the last is ignored, "
            "and so is any interval carrying a non-speech label.")
        self._unlabelled_tiers = _MultiSelectDropdown("Tiers:", [])
        layout.addWidget(self._unlabelled_cb)
        layout.addWidget(self._indent(self._unlabelled_tiers))

        self._labels_cb = QCheckBox("Mislabelled segments and points")
        self._labels_cb.setToolTip(
            "Labels a tier does not allow. Choose for each tier: any label, "
            "the symbols of a notation (optionally only an inventory of "
            "them), or a list of its own such as T, T1, T2.")
        self._rules_table = _LabelRulesTable()
        layout.addWidget(self._labels_cb)
        layout.addWidget(self._indent(self._rules_table))

        self._boundary_cb = QCheckBox("Boundaries that nearly align")
        self._boundary_cb.setToolTip(
            "Boundaries close to one on the reference tier but not on it — "
            "the signature of a dragged boundary. Anything further away than "
            "the tolerance is treated as a real subdivision and left alone.")
        self._boundary_tiers = _MultiSelectDropdown("Tiers to check:", [])
        layout.addWidget(self._boundary_cb)
        layout.addWidget(self._indent(self._boundary_tiers))

        bnd_row = QHBoxLayout()
        bnd_row.addSpacing(20)
        bnd_row.addWidget(QLabel("Reference tier:"))
        self._ref_combo = QComboBox()
        self._ref_combo.setToolTip(
            "The tier whose boundaries are taken as correct. Every other "
            "checked tier is measured against it, and snaps to it.")
        self._ref_combo.setMinimumWidth(180)
        bnd_row.addWidget(self._ref_combo)
        bnd_row.addWidget(QLabel("Tolerance:"))
        self._tolerance_spin = QDoubleSpinBox()
        self._tolerance_spin.setRange(0.1, 200.0)
        self._tolerance_spin.setValue(20.0)
        self._tolerance_spin.setSuffix(" ms")
        self._tolerance_spin.setDecimals(1)
        bnd_row.addWidget(self._tolerance_spin)
        bnd_row.addStretch(1)
        layout.addLayout(bnd_row)

        for cb, governed in (
                (self._unlabelled_cb, [self._unlabelled_tiers]),
                (self._labels_cb, [self._rules_table]),
                (self._boundary_cb, [self._boundary_tiers, self._ref_combo,
                                     self._tolerance_spin])):
            cb.setChecked(True)
            for w in governed:
                cb.toggled.connect(w.setEnabled)

        for signal in (self._non_speech_edit.textChanged,
                       self._audio_dir_edit.textChanged,
                       self._unlabelled_cb.toggled,
                       self._unlabelled_tiers.changed,
                       self._labels_cb.toggled,
                       self._rules_table.changed,
                       self._boundary_cb.toggled,
                       self._boundary_tiers.changed,
                       self._ref_combo.currentTextChanged,
                       self._tolerance_spin.valueChanged):
            signal.connect(self._refresh_profile_status)

        run_row = QHBoxLayout()
        self._run_btn = QPushButton("Run Check")
        self._run_btn.clicked.connect(self._run)
        run_row.addWidget(self._run_btn)
        self._summary = QLabel("")
        run_row.addWidget(self._summary, 1)
        layout.addLayout(run_row)

        # --- Results ---
        self._table = QTableWidget(0, len(self.COLUMNS))
        self._table.setHorizontalHeaderLabels(self.COLUMNS)
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        self._table.horizontalHeader().setSectionResizeMode(
            len(self.COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.setItemDelegateForColumn(
            self._PROPOSED_COL, _PlaceholderDelegate(self._table))
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        layout.addWidget(self._table, 1)

        tick_row = QHBoxLayout()
        for text, fn in (("Tick all fixable", lambda: self._set_all(True)),
                         ("Untick all", lambda: self._set_all(False))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            tick_row.addWidget(b)
        tick_row.addWidget(QLabel("Tick all of type:"))
        self._kind_combo = QComboBox()
        self._kind_combo.setMinimumWidth(160)
        tick_row.addWidget(self._kind_combo)
        tick_kind = QPushButton("Tick")
        tick_kind.clicked.connect(self._tick_kind)
        tick_row.addWidget(tick_kind)
        tick_row.addStretch(1)
        hint = QLabel("Double-click an issue to open it in the editor")
        hint.setStyleSheet("color: #888; font-style: italic;")
        tick_row.addWidget(hint)
        layout.addLayout(tick_row)

        btn_row = QHBoxLayout()
        open_btn = QPushButton("Open in Editor")
        open_btn.setToolTip(
            "Open the selected issue's recording and TextGrid in the main "
            "window, zoomed to the issue. Double-clicking a row does the "
            "same. This window stays open.")
        open_btn.clicked.connect(self._open_selected)
        btn_row.addWidget(open_btn)
        btn_row.addStretch(1)
        self._apply_btn = QPushButton("Apply Ticked Fixes")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._apply)
        btn_row.addWidget(self._apply_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        if textgrid_dir:
            self._rescan_tiers()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @staticmethod
    def _indent(widget):
        """Wrap *widget* so it sits under the checkbox that governs it."""
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(20, 0, 0, 0)
        row.addWidget(widget)
        return holder

    def _pick_folder(self, edit, title):
        """Let the user choose a folder for *edit*; True when they did."""
        d = QFileDialog.getExistingDirectory(
            self, title, edit.text() or self._dir_edit.text())
        if d:
            edit.setText(d)
        return bool(d)

    def _browse(self):
        if self._pick_folder(self._dir_edit, "Folder of TextGrid files"):
            self._rescan_tiers()

    def _browse_audio(self):
        self._pick_folder(self._audio_dir_edit, "Folder of recordings")

    def audio_dir(self):
        """Where the recordings are: the audio folder, else the TextGrids'."""
        return (self._audio_dir_edit.text().strip()
                or self._dir_edit.text().strip())

    def _rescan_tiers(self):
        """Offer the tiers this corpus actually has.

        Unioned across the folder rather than read from the first file, since
        a tier missing from one grid should still be checkable in the rest.
        """
        directory = self._dir_edit.text().strip()
        if not directory or not os.path.isdir(directory):
            return
        try:
            found = label_check.tier_names_in(
                directory, TextGrid.from_file, max_files=20)
        except OSError as e:
            QMessageBox.warning(self, "Cannot Read Folder", str(e))
            return
        items = [(n, f"{n}  ({'points' if c == 'TextTier' else 'intervals'})")
                 for n, c in found]
        for dd in (self._unlabelled_tiers, self._boundary_tiers):
            dd.set_items(items)
        self._rules_table.set_tiers(found)
        previous = self._ref_combo.currentText()
        self._ref_combo.clear()
        self._ref_combo.addItems([n for n, _ in found])
        if previous:
            self._ref_combo.setCurrentText(previous)
        self._load_folder_profile(directory)

    # ------------------------------------------------------------------
    # Corpus profile
    # ------------------------------------------------------------------

    def _load_folder_profile(self, directory):
        """Show the settings saved with the corpus in *directory*.

        A corpus with no profile shows the defaults.  A broken profile is
        reported and left on disk untouched; the settings on screen stay as
        they were until the user saves over it.
        """
        self._profile_broken = False
        try:
            profile = CorpusProfile.for_folder(directory)
        except ProfileError as e:
            self._saved_profile = None
            self._profile_broken = True
            QMessageBox.warning(
                self, "Corpus Profile Unreadable",
                f"{e}\n\nThe settings shown are not this corpus's saved ones. "
                "Save to Corpus will replace the file with them.")
            self._refresh_profile_status()
            return
        self.apply_profile(profile)
        # Compared as shown rather than as read: the screen fills in what
        # the file leaves open, such as a reference tier, and that is not
        # an unsaved change.
        exists = os.path.exists(corpus_profile.profile_path(directory))
        self._saved_profile = self.profile() if exists else None
        self._refresh_profile_status()

    def apply_profile(self, profile):
        """Set every control from *profile*."""
        lc = profile.label_check
        self._non_speech_edit.setText(
            corpus_profile.format_labels(profile.non_speech_labels))
        self._audio_dir_edit.setText(profile.audio_dir)
        self._unlabelled_cb.setChecked(lc.unlabelled)
        self._unlabelled_tiers.set_selection(lc.unlabelled_tiers)
        self._labels_cb.setChecked(lc.labels)
        self._rules_table.set_rules(lc.label_rules)
        self._boundary_cb.setChecked(lc.boundaries)
        self._boundary_tiers.set_selection(lc.boundary_tiers)
        if lc.reference_tier:
            self._ref_combo.setCurrentText(lc.reference_tier)
        self._tolerance_spin.setValue(lc.tolerance_ms)

    def profile(self):
        """The settings on screen, as a :class:`CorpusProfile`."""
        return CorpusProfile(
            non_speech_labels=self._non_speech_labels(),
            audio_dir=self._audio_dir_edit.text().strip(),
        ).with_label_check(
            unlabelled=self._unlabelled_cb.isChecked(),
            unlabelled_tiers=self._unlabelled_tiers.selection(),
            labels=self._labels_cb.isChecked(),
            label_rules=self._rules_table.rules(),
            boundaries=self._boundary_cb.isChecked(),
            boundary_tiers=self._boundary_tiers.selection(),
            reference_tier=self._ref_combo.currentText(),
            tolerance_ms=self._tolerance_spin.value())

    def _save_to_corpus(self):
        """Save the settings on screen as this corpus's profile."""
        directory = self._dir_edit.text().strip()
        if not directory or not os.path.isdir(directory):
            QMessageBox.information(
                self, "No Folder", "Choose a folder of TextGrid files first.")
            return
        profile = self.profile()
        try:
            profile.save_to_folder(directory)
        except OSError as e:
            QMessageBox.warning(self, "Cannot Save Corpus Profile", str(e))
            return
        self._saved_profile = profile
        self._profile_broken = False
        self._refresh_profile_status()

    def _refresh_profile_status(self):
        """Say whether the settings on screen are the corpus's saved ones."""
        if not self._dir_edit.text().strip():
            text = "choose a TextGrid folder"
        elif self._profile_broken:
            text = ("the saved profile is unreadable \u2014 Save to Corpus "
                    "replaces it")
        elif self._saved_profile is None:
            text = ("none saved yet \u2014 Save to Corpus keeps these "
                    "settings with this corpus")
        elif self.profile() == self._saved_profile:
            text = "these settings are saved with this corpus"
        else:
            text = "unsaved changes \u2014 Save to Corpus to keep them"
        self._profile_status.setText(text)

    def _load_profile_from(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Corpus Profile", self._dir_edit.text(),
            "Corpus profiles (*.json);;All Files (*)")
        if not path:
            return
        try:
            profile = CorpusProfile.load(path)
        except ProfileError as e:
            QMessageBox.warning(self, "Cannot Load Profile", str(e))
            return
        self.apply_profile(profile)
        self._refresh_profile_status()

    def _save_profile_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Corpus Profile As",
            os.path.join(self._dir_edit.text(), corpus_profile.PROFILE_NAME),
            "Corpus profiles (*.json);;All Files (*)")
        if not path:
            return
        try:
            self.profile().save(path)
        except OSError as e:
            QMessageBox.warning(self, "Cannot Save Profile", str(e))

    def _non_speech_labels(self):
        return corpus_profile.parse_labels(self._non_speech_edit.text())

    def label_policies(self):
        """How each tier's labels are judged, from the rules table.

        A notation with an inventory accepts just that inventory; without
        one it accepts whatever the built-in chart recognises, diacritics
        and diphthongs included.  Raises when the chart cannot be read.
        """
        policies = {}
        for rule in self._rules_table.rules():
            if rule.kind == corpus_profile.ONLY_LISTED:
                policies[rule.tier] = label_check.LabelPolicy.only(rule.labels)
            elif rule.labels:
                policies[rule.tier] = label_check.LabelPolicy.only(
                    rule.labels, label_check.NOT_IN_INVENTORY)
            else:
                policies[rule.tier] = _chart_policy(rule.kind)
        return policies

    def options(self):
        """The enabled checks, as a :class:`label_check.CheckOptions`."""
        return label_check.CheckOptions(
            unlabelled_tiers=(tuple(self._unlabelled_tiers.selected_keys())
                              if self._unlabelled_cb.isChecked() else ()),
            label_policies=(self.label_policies()
                            if self._labels_cb.isChecked() else {}),
            boundary_tiers=(tuple(self._boundary_tiers.selected_keys())
                            if self._boundary_cb.isChecked() else ()),
            reference_tier=(self._ref_combo.currentText()
                            if self._boundary_cb.isChecked() else ""),
            tolerance_s=self._tolerance_spin.value() / 1000.0,
            non_speech=self._non_speech_labels(),
        )

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def _run(self):
        """Check every grid in the folder and fill the table with the faults."""
        directory = self._dir_edit.text().strip()
        if not directory or not os.path.isdir(directory):
            QMessageBox.warning(self, "No Folder",
                                "Choose a folder of TextGrid files first.")
            return
        empty_lists = [r.tier for r in self._rules_table.rules()
                       if r.kind == corpus_profile.ONLY_LISTED and not r.labels]
        if self._labels_cb.isChecked() and empty_lists:
            QMessageBox.warning(
                self, "No Labels Listed",
                "These tiers allow only the labels listed, but none are: "
                + ", ".join(empty_lists) + ".")
            return
        try:
            options = self.options()
        except Exception as e:
            QMessageBox.critical(self, "Cannot Load Symbol Chart", str(e))
            return
        if not (options.unlabelled_tiers or options.label_policies
                or options.boundary_tiers):
            QMessageBox.information(
                self, "Nothing to Check",
                "Tick at least one check, and at least one tier for it. "
                "For mislabelled segments, give a tier a rule other than "
                "Any label.")
            return

        progress = QProgressDialog("Checking label files...", "Cancel", 0, 1,
                                   self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        cancelled = False

        def on_progress(current, total, name):
            nonlocal cancelled
            progress.setMaximum(total)
            progress.setValue(current)
            progress.setLabelText(f"Checking {current + 1}/{total}: {name}")
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True

        try:
            issues, unreadable = label_check.check_directory(
                directory, options, TextGrid.from_file,
                progress=on_progress)
        except OSError as e:
            progress.close()
            QMessageBox.critical(self, "Cannot Read Folder", str(e))
            return
        progress.close()
        if cancelled:
            self._summary.setText("Cancelled — results are incomplete.")

        self._populate(issues)
        note = f"{len(issues)} issue(s) in {len({i.file for i in issues})} file(s)"
        if unreadable:
            note += f"; {len(unreadable)} file(s) could not be read"
        if not issues and not unreadable:
            note = "No problems found."
        if not cancelled:
            self._summary.setText(note)

        if unreadable:
            shown = "\n".join(f"  • {f}: {why}" for f, why in unreadable[:10])
            if len(unreadable) > 10:
                shown += f"\n  … and {len(unreadable) - 10} more"
            QMessageBox.warning(
                self, "Some Files Could Not Be Read",
                "These were skipped, so any faults in them are unreported:\n\n"
                + shown)

    def _populate(self, issues):
        """Fill the table from *issues*, ticking nothing by default.

        Every fix is a change to the user's annotation, so each one is opted
        into rather than out of.  A label's proposal can be overwritten, or
        typed where none was found; a boundary's cannot, since a time typed
        by hand is no repair.  Rows with nothing proposed cannot be ticked.
        """
        self._issues = list(issues)
        self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(len(self._issues))
        for row, issue in enumerate(self._issues):
            tick = QTableWidgetItem()
            tick.setData(Qt.ItemDataRole.UserRole, row)
            self._set_fixable(tick, issue.fixable)
            self._table.setItem(row, 0, tick)

            editable = issue.kind != label_check.BOUNDARY_DRIFT
            cells = [issue.file, issue.tier, f"{issue.time:.4f}",
                     self.ISSUE_LABELS.get(issue.kind, issue.kind),
                     issue.current or "(blank)", issue.proposed,
                     issue.detail]
            for col, text in enumerate(cells, start=1):
                item = QTableWidgetItem(text)
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if col == self._PROPOSED_COL:
                    item.setData(_PlaceholderDelegate.ROLE,
                                 self._NO_FIX_HINT if editable
                                 else self._NO_SNAP_HINT)
                    if editable:
                        flags |= Qt.ItemFlag.ItemIsEditable
                        item.setData(Qt.ItemDataRole.UserRole, row)
                        item.setToolTip("Double-click to type your own fix")
                item.setFlags(flags)
                self._table.setItem(row, col, item)
        self._table.setSortingEnabled(True)
        self._table.resizeColumnsToContents()
        self._table.blockSignals(False)

        kinds = []
        for issue in self._issues:
            label = self.ISSUE_LABELS.get(issue.kind, issue.kind)
            if label not in kinds:
                kinds.append(label)
        self._kind_combo.clear()
        self._kind_combo.addItems(kinds)
        self._apply_btn.setEnabled(any(i.fixable for i in self._issues))

    # ------------------------------------------------------------------
    # Ticking
    # ------------------------------------------------------------------

    @staticmethod
    def _set_fixable(tick, fixable, ticked=False):
        """Give the row's tick box, or take it away when there is no fix."""
        if fixable:
            tick.setFlags(Qt.ItemFlag.ItemIsUserCheckable
                          | Qt.ItemFlag.ItemIsEnabled)
            tick.setCheckState(Qt.CheckState.Checked if ticked
                               else Qt.CheckState.Unchecked)
        else:
            tick.setFlags(Qt.ItemFlag.NoItemFlags)
            tick.setData(Qt.ItemDataRole.CheckStateRole, None)

    def _on_item_changed(self, item):
        """A typed fix replaces the proposal, and ticks the row.

        Typing a repair is as clear an instruction as ticking one, so the
        row is ticked for it; clearing the cell withdraws the fix.
        """
        if item.column() != self._PROPOSED_COL:
            return
        index = item.data(Qt.ItemDataRole.UserRole)
        text = item.text().strip()
        self._issues[index] = dataclasses.replace(
            self._issues[index], proposed=text)
        self._set_fixable(self._table.item(item.row(), 0), bool(text),
                          ticked=True)
        self._apply_btn.setEnabled(any(i.fixable for i in self._issues))

    def _rows(self):
        """``(row_index, issue, tick_item)`` for every row that can be ticked."""
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is None or not (item.flags()
                                    & Qt.ItemFlag.ItemIsUserCheckable):
                continue
            yield row, self._issues[item.data(Qt.ItemDataRole.UserRole)], item

    def _set_all(self, ticked):
        state = (Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        for _, _, item in self._rows():
            item.setCheckState(state)

    def _tick_kind(self):
        wanted = self._kind_combo.currentText()
        for _, issue, item in self._rows():
            if self.ISSUE_LABELS.get(issue.kind, issue.kind) == wanted:
                item.setCheckState(Qt.CheckState.Checked)

    def accepted_issues(self):
        """The issues the user has ticked, in table order."""
        return [issue for _, issue, item in self._rows()
                if item.checkState() == Qt.CheckState.Checked]
    # ------------------------------------------------------------------
    # Applying
    # ------------------------------------------------------------------

    def _apply(self):
        """Write the ticked fixes back to disk, keeping a backup of each file.

        Files with nothing ticked are never opened, let alone rewritten, so a
        run that fixes one grid leaves the rest of the corpus byte-identical.
        """
        accepted = self.accepted_issues()
        if not accepted:
            QMessageBox.information(
                self, "Nothing Ticked",
                "Tick the fixes you want applied first.")
            return

        by_file = {}
        for issue in accepted:
            by_file.setdefault(issue.file, []).append(issue)

        if QMessageBox.question(
                self, "Apply Fixes",
                f"Apply {len(accepted)} fix(es) across {len(by_file)} "
                f"file(s)?\n\nEach file's current contents are kept beside it "
                f"as .TextGrid{label_check.BACKUP_SUFFIX} before it is "
                f"overwritten.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
        ) != QMessageBox.StandardButton.Yes:
            return

        paths = label_check.paths_by_name(self._dir_edit.text().strip())
        applied = skipped = 0
        changed, failures = [], []
        for name, issues in sorted(by_file.items()):
            path = paths.get(name)
            if path is None:
                failures.append((name, "the file is no longer in the folder"))
                continue
            try:
                tg = TextGrid.from_file(path)
                did, missed = label_check.apply_fixes(tg, issues)
                if did:
                    label_check.save_with_backup(tg, path)
                    changed.append(name)
                applied += did
                skipped += missed
            except Exception as e:
                failures.append((name, str(e)))

        lines = [f"Applied {applied} fix(es) to {len(changed)} file(s)."]
        if skipped:
            lines.append(
                f"{skipped} were no longer valid once earlier fixes had "
                "moved their neighbours, and were left alone.")
        if failures:
            lines.append("")
            lines.append("These files could not be written:")
            lines += [f"  • {n}: {why}" for n, why in failures]

        report = "\n".join(lines)
        if failures:
            QMessageBox.warning(self, "Fixes Partly Applied", report)
        else:
            QMessageBox.information(self, "Fixes Applied", report)
        self._summary.setText(lines[0])
        if changed:
            self.files_changed.emit([paths[n] for n in changed])

        # Re-check, so the table shows what the files now contain rather than
        # what they contained before the fixes landed.
        self._run()

    # ------------------------------------------------------------------
    # Opening in the editor
    # ------------------------------------------------------------------

    def _on_cell_double_clicked(self, row, column):
        """Open the row's issue, unless the cell is an editable Proposed
        cell, where a double-click starts typing a fix instead."""
        item = self._table.item(row, column)
        if (column == self._PROPOSED_COL and item is not None
                and item.flags() & Qt.ItemFlag.ItemIsEditable):
            return
        self._open_row(row)

    def _open_selected(self):
        row = self._table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Nothing Selected",
                                    "Select an issue in the table first.")
            return
        self._open_row(row)

    def _open_row(self, row):
        """Ask the main window to show the issue on *row*."""
        issue = self._issues[self._table.item(row, 0).data(
            Qt.ItemDataRole.UserRole)]
        path = label_check.paths_by_name(
            self._dir_edit.text().strip()).get(issue.file)
        if path is None:
            QMessageBox.warning(
                self, "File Not Found",
                f"{issue.file} is no longer in the folder.")
            return
        self.open_requested.emit(path, issue.tier, issue.index,
                                 self.audio_dir())


class _CategorisationPage(QWizardPage):
    """Page 4: Phonetic categorisation options for CSV export."""

    _VOWEL_ITEMS = [
        ("height",   "Height  —  e.g. high, mid-high, mid-low, low"),
        ("fronting",  "Fronting  —  e.g. front, centre, back"),
        ("rounding",  "Rounding  —  e.g. rounded, unrounded"),
        ("length",    "Length  —  e.g. short, long"),
        ("voicing",   "Voicing  —  e.g. voiced"),
        ("subtype",   "Vowel type  —  e.g. monophthong, diphthong"),
    ]

    _CONSONANT_ITEMS = [
        ("place",   "Place  —  e.g. bilabial, alveolar, velar, glottal"),
        ("manner",  "Manner  —  e.g. plosive, fricative, nasal, trill"),
        ("voicing", "Voicing  —  e.g. voiced, voiceless"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Sound Categorisation")
        self.setSubTitle(
            "Optionally add phonetic classification columns to the CSV.")

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Master enable checkbox
        self._enable_cb = QCheckBox("Add phonetic categorisation columns")
        self._enable_cb.setStyleSheet("font-size: 14px; padding: 4px;")
        layout.addWidget(self._enable_cb)

        # Container widget for all options — hidden until master checkbox is on
        self._options_widget = QWidget()
        opts_layout = QVBoxLayout(self._options_widget)
        opts_layout.setContentsMargins(10, 8, 0, 0)
        opts_layout.setSpacing(10)

        # Notation selector
        notation_row = QHBoxLayout()
        lbl = QLabel("Notation system:")
        lbl.setMinimumWidth(130)
        notation_row.addWidget(lbl)
        self._notation_combo = QComboBox()
        self._notation_combo.addItems(["IPA", "SAMPA", "X-SAMPA"])
        self._notation_combo.setMinimumWidth(150)
        notation_row.addWidget(self._notation_combo)
        notation_row.addStretch()
        opts_layout.addLayout(notation_row)

        # Tier selection. One phonetic tier is selected by default, while
        # every included tier remains available for an intentional opt-in.
        self._tier_group = QGroupBox("Tier labels to categorise")
        tier_layout = QVBoxLayout(self._tier_group)
        self._tier_summary = QLabel()
        self._tier_summary.setWordWrap(True)
        self._tier_summary.setStyleSheet(
            "font-weight: bold; color: #2a6fb0;")
        tier_layout.addWidget(self._tier_summary)
        self._tier_note = QLabel(
            "Tick another tier only when its labels are phonetic symbols "
            "that should also be classified.")
        self._tier_note.setWordWrap(True)
        self._tier_note.setStyleSheet("color: #888; font-size: 11px;")
        tier_layout.addWidget(self._tier_note)
        self._tier_container = QVBoxLayout()
        self._tier_container.setContentsMargins(10, 2, 0, 0)
        self._tier_cbs = []
        tier_layout.addLayout(self._tier_container)
        opts_layout.addWidget(self._tier_group)

        # Only show flanking choices backed by label columns selected on the
        # previous page. Hiding unavailable sides avoids a large, misleading
        # dead section and makes the source tier visible in the checkbox text.
        self._flank_group = QGroupBox("Neighbouring segment labels")
        self._flank_container = QVBoxLayout(self._flank_group)
        self._cat_prev_cb = QCheckBox()
        self._cat_next_cb = QCheckBox()
        self._flank_container.addWidget(self._cat_prev_cb)
        self._flank_container.addWidget(self._cat_next_cb)
        self._flank_note = QLabel("")
        self._flank_note.setWordWrap(True)
        self._flank_note.setStyleSheet("color: #888; font-size: 11px;")
        self._flank_container.addWidget(self._flank_note)
        opts_layout.addWidget(self._flank_group)

        # Vowel columns multi-select dropdown
        self._vowel_dropdown = _MultiSelectDropdown(
            "Vowel columns:", self._VOWEL_ITEMS)
        opts_layout.addWidget(self._vowel_dropdown)

        # Consonant columns multi-select dropdown
        self._consonant_dropdown = _MultiSelectDropdown(
            "Consonant columns:", self._CONSONANT_ITEMS)
        opts_layout.addWidget(self._consonant_dropdown)

        layout.addWidget(self._options_widget)
        layout.addStretch()

        # Start hidden; show when checkbox is toggled
        self._options_widget.setVisible(False)
        self._enable_cb.toggled.connect(self._options_widget.setVisible)

    def initializePage(self):
        """Populate tier checkboxes from wizard state."""
        # Preserve an explicit choice if the user goes back and returns to
        # this page. On first entry, use the produced/allophone tier chosen
        # for reconciliation; without one, the row-defining primary tier is
        # the best available phonetic default.
        had_tier_controls = bool(self._tier_cbs)
        previous_tiers = {
            cb.property("tier_name") for cb in self._tier_cbs
            if cb.isChecked()
        }

        # Clear old tier checkboxes
        for cb in self._tier_cbs:
            self._tier_container.removeWidget(cb)
            cb.deleteLater()
        self._tier_cbs = []

        wiz = self.wizard()
        available = [name for name, _tier_class in wiz.selected_tier_info]
        preferred = wiz.reconcile_allophone_tier or wiz.primary_tier_name
        if had_tier_controls:
            selected = previous_tiers
        elif wiz.categorise and wiz.cat_tier_names:
            selected = set(wiz.cat_tier_names)
        elif preferred in available:
            selected = {preferred}
        elif wiz.primary_tier_name in available:
            selected = {wiz.primary_tier_name}
        else:
            selected = set(available[:1])

        for name, tier_class in wiz.selected_tier_info:
            cb = QCheckBox(f"{name}  ({tier_class})")
            cb.setChecked(name in selected)
            cb.setProperty("tier_name", name)
            cb.toggled.connect(self._update_tier_summary)
            self._tier_cbs.append(cb)
            self._tier_container.addWidget(cb)

        self._update_tier_summary()

        if preferred in available and not had_tier_controls:
            role = ("selected produced/allophone tier"
                    if wiz.reconcile_allophone_tier else "selected primary tier")
            self._tier_note.setText(
                f"{preferred} is selected by default because it is the {role}. "
                "Tick another tier only if its labels are also phonetic "
                "symbols that should be classified.")
        else:
            self._tier_note.setText(
                "Tick another tier only when its labels are phonetic symbols "
                "that should also be classified.")

        # There is nothing to classify unless the matching flanking label was
        # included, so do not offer a checkbox for a side that is absent.
        ctx = wiz.context_tier_name or wiz.primary_tier_name or "tier"
        flank_info = (
            (self._cat_prev_cb, wiz.include_prev_segment, "Preceding", "prev"),
            (self._cat_next_cb, wiz.include_next_segment, "Following", "next"),
        )
        for cb, on, label, side in flank_info:
            cb.setText(f"{label} segment - {ctx}_{side}")
            cb.setToolTip(
                f"Classify the {ctx}_{side} label, adding {ctx}_{side}_type, "
                f"{ctx}_{side}_V_* and {ctx}_{side}_C_* columns.")
            cb.setVisible(on)
            cb.setEnabled(on)
            if not on:
                cb.setChecked(False)
        any_ctx = wiz.include_prev_segment or wiz.include_next_segment
        self._flank_group.setVisible(any_ctx)
        self._flank_group.setTitle(f"Also categorise labels from {ctx}")
        self._flank_note.setText(
            "Only neighbouring label columns included on the previous page "
            "are offered here.")

    def _update_tier_summary(self):
        """Name the tier labels that the classifier will actually inspect."""
        names = [cb.property("tier_name") for cb in self._tier_cbs
                 if cb.isChecked()]
        if names:
            self._tier_summary.setText(
                "Categorising tier{}: {}".format(
                    "s" if len(names) != 1 else "", ", ".join(names)))
        else:
            self._tier_summary.setText("No tier selected for categorisation")

    def validatePage(self):
        wiz = self.wizard()

        if not self._enable_cb.isChecked():
            wiz.categorise = False
            wiz.cat_prev_segment = False
            wiz.cat_next_segment = False
            return True

        # Collect selected tiers
        cat_tiers = [cb.property("tier_name")
                     for cb in self._tier_cbs if cb.isChecked()]
        if not cat_tiers:
            QMessageBox.warning(
                self, "Error",
                "Select at least one tier to categorise.")
            return False

        # Collect selected properties
        v_props = self._vowel_dropdown.selected_keys()
        c_props = self._consonant_dropdown.selected_keys()
        if not v_props and not c_props:
            QMessageBox.warning(
                self, "Error",
                "Select at least one vowel or consonant property.")
            return False

        notation_map = {"IPA": "ipa", "SAMPA": "sampa", "X-SAMPA": "xsampa"}
        wiz.categorise = True
        wiz.cat_notation = notation_map[self._notation_combo.currentText()]
        wiz.cat_tier_names = cat_tiers
        wiz.cat_vowel_props = v_props
        wiz.cat_consonant_props = c_props
        wiz.cat_prev_segment = (self._cat_prev_cb.isChecked()
                                and wiz.include_prev_segment)
        wiz.cat_next_segment = (self._cat_next_cb.isChecked()
                                and wiz.include_next_segment)
        return True


class BuildCSVWizard(QWizard):
    """Four-page wizard for batch CSV export."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Build CSV — Batch Export")
        self.setMinimumSize(580, 480)
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)

        # Wizard-level state (populated by pages)
        self.audio_dir = ""
        self.textgrid_dir = ""
        self.formants_dir = ""
        self.non_speech_labels = corpus_profile.DEFAULT_NON_SPEECH
        self.example_textgrid = None
        self.selected_tier_info = []  # [(name, tier_class), ...]
        self.primary_tier_name = None  # tier that defines one row each
        self.extract_formants = False
        self.formant_mode = None
        self.point_tier_name = None
        self.include_point_times = False
        self.segment_tier_name = None
        self.sampling_mode = "pct_list"  # "pct_list" | "pct_step" | "time_step"
        self.percentage_markers = []
        self.time_step_ms = None
        self.extract_durations = False
        self.duration_tier_names = []
        self.reconcile_allophone_tier = None
        self.context_tier_name = None
        self.bounds_tier_names = []
        self.include_prev_segment = False
        self.include_next_segment = False

        # Spectral-moment state (Page 3)
        self.extract_spectral = False
        self.spectral_markers = []
        self.spectral_tier_name = None
        self.spectral_window_mode = DEFAULT_SPECTRAL_WINDOW_MODE
        self.spectral_w_prop = DEFAULT_SPECTRAL_W_PROP
        self.spectral_window_ms = DEFAULT_SPECTRAL_WINDOW_MS
        self.spectral_win_min_ms = MIN_SPECTRAL_WINDOW_MS
        self.spectral_win_max_ms = PROP_SPECTRAL_WIN_MAX_MS
        self.spectral_window_type = "Hamming"
        self.spectral_estimator = DEFAULT_SPECTRAL_ESTIMATOR
        self.spectral_mt_nw = DEFAULT_SPECTRAL_MT_NW
        self.spectral_mt_k = DEFAULT_SPECTRAL_MT_K
        self.spectral_highpass_hz = 0.0
        self.spectral_preemph_hz = 0.0
        self.band_low_hz = DEFAULT_BAND_LOW_HZ
        self.band_high_hz = DEFAULT_BAND_HIGH_HZ
        self.ratio_low_band = DEFAULT_RATIO_LOW_BAND
        self.ratio_high_band = DEFAULT_RATIO_HIGH_BAND

        # Trajectory / DCT state (Page 3)
        self.extract_trajectory = False
        self.traj_moments = list(DEFAULT_TRAJ_MOMENTS)
        self.traj_win_ms = DEFAULT_TRAJ_WIN_MS
        self.traj_hop_ms = DEFAULT_TRAJ_HOP_MS
        self.traj_norm_points = DEFAULT_TRAJ_NORM_POINTS
        self.traj_dct_coeffs = DEFAULT_TRAJ_DCT_COEFFS
        self.traj_include_track = True

        # Categorisation state (Page 4)
        self.categorise = False
        self.cat_notation = "ipa"
        self.cat_tier_names = []
        self.cat_prev_segment = False
        self.cat_next_segment = False
        self.cat_vowel_props = []
        self.cat_consonant_props = []

        self.addPage(_PathsPage())
        self.addPage(_TierSelectionPage())
        self.addPage(_DataOptionsPage())
        self.addPage(_CategorisationPage())

        self.setStyleSheet(_DIALOG_FIELD_STYLE + _checked_tick_qss())


class MainWindow(QMainWindow):
    """FormantStudio main application window."""

    # Keys and gestures handled by keyPressEvent and the canvas rather than
    # bound to actions, listed in the View menu so they can be found.  Each
    # inner list is a menu section.
    _SHORTCUT_REFERENCE = [
        [("Undo", "Ctrl+Z"), ("Redo", "Ctrl+Y")],
        [("Previous / Next Interval", "Ctrl+\u2190 / Ctrl+\u2192"),
         ("Previous / Next Tier", "Ctrl+\u2191 / Ctrl+\u2193")],
        [("Play Selection", "Tab"),
         ("Add Boundary (both ends of a selection)", "Enter"),
         ("Delete Boundary / Point", "Del"),
         ("Stop / Clear Selection", "Esc")],
        [("Select F1\u2013F5 (edit mode)", "F1\u2013F5"),
         ("Erase Formants (edit mode)", "Right-drag")],
        [("Zoom at Cursor", "Scroll wheel"),
         ("Edit Label", "Double-click"),
         ("Rename Tier", "Click tier name"),
         ("Drag Aligned Boundaries", "Shift+Drag"),
         ("Copy Boundary to Another Tier", "Click its shadow")],
    ]

    def __init__(self):
        super().__init__()
        self._app_title = "FormantStudio \u2014 Manual Formant Editor"
        self.setWindowTitle(self._app_title)
        self.setMinimumSize(1200, 900)
        self.resize(2100, 1425)

        # Dark theme
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e2e; }
            QMenuBar { background-color: #252535; color: #cccccc; }
            QMenuBar::item:selected { background-color: #445566; }
            QStatusBar { background-color: #252535; color: #dddddd; font-size: 13px; }
        """)

        self._filepath = None
        self._textgrid_path = None
        self._template_path = None
        self._formants_path = None
        self._scrollbar_updating = False
        self._formants_dirty = False
        self._textgrid_dirty = False

        # Tool windows, created on first use and kept, so reopening one
        # finds it as it was left.
        self._symbol_chart_dialog = None
        self._label_check_dialog = None
        # Where a recording was last opened for a TextGrid, so issues in a
        # corpus that keeps its audio apart find their recordings there.
        self._recordings_dir = ""

        self._setup_ui()
        self._setup_menu()
        self._connect_signals()

        # Debounce timer for max-frequency spinner (recomputes spectrogram)
        self._max_freq_timer = QTimer()
        self._max_freq_timer.setSingleShot(True)
        self._max_freq_timer.setInterval(200)
        self._max_freq_timer.timeout.connect(self._do_max_freq_update)

        # Application-level Tab filter for playback
        self._tab_filter = _TabPlayFilter(self)
        QApplication.instance().installEventFilter(self._tab_filter)

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Canvas + scrollbar in a vertical layout
        canvas_container = QWidget()
        canvas_layout = QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)

        self.canvas = SpectrogramCanvas()
        self.canvas._on_view_changed_callback = self._update_scrollbar
        self.canvas._status_callback = lambda msg: self.status.showMessage(msg)
        self.canvas._on_formant_edited = self._on_formant_edited
        self.canvas._on_textgrid_edited = self._on_textgrid_edited
        self.canvas._on_tiers_changed = (
            lambda: self._setup_tier_checkboxes(preserve_hidden=True))

        # Inline label editor
        self.label_edit = LabelEdit()
        self.label_edit._play_callback = self._play_selection
        self.label_edit.textEdited.connect(self._on_label_text_changed)
        self.label_edit.escape_pressed.connect(self._on_label_escape)
        self.canvas._label_edit = self.label_edit

        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.scrollbar.setStyleSheet("""
            QScrollBar:horizontal {
                background: #3a3a4e; height: 18px;
                border: none;
            }
            QScrollBar::handle:horizontal {
                background: #667788; border-radius: 4px;
                min-width: 30px;
            }
            QScrollBar::add-line, QScrollBar::sub-line { width: 0; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: #3a3a4e;
            }
        """)

        _arrow_style = """
            QPushButton {
                background: #3a3a4e; color: #aabbcc;
                border: 1px solid #556677; border-radius: 3px;
                font-size: 14px; font-weight: bold;
                padding: 0px;
            }
            QPushButton:hover { background: #4a4a5e; }
            QPushButton:pressed { background: #556677; }
        """
        self._scroll_back_btn = QPushButton("\u25C0")
        self._scroll_back_btn.setFixedSize(22, 18)
        self._scroll_back_btn.setStyleSheet(_arrow_style)
        self._scroll_back_btn.setAutoRepeat(True)
        self._scroll_back_btn.setAutoRepeatInterval(150)
        self._scroll_fwd_btn = QPushButton("\u25B6")
        self._scroll_fwd_btn.setFixedSize(22, 18)
        self._scroll_fwd_btn.setStyleSheet(_arrow_style)
        self._scroll_fwd_btn.setAutoRepeat(True)
        self._scroll_fwd_btn.setAutoRepeatInterval(150)

        canvas_layout.addWidget(self.canvas, 1)
        label_row = QHBoxLayout()
        label_row.addStretch(1)
        label_row.addWidget(self.label_edit)
        label_row.addStretch(1)
        canvas_layout.addLayout(label_row)
        scroll_row = QHBoxLayout()
        scroll_row.setContentsMargins(0, 0, 0, 0)
        scroll_row.setSpacing(0)
        scroll_row.addWidget(self._scroll_back_btn)
        scroll_row.addWidget(self.scrollbar, 1)
        scroll_row.addWidget(self._scroll_fwd_btn)
        canvas_layout.addLayout(scroll_row)

        # Control panel
        self.controls = ControlPanel()
        self.canvas._snap_enabled_cb = self.controls.snap_enabled_cb
        self.canvas._snap_tolerance_spin = self.controls.snap_tolerance_spin

        # Splitter for resizability
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(canvas_container)
        splitter.addWidget(self.controls)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)

        main_layout.addWidget(splitter)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready — Open a WAV file to begin (Ctrl+Shift+O)")

    def _setup_menu(self):
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Audio...", self)
        open_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        open_action.triggered.connect(self.open_file)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        load_tg_action = QAction("Load &TextGrid...", self)
        load_tg_action.setShortcut(QKeySequence("Ctrl+T"))
        load_tg_action.triggered.connect(lambda: self.load_textgrid())
        file_menu.addAction(load_tg_action)

        attach_action = QAction("Open &Recording for TextGrid...", self)
        attach_action.setStatusTip(
            "Add the recording to a TextGrid opened on its own, keeping any "
            "edits made to it")
        attach_action.triggered.connect(self._choose_recording_for_textgrid)
        file_menu.addAction(attach_action)

        load_fmt_action = QAction("&Load Formants...", self)
        load_fmt_action.setShortcut(QKeySequence("Ctrl+L"))
        load_fmt_action.triggered.connect(self.load_formants)
        file_menu.addAction(load_fmt_action)

        create_tg_action = QAction("&Create TextGrid...", self)
        create_tg_action.triggered.connect(self._create_textgrid_from_menu)
        file_menu.addAction(create_tg_action)

        template_action = QAction("&New TextGrid from Template...", self)
        template_action.triggered.connect(self._new_textgrid_from_template)
        file_menu.addAction(template_action)

        check_action = QAction("Chec&k Annotation...", self)
        check_action.triggered.connect(self._check_annotation)
        file_menu.addAction(check_action)

        add_tier_action = QAction("Add &Tier...", self)
        add_tier_action.setShortcut(QKeySequence("Ctrl+Shift+T"))
        add_tier_action.triggered.connect(self._add_tier_to_textgrid)
        file_menu.addAction(add_tier_action)

        dup_tier_action = QAction("D&uplicate Tier...", self)
        dup_tier_action.triggered.connect(self._duplicate_tier_in_textgrid)
        file_menu.addAction(dup_tier_action)

        delete_tier_action = QAction("&Delete Tier...", self)
        delete_tier_action.triggered.connect(self._delete_tier_from_textgrid)
        file_menu.addAction(delete_tier_action)

        file_menu.addSeparator()

        save_tg_action = QAction("Save Text&Grid", self)
        save_tg_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_tg_action.triggered.connect(lambda: self.save_textgrid())
        file_menu.addAction(save_tg_action)

        save_tg_as_action = QAction("Save TextGrid &As...", self)
        save_tg_as_action.setShortcut(QKeySequence("Ctrl+Alt+S"))
        save_tg_as_action.triggered.connect(
            lambda: self.save_textgrid(save_as=True))
        file_menu.addAction(save_tg_as_action)

        save_action = QAction("&Save Formants", self)
        save_action.setShortcut(QKeySequence("Ctrl+S"))
        save_action.triggered.connect(self.save_formants)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # View menu — keyboard shortcuts reference
        # Shortcuts are displayed via \t text (not bound via setShortcut)
        # so they don't conflict with keyPressEvent handling.
        view_menu = menubar.addMenu("&View")

        zoom_in_action = QAction("Zoom &In\tCtrl+I", self)
        zoom_in_action.triggered.connect(lambda: self._menu_action(
            lambda: self.canvas.zoom(1.0 / ZOOM_FACTOR)))
        view_menu.addAction(zoom_in_action)

        zoom_out_action = QAction("Zoom &Out\tCtrl+O", self)
        zoom_out_action.triggered.connect(lambda: self._menu_action(
            lambda: self.canvas.zoom(ZOOM_FACTOR)))
        view_menu.addAction(zoom_out_action)

        zoom_sel_action = QAction("Zoom to &Selection\tCtrl+N", self)
        zoom_sel_action.triggered.connect(self._menu_zoom_to_selection)
        view_menu.addAction(zoom_sel_action)

        zoom_all_action = QAction("Zoom &All\tCtrl+A", self)
        zoom_all_action.triggered.connect(lambda: self._menu_action(
            lambda: self.canvas.set_view(0, self.canvas.total_duration)))
        view_menu.addAction(zoom_all_action)

        view_menu.addSeparator()

        edit_mode_action = QAction("Toggle &Edit Mode\tCtrl+E", self)
        edit_mode_action.triggered.connect(self.controls.edit_btn.toggle)
        view_menu.addAction(edit_mode_action)

        toggle_formants_action = QAction("Toggle &Formant Display\tF", self)
        toggle_formants_action.triggered.connect(
            lambda: self.controls.show_formants_cb.setChecked(
                not self.controls.show_formants_cb.isChecked()))
        view_menu.addAction(toggle_formants_action)

        for group in self._SHORTCUT_REFERENCE:
            view_menu.addSeparator()
            for text, shortcut in group:
                a = QAction(f"{text}\t{shortcut}", self)
                a.setEnabled(False)
                view_menu.addAction(a)

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")
        build_csv_action = QAction("&Build CSV...", self)
        build_csv_action.triggered.connect(self._build_csv)
        tools_menu.addAction(build_csv_action)
        check_files_action = QAction("Check &Label Files...", self)
        check_files_action.setStatusTip(
            "Check a folder of TextGrids for unlabelled segments, unknown "
            "symbols and near-miss boundaries before exporting")
        check_files_action.triggered.connect(self._check_label_files)
        tools_menu.addAction(check_files_action)
        symbol_chart_action = QAction("&IPA Symbol Chart", self)
        symbol_chart_action.triggered.connect(self._show_symbol_chart)
        tools_menu.addAction(symbol_chart_action)

    def _menu_action(self, fn):
        """Run fn then re-render + update scrollbar (for View menu actions)."""
        if self.canvas.has_timeline:
            fn()
            self.canvas.render()
            self._update_scrollbar()

    def _menu_zoom_to_selection(self):
        """Zoom to selection triggered from View menu."""
        c = self.canvas
        if (c.has_timeline and c._selection_start is not None
                and c._selection_end is not None):
            sel_width = c._selection_end - c._selection_start
            pad = sel_width * 0.05
            c.set_view(c._selection_start - pad, c._selection_end + pad)
            c.render()
            self._update_scrollbar()

    def _connect_signals(self):
        ctrl = self.controls

        # Spectrogram sliders -> re-render
        ctrl.dynamic_range_slider.valueChanged.connect(self._on_spec_setting_changed)
        ctrl.brightness_slider.valueChanged.connect(self._on_spec_setting_changed)
        ctrl.spec_window_slider.sliderReleased.connect(self._on_spec_window_changed)
        ctrl.max_freq_spin.valueChanged.connect(self._on_max_freq_changed)

        # Pre-emphasis -> re-analyse on release
        ctrl.contrast_slider.sliderReleased.connect(self._on_preemphasis_changed)
        ctrl.edge_padding_cb.clicked.connect(self._on_edge_padding_clicked)

        # Show formants dropdown -> update display
        ctrl.num_formants_combo.currentIndexChanged.connect(
            self._on_num_formants_display_changed
        )

        # Formant settings
        ctrl.reanalyse_btn.clicked.connect(self._reanalyse_formants)
        ctrl.fmt_defaults_btn.clicked.connect(self._reset_formant_defaults)
        ctrl.show_formants_cb.toggled.connect(self._on_show_formants_toggled)

        # Spectrogram defaults
        ctrl.spec_defaults_btn.clicked.connect(self._reset_spec_defaults)

        # Edit mode
        ctrl.edit_btn.toggled.connect(self._on_edit_toggled)
        ctrl.undo_btn.clicked.connect(self._undo_last_edit)
        ctrl.reset_current_btn.clicked.connect(self._reset_current_formant)
        ctrl.reset_all_btn.clicked.connect(self._reset_all_formants)
        # Scrollbar + arrow buttons
        self.scrollbar.valueChanged.connect(self._on_scrollbar_changed)
        self._scroll_back_btn.clicked.connect(self._scroll_backward)
        self._scroll_fwd_btn.clicked.connect(self._scroll_forward)

    # -------------------------------------------------------------------
    # Key events — F1–F5 for formant selection
    # -------------------------------------------------------------------

    def _play_selection(self):
        """Play audio for the current selection or view."""
        if self.canvas._playback_playing:
            self.canvas.stop_playback()
            self.status.showMessage("Playback stopped")
            return
        if self.canvas.sound is None:
            return
        # Priority: selection range > click_time to view end > full view
        c = self.canvas
        if c._selection_start is not None and c._selection_end is not None:
            start, end = c._selection_start, c._selection_end
        elif c._click_time is not None:
            start = c._click_time
            end = c.view_end
        else:
            start = c.view_start
            end = c.view_end
        if start >= end:
            start = c.view_start
        c.play_audio(start, end)
        self.status.showMessage(f"Playing {start:.2f}s \u2013 {end:.2f}s")

    def _on_label_text_changed(self, text):
        """Live-update the label in the data model on every keystroke.

        Wired to ``textEdited`` rather than ``textChanged`` so it hears only
        what the user typed. ``setText`` fires ``textChanged`` too, and the
        editor is refilled every time the selection moves -- which would mark
        the TextGrid unsaved for merely looking through it, and ask to save on
        the way out of a file nothing had been done to.
        """
        sel = self.canvas._selected_interval
        if sel is None or self.canvas.textgrid_data is None:
            return
        tier_idx, item_idx = sel
        tier = self.canvas.textgrid_data.tiers[tier_idx]
        if tier.tier_class == "IntervalTier" and item_idx < len(tier.intervals):
            tier.intervals[item_idx].text = text
        elif tier.tier_class == "TextTier" and item_idx < len(tier.points):
            tier.points[item_idx].mark = text
        self._textgrid_dirty = True
        self.canvas._label_render_timer.start()  # debounced render

    def _on_formant_edited(self):
        """Callback from canvas when formant edit stroke completes."""
        self._formants_dirty = True

    def _on_textgrid_edited(self):
        """Callback from canvas when textgrid data changes."""
        self._textgrid_dirty = True

    def _on_label_escape(self):
        """Escape pressed in label editor — clear selection."""
        self.canvas._clear_selection()
        self.canvas._draw_selection_overlay()
        self.status.showMessage("Selection cleared")

    def keyPressEvent(self, event):
        key = event.key()
        # F1=0x01000030, F2=0x01000031, ... F5=0x01000034
        if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F5:
            if self.canvas.edit_mode:
                f_idx = key - Qt.Key.Key_F1  # 0-indexed
                n_display = self.controls.num_formants_combo.currentData()
                if f_idx >= n_display:
                    self.status.showMessage(
                        f"{FORMANT_LABELS[f_idx + 1]} not visible — "
                        f"increase Show Formants to F1–F{f_idx + 1} first"
                    )
                    event.accept()
                    return
                self.canvas.active_formant = f_idx
                self.controls.update_active_formant_display(f_idx)
                self.canvas.render()
                self.status.showMessage(
                    f"Now editing {FORMANT_LABELS[f_idx + 1]}"
                )
                event.accept()
                return

        # Tab is handled by _TabPlayFilter (application event filter)

        # --- Keyboard zoom shortcuts (Ctrl+I/O/N/A) ---
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)

        if ctrl and self.canvas.has_timeline:
            if key == Qt.Key.Key_I:
                # Zoom in
                self.canvas.zoom(1.0 / ZOOM_FACTOR)
                self.canvas.render()
                self._update_scrollbar()
                event.accept()
                return
            if key == Qt.Key.Key_O:
                # Zoom out
                self.canvas.zoom(ZOOM_FACTOR)
                self.canvas.render()
                self._update_scrollbar()
                event.accept()
                return
            if key == Qt.Key.Key_N:
                # Zoom to selection
                c = self.canvas
                if c._selection_start is not None and c._selection_end is not None:
                    sel_width = c._selection_end - c._selection_start
                    pad = sel_width * 0.05
                    c.set_view(c._selection_start - pad, c._selection_end + pad)
                    c.render()
                    self._update_scrollbar()
                event.accept()
                return
            if key == Qt.Key.Key_A:
                # Zoom all — but let Select All work in active label editor
                if self.label_edit.hasFocus() and self.label_edit.isEnabled():
                    pass  # let Qt handle Select All
                else:
                    c = self.canvas
                    c.set_view(0, c.total_duration)
                    c.render()
                    self._update_scrollbar()
                    event.accept()
                    return
            if key == Qt.Key.Key_E:
                # Toggle formant edit mode
                self.controls.edit_btn.toggle()
                event.accept()
                return
            if key == Qt.Key.Key_Z:
                # Undo
                if self.canvas.undo():
                    self.status.showMessage("Undo")
                    self._formants_dirty = True
                else:
                    self.status.showMessage("Nothing to undo")
                event.accept()
                return
            if key == Qt.Key.Key_Y:
                # Redo
                if self.canvas.redo():
                    self.status.showMessage("Redo")
                    self._formants_dirty = True
                else:
                    self.status.showMessage("Nothing to redo")
                event.accept()
                return

        # Ctrl+arrows navigate the annotation: left/right step along the
        # active tier, up/down move between tiers carrying the selection.
        # Ctrl rather than the bare arrows because selecting a segment focuses
        # the label editor, and there the bare arrows belong to the text --
        # which is what left the older bare-arrow binding unreachable.
        if (ctrl and key in (Qt.Key.Key_Left, Qt.Key.Key_Right,
                             Qt.Key.Key_Up, Qt.Key.Key_Down)
                and self.canvas.textgrid_data is not None):
            c = self.canvas
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                name = c.step_active_tier(-1 if key == Qt.Key.Key_Up else 1)
                if name is not None:
                    self._update_scrollbar()
                    c.focus_label_for_selection(c._active_tier)
                    self.status.showMessage(f"Active tier: {name}")
                    event.accept()
                    return
            else:
                iv = c.step_selection(-1 if key == Qt.Key.Key_Left else 1)
                if iv is not None:
                    self._update_scrollbar()
                    c.focus_label_for_selection(c._active_tier)
                    label = iv.text.strip() or "(empty)"
                    self.status.showMessage(
                        f"{label}    {iv.xmin:.3f}–{iv.xmax:.3f} s "
                        f"({(iv.xmax - iv.xmin) * 1000:.0f} ms)")
                    event.accept()
                    return

        # Escape — stop playback, clear selection, defocus label editor
        if key == Qt.Key.Key_Escape:
            if self.canvas._playback_playing:
                self.canvas.stop_playback()
                self.status.showMessage("Playback stopped")
                event.accept()
                return
            if (self.canvas._selected_boundary is not None
                    or self.canvas._selected_interval is not None
                    or self.canvas._selection_start is not None):
                self.canvas._clear_selection()
                self.label_edit.clearFocus()
                self.canvas._draw_selection_overlay()
                self.status.showMessage("Selection cleared")
                event.accept()
                return

        # Enter/Return — add boundary at hover (or click) position on active tier
        # If a selection region exists, create boundaries at both ends.
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not self.label_edit.hasFocus():
                c = self.canvas
                if (c._active_tier is not None
                        and c.textgrid_data is not None):
                    # Selection region → two boundaries
                    if (c._selection_start is not None
                            and c._selection_end is not None
                            and c._selection_start != c._selection_end):
                        added = 0
                        for bt in (c._selection_start, c._selection_end):
                            if c._add_boundary(c._active_tier, bt):
                                added += 1
                        if added:
                            self._textgrid_dirty = True
                            mid = (c._selection_start + c._selection_end) / 2
                            c._select_interval(c._active_tier, mid)
                            c.render()
                            self.status.showMessage(
                                f"{added} boundar{'ies' if added > 1 else 'y'} added"
                            )
                        else:
                            self.status.showMessage("Cannot add boundaries here")
                    else:
                        # Single cursor position
                        boundary_time = c._hover_time or c._click_time
                        if boundary_time is not None:
                            if c._add_boundary(c._active_tier, boundary_time):
                                self._textgrid_dirty = True
                                c._select_interval(c._active_tier, boundary_time)
                                c.render()
                                # Auto-focus label edit so user can type immediately
                                if (c._label_edit is not None
                                        and c._label_edit.isEnabled()):
                                    c._label_edit.setFocus()
                                    tier = c.textgrid_data.tiers[c._active_tier]
                                    if tier.tier_class == "TextTier":
                                        c._label_edit.deselect()
                                        c._label_edit.setCursorPosition(
                                            len(c._label_edit.text()))
                                self.status.showMessage("Boundary added")
                            else:
                                self.status.showMessage("Cannot add boundary here")
                event.accept()
                return

        # Delete — remove selected boundary or point
        if key == Qt.Key.Key_Delete:
            if self.canvas._selected_boundary is not None:
                tier_idx, bt = self.canvas._selected_boundary
                if self.canvas._delete_boundary(tier_idx, bt):
                    self._textgrid_dirty = True
                    self.canvas._selected_boundary = None
                    self.canvas.render()
                    self.status.showMessage("Boundary deleted")
                else:
                    self.status.showMessage("Cannot delete tier start/end boundary")
                event.accept()
                return
            # Delete selected point on a TextTier
            if self.canvas._selected_interval is not None:
                tier_idx, pt_idx = self.canvas._selected_interval
                tier = self.canvas.textgrid_data.tiers[tier_idx]
                if tier.tier_class == "TextTier" and 0 <= pt_idx < len(tier.points):
                    tier.points.pop(pt_idx)
                    self._textgrid_dirty = True
                    self.canvas._selected_interval = None
                    if self.canvas._label_edit is not None:
                        self.canvas._label_edit.setEnabled(False)
                        self.canvas._label_edit.clear()
                    self.canvas.render()
                    self.status.showMessage("Point deleted")
                    event.accept()
                    return

        # F key — toggle formant visibility
        if key == Qt.Key.Key_F and not event.modifiers():
            checked = not self.controls.show_formants_cb.isChecked()
            self.controls.show_formants_cb.setChecked(checked)
            self.status.showMessage(
                "Formants visible" if checked else "Formants hidden (press F to show)"
            )
            event.accept()
            return

        super().keyPressEvent(event)

    # -------------------------------------------------------------------
    # File operations
    # -------------------------------------------------------------------

    def _check_unsaved_changes(self):
        """Check for unsaved formant/TextGrid edits. Returns True if OK to proceed."""
        unsaved = []
        if self._formants_dirty:
            unsaved.append("formants")
        if self._textgrid_dirty:
            unsaved.append("TextGrid")
        if not unsaved:
            return True
        reply = QMessageBox.question(
            self,
            "Unsaved Changes",
            f"You have unsaved {' and '.join(unsaved)} changes.\n\n"
            "Do you want to save before opening a new file?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Save:
            if self._formants_dirty:
                self.save_formants()
            if self._textgrid_dirty:
                self.save_textgrid()
            return True
        elif reply == QMessageBox.StandardButton.Discard:
            return True
        else:  # Cancel
            return False

    def open_file(self):
        if not self._check_unsaved_changes():
            return

        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "",
            "Audio Files (*.wav *.WAV *.aiff *.AIFF *.mp3);;All Files (*)"
        )
        if filepath:
            self.open_audio(filepath)

    def open_audio(self, filepath, textgrid_path=None):
        """Open the recording at *filepath*, replacing whatever is open.

        Its TextGrid is *textgrid_path* when given; otherwise one with the
        same base name beside the recording, or the user is asked.  Unsaved
        work is the caller's to protect.  Returns whether the recording
        loaded.
        """
        # The previous file's TextGrid does not match the new audio; if the
        # user later skips the TextGrid prompt, no stale tiers must remain.
        self._close_annotation()
        try:
            self._load_recording(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load file:\n{e}")
            self.status.showMessage("Error loading file")
            return False

        if textgrid_path is None:
            base = os.path.splitext(filepath)[0]
            textgrid_path = next(
                (base + ext for ext in (".TextGrid", ".textgrid")
                 if os.path.exists(base + ext)), None)
        if textgrid_path is not None:
            self.load_textgrid(textgrid_path)
        else:
            self._prompt_textgrid_choice()
        return True

    def open_textgrid_alone(self, path):
        """Open the TextGrid at *path* with no recording, closing any open.

        The annotation can be read, navigated and relabelled; what needs the
        sound -- the spectrogram, formants, playback -- waits until a
        recording is attached (:meth:`attach_recording`).  Unsaved work is
        the caller's to protect.  Returns whether the TextGrid loaded.
        """
        try:
            tg = TextGrid.from_file(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load TextGrid:\n{e}")
            return False
        self._close_annotation()
        c = self.canvas
        c.sound = None
        c.spectrogram_data = None
        c.formant_data = None
        self._filepath = None
        c._filepath = path
        self._formants_path = None
        self._formants_dirty = False
        c.total_duration = tg.xmax
        c.view_start, c.view_end = tg.xmin, tg.xmax
        self._apply_textgrid(tg, path, dirty=False)
        self._update_scrollbar()
        self.setWindowTitle(
            f"{self._app_title}  \u2014  {os.path.basename(path)} (no recording)")
        self.status.showMessage(
            f"TextGrid: {os.path.basename(path)} ({self._describe_tiers(tg)}) "
            "\u2014 no recording open")
        return True

    def attach_recording(self, filepath):
        """Open *filepath* as the recording for the TextGrid already open.

        Unlike :meth:`open_audio` the TextGrid stays, unsaved edits and all,
        and so does the view.  Returns whether the recording loaded.
        """
        c = self.canvas
        view = (c.view_start, c.view_end)
        try:
            self._load_recording(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load file:\n{e}")
            self.status.showMessage("Error loading file")
            return False
        if c.textgrid_data is not None:
            self._fit_textgrid_to_audio(c.textgrid_data, self._textgrid_path)
        start = max(0.0, min(view[0], c.total_duration))
        end = min(c.total_duration, view[1])
        if end > start:
            c.set_view(start, end)
        c.render()
        self._update_scrollbar()
        return True

    def _choose_recording_for_textgrid(self):
        """File menu: pick the recording that belongs to the open TextGrid."""
        if self.canvas.textgrid_data is None:
            QMessageBox.information(
                self, "No TextGrid Open",
                "Open a TextGrid first; this adds its recording.")
            return
        start = self._recordings_dir or (
            os.path.dirname(self._textgrid_path) if self._textgrid_path
            else "")
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Recording for TextGrid", start,
            "Audio Files (*.wav *.WAV *.aiff *.AIFF *.mp3);;All Files (*)")
        if not filepath:
            return
        self._recordings_dir = os.path.dirname(filepath)
        self.attach_recording(filepath)

    def _close_annotation(self):
        """Drop the open TextGrid and everything selected on it."""
        self._textgrid_path = None
        self._textgrid_dirty = False
        c = self.canvas
        c.textgrid_data = None
        c.hidden_tiers = set()
        c._active_tier = None
        c._clear_selection()
        c._click_time = None
        c._hover_time = None
        self._setup_tier_checkboxes()

    def _load_recording(self, filepath):
        """Load *filepath* as the recording, leaving the TextGrid alone.

        Raises whatever reading the sound raises; the caller reports it.
        """
        self._filepath = filepath
        self.canvas._filepath = filepath
        self._formants_path = None
        self._formants_dirty = False
        self.status.showMessage(f"Loading {os.path.basename(filepath)}...")
        QApplication.processEvents()

        self.canvas.load_sound(filepath)
        self._run_formant_analysis()
        self._update_scrollbar()
        self.canvas.render()
        self.setWindowTitle(
            f"{self._app_title}  \u2014  {os.path.basename(filepath)}"
        )
        self.status.showMessage(
            f"Loaded: {os.path.basename(filepath)} "
            f"({self.canvas.sound.duration:.2f}s, "
            f"{int(self.canvas.sound.sampling_frequency)} Hz)"
        )
        self._offer_saved_formants(filepath)

    def _offer_saved_formants(self, filepath):
        """Offer the .formants file saved beside *filepath*, if there is one."""
        fmt_path = os.path.splitext(filepath)[0] + ".formants"
        if not os.path.exists(fmt_path):
            return
        reply = QMessageBox.question(
            self, "Load saved formants?",
            f"Found saved formant data:\n{os.path.basename(fmt_path)}\n\nLoad it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.canvas.formant_data = FormantData.load(fmt_path)
            self._formants_path = fmt_path
            self.canvas.render()
            self.status.showMessage(
                f"Loaded formants from {os.path.basename(fmt_path)}"
            )

    def save_formants(self):
        if self.canvas.formant_data is None:
            self.status.showMessage("Nothing to save")
            return

        if self._formants_path:
            fmt_path = self._formants_path
        else:
            # Default to audio directory if available, otherwise prompt
            if self._filepath:
                default = os.path.splitext(self._filepath)[0] + ".formants"
            else:
                default = ""
            fmt_path, _ = QFileDialog.getSaveFileName(
                self, "Save Formants", default,
                "Formant Files (*.formants);;All Files (*)"
            )
            if not fmt_path:
                return

        try:
            self.canvas.formant_data.save(fmt_path)
            self._formants_path = fmt_path
            self._formants_dirty = False
            self.status.showMessage(f"Saved: {os.path.basename(fmt_path)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save:\n{e}")

    def load_formants(self):
        start_dir = os.path.dirname(self._formants_path or self._filepath or "")
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Load Formant Data", start_dir,
            "Formant Files (*.formants);;All Files (*)"
        )
        if not filepath:
            return
        try:
            self.canvas.formant_data = FormantData.load(filepath)
            self._formants_path = filepath
            self.canvas.render()
            self.status.showMessage(f"Loaded: {os.path.basename(filepath)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load:\n{e}")

    def _apply_textgrid(self, tg, path, dirty):
        """Install *tg* as the current TextGrid and refresh the UI.

        *path* is the file it belongs to, or None when it has never been
        written; *dirty* marks it as having unsaved edits.
        """
        self.canvas.textgrid_data = tg
        self._textgrid_path = path
        self._textgrid_dirty = dirty
        self._setup_tier_checkboxes()
        self.canvas._setup_axes()
        self.canvas.render()

    def _describe_tiers(self, tg):
        """Summarise a TextGrid's tiers for the status bar."""
        n = len(tg.tiers)
        tier_desc = ", ".join(t.name for t in tg.tiers)
        return f"{n} tier{'s' if n != 1 else ''}: {tier_desc}"

    def _fit_textgrid_to_audio(self, tg, filepath):
        """Reconcile a freshly loaded TextGrid with the current sound's length.

        A grid whose domain is shorter than the audio, or longer but empty past
        the end, is adjusted silently.  When trimming would actually discard
        annotations the user chooses, since those labels are otherwise
        invisible — the view cannot scroll past the end of the sound — yet
        would still be written back on save and picked up by batch extraction.
        """
        if self.canvas.sound is None:
            return
        duration = self.canvas.sound.duration
        if abs(tg.xmax - duration) <= TIME_EPS:
            return

        lost = tg.items_beyond(duration) if tg.xmax > duration else 0
        if lost == 0:
            tg.fit_to_duration(duration)
            return

        audio_name = os.path.basename(self._filepath) if self._filepath else "the audio"
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle("TextGrid Longer Than Audio")
        msg.setText(
            f"{os.path.basename(filepath)} covers {tg.xmax:.3f} s, but "
            f"{audio_name} is only {duration:.3f} s long.\n\n"
            f"{lost} annotation{'s' if lost != 1 else ''} "
            f"{'lie' if lost != 1 else 'lies'} past the end of the audio. "
            "They cannot be seen or edited here, but would still be written "
            "back on save and picked up by batch extraction."
        )
        btn_trim = msg.addButton("Trim to Audio Length",
                                 QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("Keep As-Is", QMessageBox.ButtonRole.RejectRole)
        msg.setDefaultButton(btn_trim)
        msg.exec()

        if msg.clickedButton() is btn_trim:
            tg.fit_to_duration(duration)
            self._textgrid_dirty = True
            self.canvas.render()

    def load_textgrid(self, filepath=None):
        """Load a TextGrid file, optionally from a given path or via dialog.

        With no recording open the TextGrid opens on its own, its own span
        giving the time axis.
        """
        if filepath is None:
            start_dir = os.path.dirname(self._filepath) if self._filepath else ""
            filepath, _ = QFileDialog.getOpenFileName(
                self, "Load TextGrid", start_dir,
                "TextGrid Files (*.TextGrid *.textgrid);;All Files (*)"
            )
            if not filepath:
                return
        if self.canvas.sound is None:
            self.open_textgrid_alone(filepath)
            return

        try:
            tg = TextGrid.from_file(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load TextGrid:\n{e}")
            return

        self._apply_textgrid(tg, filepath, dirty=False)
        self._fit_textgrid_to_audio(tg, filepath)
        self.status.showMessage(
            f"TextGrid: {os.path.basename(filepath)} "
            f"({self._describe_tiers(tg)})"
        )

    def _default_textgrid_path(self):
        """The TextGrid path matching the open audio file, or ''."""
        if not self._filepath:
            return ""
        return os.path.splitext(self._filepath)[0] + ".TextGrid"

    def _textgrid_path_matches_audio(self):
        """True if the loaded TextGrid shares the audio file's base name.

        A mismatch means the grid came from some other recording's annotation,
        so saving over it would destroy that recording's work.
        """
        if not self._textgrid_path or not self._filepath:
            return True
        tg_base = os.path.splitext(os.path.basename(self._textgrid_path))[0]
        audio_base = os.path.splitext(os.path.basename(self._filepath))[0]
        return tg_base.lower() == audio_base.lower()

    def _resolve_textgrid_save_path(self, save_as):
        """Decide where to save the current TextGrid, or None if cancelled.

        Saves straight back to the loaded path only when it belongs to the open
        audio file.  Reusing another file's grid as a starting point is a normal
        workflow, so a mismatch offers a new name rather than quietly
        overwriting the source annotation.
        """
        if not save_as and self._textgrid_path:
            if self._textgrid_path_matches_audio():
                return self._textgrid_path

            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Icon.Warning)
            msg.setWindowTitle("TextGrid Name Does Not Match Audio")
            msg.setText(
                f"This TextGrid was loaded from "
                f"{os.path.basename(self._textgrid_path)}, but the open audio "
                f"file is {os.path.basename(self._filepath)}.\n\n"
                f"Overwriting would replace the annotation belonging to "
                f"{os.path.basename(self._textgrid_path)}."
            )
            btn_save_as = msg.addButton("Save As…",
                                        QMessageBox.ButtonRole.AcceptRole)
            btn_overwrite = msg.addButton("Overwrite",
                                          QMessageBox.ButtonRole.DestructiveRole)
            msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg.setDefaultButton(btn_save_as)
            msg.exec()

            clicked = msg.clickedButton()
            if clicked is btn_overwrite:
                return self._textgrid_path
            if clicked is not btn_save_as:
                return None

        default = self._textgrid_path if save_as else ""
        if not default:
            default = self._default_textgrid_path()
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save TextGrid", default,
            "TextGrid Files (*.TextGrid);;All Files (*)"
        )
        return save_path or None

    def save_textgrid(self, save_as=False):
        """Save the current TextGrid, prompting for a name where needed."""
        if self.canvas.textgrid_data is None:
            self.status.showMessage("No TextGrid to save")
            return

        save_path = self._resolve_textgrid_save_path(save_as)
        if not save_path:
            return

        try:
            self.canvas.textgrid_data.save(save_path)
            self._textgrid_path = save_path
            self._textgrid_dirty = False
            self.status.showMessage(f"Saved TextGrid: {os.path.basename(save_path)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save TextGrid:\n{e}")

    def _show_symbol_chart(self):
        """Show (or raise) the floating IPA / SAMPA symbol chart."""
        if self._symbol_chart_dialog is None:
            self._symbol_chart_dialog = _IPAChartDialog(self)
        self._symbol_chart_dialog.show()
        self._symbol_chart_dialog.raise_()
        self._symbol_chart_dialog.activateWindow()

    def _build_csv(self):
        """Launch the Build CSV wizard and run batch export."""
        wizard = BuildCSVWizard(self)
        if wizard.exec() != QDialog.DialogCode.Accepted:
            return

        # Only the name and class matter here — each file's tiers are looked
        # up fresh — so a tier need not appear in any one particular file.
        selected_tiers = [Tier(name, tc, 0, 0)
                          for name, tc in wizard.selected_tier_info]

        if not selected_tiers:
            QMessageBox.warning(self, "Error", "No valid tiers selected.")
            return

        audio_files = audio_files_in(wizard.audio_dir)
        if not audio_files:
            QMessageBox.warning(
                self, "Error",
                f"No audio files found in:\n{wizard.audio_dir}")
            return

        # Progress dialog
        progress = QProgressDialog(
            "Building CSV...", "Cancel", 0, len(audio_files), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        cancelled = False

        def on_progress(current, total, filename):
            nonlocal cancelled
            progress.setValue(current)
            progress.setLabelText(
                f"Processing {current + 1}/{total}: {filename}")
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True

        # Load IPA chart if categorisation is enabled
        cat_chart = None
        if wizard.categorise:
            try:
                cat_chart = _load_ipa_chart(_IPA_CHART_PATH)
            except Exception as e:
                QMessageBox.critical(
                    self, "Error",
                    f"Failed to load IPA chart:\n{e}")
                return

        auto_diphthong_candidates = {} if wizard.categorise else None
        unmatched_labels = set() if wizard.categorise else None
        skipped_files = []

        try:
            headers, rows = _build_csv_data(
                non_speech_labels=wizard.non_speech_labels,
                audio_dir=wizard.audio_dir,
                textgrid_dir=wizard.textgrid_dir,
                formants_dir=wizard.formants_dir,
                selected_tiers=selected_tiers,
                primary_tier_name=wizard.primary_tier_name,
                reconcile_allophone_tier=wizard.reconcile_allophone_tier,
                context_tier_name=wizard.context_tier_name,
                extract_formants=wizard.extract_formants,
                formant_mode=wizard.formant_mode,
                point_tier_name=wizard.point_tier_name,
                segment_tier_name=wizard.segment_tier_name,
                percentage_markers=wizard.percentage_markers,
                extract_durations=wizard.extract_durations,
                duration_tier_names=wizard.duration_tier_names,
                bounds_tier_names=wizard.bounds_tier_names,
                include_prev_segment=wizard.include_prev_segment,
                include_next_segment=wizard.include_next_segment,
                progress_callback=on_progress,
                include_point_times=wizard.include_point_times,
                time_step_ms=wizard.time_step_ms,
                extract_spectral=wizard.extract_spectral,
                spectral_markers=wizard.spectral_markers,
                spectral_tier_name=wizard.spectral_tier_name,
                spectral_window_mode=wizard.spectral_window_mode,
                spectral_w_prop=wizard.spectral_w_prop,
                spectral_window_ms=wizard.spectral_window_ms,
                spectral_min_window_ms=wizard.spectral_win_min_ms,
                spectral_win_max_ms=wizard.spectral_win_max_ms,
                spectral_window_type=wizard.spectral_window_type,
                spectral_estimator=wizard.spectral_estimator,
                spectral_mt_nw=wizard.spectral_mt_nw,
                spectral_mt_k=wizard.spectral_mt_k,
                extract_trajectory=wizard.extract_trajectory,
                traj_moments=wizard.traj_moments,
                traj_win_ms=wizard.traj_win_ms,
                traj_hop_ms=wizard.traj_hop_ms,
                traj_norm_points=wizard.traj_norm_points,
                traj_dct_coeffs=wizard.traj_dct_coeffs,
                traj_include_track=wizard.traj_include_track,
                spectral_highpass_hz=wizard.spectral_highpass_hz,
                spectral_preemph_hz=wizard.spectral_preemph_hz,
                band_low_hz=wizard.band_low_hz,
                band_high_hz=wizard.band_high_hz,
                ratio_low_band=wizard.ratio_low_band,
                ratio_high_band=wizard.ratio_high_band,
                categorise=wizard.categorise,
                cat_chart=cat_chart,
                cat_notation=wizard.cat_notation,
                cat_tier_names=wizard.cat_tier_names,
                cat_prev_segment=wizard.cat_prev_segment,
                cat_next_segment=wizard.cat_next_segment,
                cat_vowel_props=wizard.cat_vowel_props,
                cat_consonant_props=wizard.cat_consonant_props,
                auto_diphthong_candidates=auto_diphthong_candidates,
                unmatched_labels=unmatched_labels,
                skipped_files=skipped_files,
            )
        except Exception as e:
            progress.close()
            QMessageBox.critical(self, "Error", f"CSV build failed:\n{e}")
            return

        progress.close()

        if cancelled:
            self.status.showMessage("CSV export cancelled")
            return

        # Report files that produced no rows — a silent empty CSV cost the
        # user real debugging time when a TextGrid name didn't match.
        if skipped_files:
            msg = (f"{len(skipped_files)} audio file"
                   f"{'s' if len(skipped_files) != 1 else ''} skipped "
                   f"(no rows extracted):\n\n")
            for fname, reason in skipped_files[:20]:
                msg += f"  {fname} — {reason}\n"
            if len(skipped_files) > 20:
                msg += f"\n  ... and {len(skipped_files) - 20} more."
            msg += ("\nTextGrids must share the audio file's exact base "
                    "name (e.g. sound.wav ↔ sound.TextGrid).")
            QMessageBox.warning(self, "Files Skipped", msg)
            if not rows:
                self.status.showMessage(
                    "CSV export produced no rows — all files skipped")
                return

        # Which column-name prefixes the categorisation produced, and which
        # column holds the label each one classified. Main tiers read their
        # own label column; a flanking prefix IS its label column's name.
        cat_label_cols = _cat_label_columns(
            headers, wizard.cat_tier_names,
            wizard.context_tier_name or wizard.primary_tier_name,
            wizard.cat_prev_segment, wizard.cat_next_segment)
        cat_prefixes = list(wizard.cat_tier_names) + [
            pfx for pfx, _ in cat_label_cols
            if pfx not in wizard.cat_tier_names]

        # Diphthong review dialog
        if auto_diphthong_candidates:
            dlg = _DiphthongReviewDialog(auto_diphthong_candidates, self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                confirmed = dlg.confirmed()
                # Rejected diphthong labels → mark their cells as unmatched
                rejected = set(auto_diphthong_candidates) - confirmed
                if rejected:
                    _reclassify_rejected_diphthongs(
                        headers, rows, cat_label_cols, rejected)

        # Filter empty columns (categorisation columns only)
        if wizard.categorise and rows:
            non_empty_cols = set()
            # Always keep non-categorisation columns
            cat_start = None
            for i, h in enumerate(headers):
                for tn in cat_prefixes:
                    if h.startswith(f"{tn}_"):
                        if cat_start is None:
                            cat_start = i
                        break
                else:
                    non_empty_cols.add(i)
            # Check which cat columns have data
            if cat_start is not None:
                for row in rows:
                    for i in range(cat_start, len(headers)):
                        if i < len(row) and row[i]:
                            non_empty_cols.add(i)
                keep = sorted(non_empty_cols)
                headers = [headers[i] for i in keep]
                rows = [[row[i] if i < len(row) else "" for i in keep]
                        for row in rows]

        # Report unmatched labels
        if unmatched_labels:
            items = sorted(unmatched_labels)
            msg = "The following labels could not be classified:\n\n"
            for tn, lbl in items[:50]:  # cap at 50 to avoid huge dialog
                msg += f"  [{tn}] {lbl}\n"
            if len(items) > 50:
                msg += f"\n  ... and {len(items) - 50} more."
            QMessageBox.information(self, "Unmatched Labels", msg)

        self._save_csv_result(headers, rows, wizard)

    def _save_csv_result(self, headers, rows, wizard):
        """Ask where to put the finished CSV and write it there.

        The extraction that produced these rows is the expensive part, so a
        write that fails is recoverable: the rows are held and another name
        asked for.
        """
        # Splitting spectral data per acoustic segment multiplies the columns,
        # and the header has to cover the busiest row in the corpus, so say so
        # before writing something unwieldy.
        if len(headers) > WIDE_CSV_COLUMNS:
            reply = QMessageBox.question(
                self, "Wide CSV",
                f"This export has {len(headers)} columns across "
                f"{len(rows)} rows.\n\nWrite it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes)
            if reply != QMessageBox.StandardButton.Yes:
                self.status.showMessage("CSV export cancelled")
                return

        # The extraction is the expensive part, so a write that fails — most
        # often because the file is open in a spreadsheet — asks for another
        # name rather than discarding the rows and making the user run it all
        # again.
        default_name = os.path.join(wizard.audio_dir, "acoustic_data.csv")
        while True:
            save_path, _ = QFileDialog.getSaveFileName(
                self, "Save CSV", default_name,
                "CSV Files (*.csv);;All Files (*)")
            if not save_path:
                self.status.showMessage(
                    f"CSV not saved — {len(rows)} rows discarded")
                return

            try:
                with open(save_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(headers)
                    writer.writerows(rows)
            except OSError as e:
                hint = ""
                if getattr(e, "errno", None) in (errno.EACCES, errno.EBUSY):
                    hint = ("\n\nIt may be open in another program — close it, "
                            "or choose a different name.")
                reply = QMessageBox.warning(
                    self, "Could Not Write CSV",
                    f"{os.path.basename(save_path)} could not be written:\n"
                    f"{e}{hint}\n\nTry another name?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes)
                if reply != QMessageBox.StandardButton.Yes:
                    self.status.showMessage(
                        f"CSV not saved — {len(rows)} rows discarded")
                    return
                default_name = save_path
                continue

            # Name the sidecar in the status line: it lands beside the
            # CSV, and saying so is what tells the user to carry the two
            # files together.
            side_path = self._write_provenance_sidecar(
                save_path, wizard, len(rows))
            side_note = (f" + {os.path.basename(side_path)}"
                         if side_path else "")
            self.status.showMessage(
                f"CSV exported: {len(rows)} rows, {len(headers)} columns → "
                f"{os.path.basename(save_path)}{side_note}")
            return

    def _write_provenance_sidecar(self, csv_path, wizard, n_rows):
        """Write a JSON sidecar recording the resolved run configuration.

        Reproducibility record next to every CSV: which tiers drove the
        extraction and the exact spectral/formant settings used. Written
        beside the CSV, as ``<name>.provenance.json`` — so a CSV copied
        or moved on its own leaves its provenance behind.

        Returns the sidecar path, or None if it could not be written; a
        failure is reported to the user but never fails the export.
        """
        try:
            side = {
                "tool": "FormantStudio",
                "csv_file": os.path.basename(csv_path),
                "n_rows": n_rows,
                "primary_tier": wizard.primary_tier_name,
                "selected_tiers": wizard.selected_tier_info,
                "missing_value": "(empty cell)",
                "formants": {
                    "extract": wizard.extract_formants,
                    "mode": wizard.formant_mode,
                    "point_tier": wizard.point_tier_name,
                    "segment_tier": wizard.segment_tier_name,
                    "sampling_mode": wizard.sampling_mode,
                    "percentage_markers": wizard.percentage_markers,
                    "time_step_ms": wizard.time_step_ms,
                } if wizard.extract_formants else None,
                "durations": {
                    "tiers": wizard.duration_tier_names,
                    "bounds_tiers": wizard.bounds_tier_names,
                } if wizard.extract_durations else None,
                "reconciliation": {
                    "expected_tier": wizard.primary_tier_name,
                    "produced_tier": wizard.reconcile_allophone_tier,
                } if wizard.reconcile_allophone_tier else None,
                "segment_context": {
                    "tier": (wizard.context_tier_name
                             or wizard.primary_tier_name),
                    "preceding": wizard.include_prev_segment,
                    "following": wizard.include_next_segment,
                },
                "categorisation": {
                    "notation": wizard.cat_notation,
                    "tiers": list(wizard.cat_tier_names),
                    "preceding": wizard.cat_prev_segment,
                    "following": wizard.cat_next_segment,
                } if wizard.categorise else None,
                "spectral": {
                    "segment_tier": wizard.spectral_tier_name,
                    "markers_pct": wizard.spectral_markers,
                    "window_mode": wizard.spectral_window_mode,
                    "w_prop": wizard.spectral_w_prop,
                    "fixed_window_ms": wizard.spectral_window_ms,
                    "win_min_ms": wizard.spectral_win_min_ms,
                    "win_max_ms": wizard.spectral_win_max_ms,
                    "window_shape": wizard.spectral_window_type,
                    "estimator": wizard.spectral_estimator,
                    "mt_nw": wizard.spectral_mt_nw,
                    "mt_k": wizard.spectral_mt_k,
                    "analysis_band_hz": [wizard.band_low_hz,
                                         wizard.band_high_hz],
                    "band_ratio_low_hz": list(wizard.ratio_low_band),
                    "band_ratio_high_hz": list(wizard.ratio_high_band),
                    "band_ratio_units": "dB, 10*log10(P_high / P_low)",
                    "flatness": "Wiener entropy over the analysis band: "
                                "geometric / arithmetic mean power, 0-1",
                    "hblevel": "level of the band-ratio high band, "
                               "dB re 20 uPa",
                    "hbrel": "hblevel - speech_level_db of the same file",
                    "moment_power": SPECTRAL_MOMENT_POWER,
                    "kurtosis": "excess (Gaussian = 0)",
                } if wizard.extract_spectral else None,
                "trajectory": {
                    "moments": wizard.traj_moments,
                    "window_ms": wizard.traj_win_ms,
                    "hop_ms": wizard.traj_hop_ms,
                    "norm_points": wizard.traj_norm_points,
                    "dct_coeffs": wizard.traj_dct_coeffs,
                    "dct_norm": TRAJ_DCT_NORM,
                    "include_track": wizard.traj_include_track,
                    "frame_inset": "window_ms / 2 at each segment edge",
                } if wizard.extract_trajectory else None,
                # What the moments and trajectories both see: filters run
                # once over each whole file, before any window or taper.
                "signal": {
                    "highpass_hz": wizard.spectral_highpass_hz,
                    "pre_emphasis_from_hz": wizard.spectral_preemph_hz,
                    "pre_emphasis": "y[n] = x[n] - alpha*x[n-1], "
                                    "alpha = exp(-2*pi*from_hz/fs), "
                                    "no rescaling; 0 = off",
                    "pre_emphasis_alpha_column": "pre_emphasis_alpha",
                    "order": "high-pass, then pre-emphasis",
                } if (wizard.extract_spectral
                      or wizard.extract_trajectory) else None,
                "file_signal": {
                    "columns": list(FILE_SIGNAL_COLUMNS),
                    "speech_level_db": "mean power of the speech-active "
                                       "LTAS frames (the hf_cutoff gate), "
                                       "dB re 20 uPa, unfiltered signal",
                    "clipped_pct": "percent of samples in runs of >= "
                                   f"{CLIP_MIN_RUN} at >= "
                                   f"{CLIP_PEAK_TOLERANCE:g} x the file's "
                                   "own peak, one sign, all channels",
                } if (wizard.extract_spectral
                      or wizard.extract_trajectory) else None,
                "hf_cutoff": {
                    "column": "hf_cutoff_hz",
                    "scope": "one value per audio file, repeated per row",
                    "ltas": f"Welch, {HF_LTAS_WINDOW}-sample Hann frames, "
                            "50% overlap",
                    "frames": "speech-active only — frames within "
                              f"{HF_SPEECH_ACTIVE_DB:g} dB of the loudest",
                    "smoothing_hz": HF_SMOOTH_HZ,
                    "noise_floor": "minimum of the smoothed LTAS above "
                                   f"{HF_NOISE_FLOOR_FROM_HZ:g} Hz",
                    "criterion": "highest frequency clearing that floor by "
                                 f"{HF_CUTOFF_MARGIN_DB:g} dB",
                    "measured_on": "the unfiltered signal, before any "
                                   "spectral high-pass",
                } if (wizard.extract_spectral
                      or wizard.extract_trajectory) else None,
            }
            side_path = os.path.splitext(csv_path)[0] + ".provenance.json"
            with open(side_path, "w", encoding="utf-8") as fh:
                json.dump(side, fh, indent=2)
        except Exception as e:
            # Never abort the export over the sidecar: the rows are the
            # expensive part and they are already on disk. But do not
            # fail in silence either — a reader that finds no sidecar
            # cannot tell a run that predates the feature from one whose
            # write broke, so the loss is said out loud while the run is
            # still in front of the person who made it.
            QMessageBox.warning(
                self, "Provenance Sidecar Not Written",
                "The CSV was saved, but the provenance record could not "
                f"be written beside it:\n{e}\n\nThe CSV itself is "
                "complete — nothing reads the sidecar during an export. "
                "Re-running the export writes it again.")
            return None
        return side_path

    def _setup_tier_checkboxes(self, preserve_hidden=False):
        """Populate tier visibility checkboxes for the current TextGrid.

        *preserve_hidden* keeps the current hidden-tier set (e.g. after a
        rename); otherwise it resets, as when loading a new TextGrid.
        """
        tg = self.canvas.textgrid_data
        if tg is None:
            self.controls.populate_tier_checkboxes([], set())
            return
        names = [t.name for t in tg.tiers]
        if not preserve_hidden:
            self.canvas.hidden_tiers = set()
        self.controls.populate_tier_checkboxes(names, self.canvas.hidden_tiers)
        # Connect signals
        for i, cb in enumerate(self.controls._tier_checkboxes):
            cb.toggled.connect(lambda checked, idx=i: self._on_tier_visibility_toggled(idx, checked))

    def _on_tier_visibility_toggled(self, tier_idx, checked):
        """Toggle tier visibility and rebuild axes."""
        if checked:
            self.canvas.hidden_tiers.discard(tier_idx)
        else:
            self.canvas.hidden_tiers.add(tier_idx)
        self.canvas._setup_axes()
        self.canvas.render()

    def _prompt_textgrid_choice(self):
        """When no matching TextGrid is found, let the user create or load one."""
        msg = QMessageBox(self)
        msg.setWindowTitle("No TextGrid Found")
        msg.setText(
            "No TextGrid was found for this audio file.\n\n"
            "Would you like to create a new TextGrid, start from a template, "
            "or load an existing one?"
        )
        btn_create = msg.addButton("Create New", QMessageBox.ButtonRole.AcceptRole)
        btn_template = msg.addButton("From Template…",
                                     QMessageBox.ButtonRole.ActionRole)
        btn_load = msg.addButton("Load Existing…", QMessageBox.ButtonRole.ActionRole)
        msg.addButton("Skip", QMessageBox.ButtonRole.RejectRole)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is btn_create:
            self._create_textgrid_from_menu()
        elif clicked is btn_template:
            self._new_textgrid_from_template()
        elif clicked is btn_load:
            self.load_textgrid()

    def _create_textgrid_from_menu(self):
        """File > Create TextGrid — show the creation dialog and apply."""
        if self.canvas.sound is None:
            self.status.showMessage("Open a WAV file first")
            return
        dlg = CreateTextGridDialog(self.canvas.sound.duration, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        tg = dlg.get_textgrid()
        self._apply_textgrid(tg, path=None, dirty=True)
        self.status.showMessage(f"Created TextGrid ({self._describe_tiers(tg)})")

    def _new_textgrid_from_template(self):
        """File > New TextGrid from Template — reuse another grid's structure.

        Templates are ordinary TextGrid files, so any annotation can serve as
        one and "Save TextGrid As…" is all it takes to make one. The result is
        left unsaved and unnamed so the first save prompts for a filename
        rather than writing back over the template.
        """
        if self.canvas.sound is None:
            self.status.showMessage("Open a WAV file first")
            return

        start_dir = ""
        if self._template_path:
            start_dir = os.path.dirname(self._template_path)
        elif self._filepath:
            start_dir = os.path.dirname(self._filepath)
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select TextGrid Template", start_dir,
            "TextGrid Files (*.TextGrid *.textgrid);;All Files (*)"
        )
        if not filepath:
            return

        try:
            template = TextGrid.from_file(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load template:\n{e}")
            return

        duration = self.canvas.sound.duration
        has_labels = any(
            any(iv.text for iv in tier.intervals) or bool(tier.points)
            for tier in template.tiers
        )
        mode = TemplateOptionsDialog.TIERS_ONLY
        tier_name = None
        if has_labels:
            dlg = TemplateOptionsDialog(
                template, os.path.basename(filepath), duration, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            mode, tier_name = dlg.mode(), dlg.tier_name()

        note = ""
        if mode == TemplateOptionsDialog.ALIGNED:
            tg, note = self._align_template(template, tier_name, duration)
            if tg is None:
                return
        else:
            tg = TextGrid.from_template(
                template, duration,
                copy_labels=(mode == TemplateOptionsDialog.SCALED))
            note = ("labels scaled" if mode == TemplateOptionsDialog.SCALED
                    else "tiers only")

        self._template_path = filepath
        self._apply_textgrid(tg, path=None, dirty=True)
        self.status.showMessage(
            f"New TextGrid from {os.path.basename(filepath)} ({note}; "
            f"{self._describe_tiers(tg)}) — unsaved, please check"
        )

    def _check_annotation(self):
        """Read a phoneme tier against an allophone tier and report on it.

        Everything downstream assumes the two tiers share their boundaries, and
        a single dragged boundary breaks that silently, so it is worth being
        able to ask.
        """
        tg = self.canvas.textgrid_data
        if tg is None:
            self.status.showMessage("No TextGrid loaded")
            return
        names = [t.name for t in tg.tiers if t.tier_class == "IntervalTier"]
        if len(names) < 2:
            QMessageBox.information(
                self, "Check Annotation",
                "Two interval tiers are needed: one for the expected sounds "
                "and one for what was produced.")
            return

        dlg = TierPairDialog(names, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        phoneme_name, allophone_name = dlg.tier_names()

        def spans(name):
            tier = next(t for t in tg.tiers if t.name == name)
            return [(iv.xmin, iv.xmax, iv.text) for iv in tier.intervals]

        phonemes, allophones = spans(phoneme_name), spans(allophone_name)
        empty = self._corpus_non_speech()
        problems = divergence.validate(phonemes, allophones, empty)

        if problems:
            shown = "\n".join(f"  • {p}" for p in problems[:12])
            if len(problems) > 12:
                shown += f"\n  … and {len(problems) - 12} more"
            QMessageBox.warning(
                self, "Check Annotation",
                f"{len(problems)} problem(s) found between "
                f"'{phoneme_name}' and '{allophone_name}':\n\n{shown}")
            self.status.showMessage(
                f"Annotation check: {len(problems)} problem(s)")
            return

        counts = divergence.summarise(
            divergence.resolve(phonemes, allophones, empty))
        order = [divergence.MATCH, divergence.SUBSTITUTION,
                 divergence.INSERTION, divergence.DELETION,
                 divergence.NOT_ANALYSED, divergence.UNANNOTATED]
        lines = [f"  {k}: {counts[k]}" for k in order if counts.get(k)]
        QMessageBox.information(
            self, "Check Annotation",
            f"'{phoneme_name}' and '{allophone_name}' are consistent.\n\n"
            + "\n".join(lines))
        self.status.showMessage(
            "Annotation check: no problems — "
            + ", ".join(f"{k} {counts[k]}" for k in order if counts.get(k)))

    def _check_label_files(self):
        """Check a whole folder of TextGrids, rather than the open one.

        Opens on the folder of the loaded TextGrid when there is one, since
        that is almost always the corpus about to be exported.
        """
        if self._label_check_dialog is None:
            start = (os.path.dirname(self._textgrid_path)
                     if self._textgrid_path else "")
            self._label_check_dialog = _LabelCheckDialog(start, parent=self)
            self._label_check_dialog.open_requested.connect(self._open_issue)
            self._label_check_dialog.files_changed.connect(
                self._on_files_fixed)
        self._label_check_dialog.show()
        self._label_check_dialog.raise_()
        self._label_check_dialog.activateWindow()

    def _open_issue(self, textgrid_path, tier_name, index, audio_dir=""):
        """Show a Label Check issue, opening its file if need be.

        The recording comes too when it can be found (see :meth:`_audio_for`)
        and otherwise the TextGrid opens alone, with the recording one menu
        item away.  The file already open is navigated rather than reloaded,
        so edits in progress survive moving between its issues -- though a
        recording found for it since is attached.
        """
        if self._is_open_textgrid(textgrid_path):
            if self.canvas.sound is None:
                audio = self._audio_for(textgrid_path, audio_dir)
                if audio:
                    self.attach_recording(audio)
        else:
            if not self._check_unsaved_changes():
                return
            audio = self._audio_for(textgrid_path, audio_dir)
            opened = (self.open_audio(audio, textgrid_path=textgrid_path)
                      if audio else self.open_textgrid_alone(textgrid_path))
            if not opened:
                return
        if not self.canvas.show_item(tier_name, index):
            self.status.showMessage(
                f"Could not find item {index + 1} on tier '{tier_name}': "
                "the file may have changed since the check ran")
            return
        self.canvas.render()
        self._update_scrollbar()
        self.raise_()
        self.activateWindow()
        self.canvas.focus_label_for_selection(self.canvas._active_tier)
        if self.canvas.sound is None:
            self.status.showMessage(
                "No recording found for this TextGrid \u2014 "
                "File \u2192 Open Recording for TextGrid\u2026 to add it")

    def _corpus_non_speech(self):
        """The open TextGrid's corpus non-speech labels, or the defaults.

        An unreadable profile falls back to the defaults here: a single-file
        check is advisory, and Label Check reports the broken file.
        """
        if self._textgrid_path:
            try:
                return CorpusProfile.for_folder(
                    os.path.dirname(self._textgrid_path)).non_speech_labels
            except ProfileError:
                pass
        return corpus_profile.DEFAULT_NON_SPEECH

    def _is_open_textgrid(self, path):
        """Whether *path* is the TextGrid open now."""
        if not self._textgrid_path:
            return False
        same = os.path.normcase(os.path.abspath(self._textgrid_path))
        return same == os.path.normcase(os.path.abspath(path))

    def _audio_for(self, textgrid_path, audio_dir=""):
        """The recording for *textgrid_path*, or None when it is not found.

        Looked for in *audio_dir* (the folder Label Check was told holds the
        recordings), then beside the TextGrid, then in the folder a
        recording was last opened from for a TextGrid -- so a corpus that
        keeps its audio apart needs pointing at only once.
        """
        base = os.path.splitext(os.path.basename(textgrid_path))[0]
        for folder in (audio_dir, os.path.dirname(textgrid_path),
                       self._recordings_dir):
            found = folder and find_audio(folder, base)
            if found:
                return found
        return None

    def _on_files_fixed(self, paths):
        """Keep the editor in step with fixes written by Label Check."""
        if not any(self._is_open_textgrid(p) for p in paths):
            return
        if self._textgrid_dirty:
            QMessageBox.warning(
                self, "TextGrid Changed on Disk",
                "Label Check has just fixed the TextGrid that is open here, "
                "but this window also has unsaved edits to it. Saving now "
                "would overwrite those fixes; reload it (Load TextGrid) to "
                "pick them up, at the cost of the unsaved edits.")
            return
        self.load_textgrid(self._textgrid_path)
        self.status.showMessage("Reloaded the TextGrid with Label Check's fixes")

    def _align_template(self, template, tier_name, duration):
        """Warp *template* onto the open recording using its acoustics.

        Returns (TextGrid, status note), or (None, "") if the user cancelled
        after an alignment failure.
        """
        tier = next((t for t in template.tiers if t.name == tier_name), None)
        if tier is None or not tier.intervals:
            QMessageBox.warning(self, "Cannot Align",
                                f"Tier '{tier_name}' has no intervals to align.")
            return None, ""

        intervals = [(iv.xmin, iv.xmax, iv.text) for iv in tier.intervals]

        # Label alphabets vary between annotation conventions; say so rather
        # than quietly guessing a class for symbols we do not recognise.
        unknown = phone_aligner.unrecognised_labels(
            [lab for _, _, lab in intervals])
        if unknown:
            shown = ", ".join(unknown[:8]) + ("…" if len(unknown) > 8 else "")
            reply = QMessageBox.question(
                self, "Unfamiliar Phone Symbols",
                f"{len(unknown)} label(s) on '{tier.name}' were not "
                f"recognised as phone symbols:\n\n{shown}\n\n"
                "They will be treated as vowels, which may place their "
                "boundaries poorly. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes)
            if reply != QMessageBox.StandardButton.Yes:
                return None, ""

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.status.showMessage(
            f"Aligning {len(intervals)} labels from '{tier_name}'...")
        QApplication.processEvents()
        try:
            warp = phone_aligner.align_tier(intervals, self.canvas.sound)
            tg = phone_aligner.warp_textgrid(template, warp, duration)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            reply = QMessageBox.question(
                self, "Alignment Failed",
                f"Could not align to the acoustics:\n{e}\n\n"
                "Scale the labels to fit instead?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes)
            if reply != QMessageBox.StandardButton.Yes:
                return None, ""
            return (TextGrid.from_template(template, duration, copy_labels=True),
                    "alignment failed, labels scaled")
        QApplication.restoreOverrideCursor()

        spoken = sum(1 for _, _, lab in intervals
                     if not phone_aligner.is_pause(lab))
        return tg, f"aligned on '{tier_name}', {spoken} phones"

    def _insert_tier(self, new_tier, pos):
        """Insert *new_tier* at *pos*, fixing active/hidden indices and UI."""
        tg = self.canvas.textgrid_data
        tg.tiers.insert(pos, new_tier)
        if (self.canvas._active_tier is not None
                and pos <= self.canvas._active_tier):
            self.canvas._active_tier += 1
        self.canvas.hidden_tiers = {
            h + 1 if h >= pos else h for h in self.canvas.hidden_tiers}
        self._textgrid_dirty = True
        self._setup_tier_checkboxes(preserve_hidden=True)
        self.canvas._setup_axes()
        self.canvas.render()

    def _add_tier_to_textgrid(self):
        """Show AddTierDialog and insert a new tier into the current TextGrid."""
        tg = self.canvas.textgrid_data
        if tg is None:
            self.status.showMessage("No TextGrid loaded")
            return
        dlg = AddTierDialog(tg, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_tier = dlg.get_tier()
            self._insert_tier(new_tier, dlg.get_position())
            self.status.showMessage(f"Added tier \"{new_tier.name}\"")

    def _duplicate_tier_in_textgrid(self):
        """Copy an existing tier's contents into a new, renamed tier.

        Useful for building a tier that mostly mirrors another (e.g. an
        allophone tier seeded from the phoneme tier) — duplicate, rename,
        then edit only what differs instead of annotating from scratch.
        """
        tg = self.canvas.textgrid_data
        if tg is None or not tg.tiers:
            self.status.showMessage("No TextGrid loaded")
            return
        names = [f"{i + 1}. {t.name}" for i, t in enumerate(tg.tiers)]
        choice, ok = QInputDialog.getItem(
            self, "Duplicate Tier", "Tier to duplicate:", names, 0, False)
        if not ok:
            return
        src_idx = names.index(choice)
        src = tg.tiers[src_idx]
        new_name, ok = QInputDialog.getText(
            self, "Duplicate Tier", "New tier name:",
            text=f"{src.name}_copy")
        if not ok:
            return
        new_name = new_name.strip() or f"{src.name}_copy"
        self._insert_tier(src.copy(name=new_name), src_idx + 1)
        n = (len(src.intervals) if src.tier_class == "IntervalTier"
             else len(src.points))
        self.status.showMessage(
            f"Duplicated \"{src.name}\" → \"{new_name}\" ({n} items)")

    def _delete_tier_from_textgrid(self):
        """Show a tier selection dialog and delete the chosen tier."""
        tg = self.canvas.textgrid_data
        if tg is None:
            self.status.showMessage("No TextGrid loaded")
            return
        if len(tg.tiers) == 0:
            self.status.showMessage("TextGrid has no tiers to delete")
            return

        # Build list of tier names for selection
        tier_names = [f"{i + 1}. {t.name}" for i, t in enumerate(tg.tiers)]
        choice, ok = QInputDialog.getItem(
            self, "Delete Tier", "Select tier to delete:",
            tier_names, 0, False
        )
        if not ok:
            return

        tier_idx = tier_names.index(choice)
        tier_name = tg.tiers[tier_idx].name

        # Confirmation
        reply = QMessageBox.warning(
            self, "Delete Tier",
            f"This will delete tier \"{tier_name}\" and all its boundaries, "
            f"intervals, and labels.\n\nAre you sure?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Remove the tier
        tg.tiers.pop(tier_idx)
        self._textgrid_dirty = True

        # Adjust active tier
        if self.canvas._active_tier is not None:
            if tier_idx == self.canvas._active_tier:
                self.canvas._active_tier = 0 if len(tg.tiers) > 0 else None
            elif tier_idx < self.canvas._active_tier:
                self.canvas._active_tier -= 1

        # Shift hidden tier indices
        new_hidden = set()
        for h in self.canvas.hidden_tiers:
            if h == tier_idx:
                continue  # removed tier
            new_hidden.add(h - 1 if h > tier_idx else h)
        self.canvas.hidden_tiers = new_hidden

        # Clear any selection referencing the deleted tier
        self.canvas._selected_boundary = None
        self.canvas._selected_interval = None

        self._setup_tier_checkboxes()
        self.canvas._setup_axes()
        self.canvas.render()
        self.status.showMessage(f"Deleted tier \"{tier_name}\"")

    # -------------------------------------------------------------------
    # Formant analysis
    # -------------------------------------------------------------------

    def _run_formant_analysis(self):
        if self.canvas.sound is None:
            return

        ctrl = self.controls
        self.canvas.formant_data = extract_formants_from_praat(
            self.canvas.sound,
            max_formant=ctrl.max_formant_spin.value(),
            window_length=ctrl.window_length_spin.value(),
            pre_emphasis=ctrl.contrast_slider.value(),
            edge_padding=self.canvas.edge_padding,
        )

    def _reanalyse_formants(self):
        if self.canvas.sound is None:
            self.status.showMessage("No audio loaded")
            return

        self.status.showMessage("Re-analysing formants...")
        QApplication.processEvents()
        self._run_formant_analysis()
        self.canvas.render()
        n = self.controls.num_formants_combo.currentData()
        self.status.showMessage(
            f"Re-analysed: {self.canvas.formant_data.n_frames} frames, "
            f"F1–F{n}, time step = {self.canvas.formant_data.time_step*1000:.1f} ms"
        )

    # -------------------------------------------------------------------
    # Scrollbar
    # -------------------------------------------------------------------

    def _update_scrollbar(self):
        """Sync scrollbar range and position to the canvas view."""
        c = self.canvas
        if c.total_duration <= 0:
            return

        self._scrollbar_updating = True

        # Use milliseconds as scrollbar units
        total_ms = int(c.total_duration * 1000)
        view_ms = int(c.view_width * 1000)
        pos_ms = int(c.view_start * 1000)

        self.scrollbar.setRange(0, max(0, total_ms - view_ms))
        self.scrollbar.setPageStep(view_ms)
        self.scrollbar.setSingleStep(max(1, int(view_ms * 2 / 3)))
        self.scrollbar.setValue(pos_ms)

        self._scrollbar_updating = False

    def _on_scrollbar_changed(self, value):
        """Scrollbar dragged — pan the view."""
        if self._scrollbar_updating:
            return
        c = self.canvas
        new_start = value / 1000.0
        width = c.view_width
        c.set_view(new_start, new_start + width)
        c.request_render()  # immediate when idle, debounced in bursts

    def _scroll_backward(self):
        """Arrow button: scroll backward by 2/3 of visible window."""
        c = self.canvas
        if not c.has_timeline:
            return
        shift = c.view_width * 2 / 3
        new_start = max(0, c.view_start - shift)
        c.set_view(new_start, new_start + c.view_width)
        c.render()
        self._update_scrollbar()

    def _scroll_forward(self):
        """Arrow button: scroll forward by 2/3 of visible window."""
        c = self.canvas
        if not c.has_timeline:
            return
        shift = c.view_width * 2 / 3
        new_start = min(c.total_duration - c.view_width, c.view_start + shift)
        c.set_view(new_start, new_start + c.view_width)
        c.render()
        self._update_scrollbar()

    # -------------------------------------------------------------------
    # UI callbacks
    # -------------------------------------------------------------------

    def _on_spec_setting_changed(self):
        self.canvas.dynamic_range = self.controls.dynamic_range_slider.value()
        self.canvas.brightness = self.controls.brightness_slider.value()
        self.canvas._render_timer.start()  # debounced render

    def _on_spec_window_changed(self):
        """Spectrogram window length slider released — recompute spectrogram."""
        ms = self.controls.spec_window_slider.value()
        self.canvas.spec_window_length = ms / 1000.0
        self.canvas._compute_spectrogram()
        self.canvas.render()

    def _on_max_freq_changed(self, val):
        self.canvas.max_freq = val
        self._max_freq_timer.start()  # debounced recompute

    def _do_max_freq_update(self):
        self.canvas._compute_spectrogram()
        self.canvas.render()

    def _on_show_formants_toggled(self, checked):
        self.canvas.show_formants = checked
        self.canvas.render()

    def _reset_spec_defaults(self):
        """Reset Spectrogram Display settings to defaults."""
        ctrl = self.controls
        ctrl.dynamic_range_slider.setValue(int(DEFAULT_DYNAMIC_RANGE))
        ctrl.brightness_slider.setValue(0)
        ctrl.spec_window_slider.setValue(int(DEFAULT_SPEC_WINDOW * 1000))
        ctrl.max_freq_spin.setValue(DEFAULT_SPEC_MAX_FREQ)
        # Apply the window change (needs recompute)
        self.canvas.spec_window_length = DEFAULT_SPEC_WINDOW
        if self.canvas.sound is not None:
            self.canvas._compute_spectrogram()
            self.canvas.render()
        self.status.showMessage("Spectrogram display reset to defaults")

    def _reset_formant_defaults(self):
        """Reset Formant Analysis settings to defaults and re-analyse."""
        ctrl = self.controls
        ctrl.max_formant_spin.setValue(MAX_FORMANT_HZ)
        ctrl.window_length_spin.setValue(DEFAULT_WINDOW_LENGTH)
        ctrl.contrast_slider.setValue(int(DEFAULT_PRE_EMPHASIS))
        ctrl.edge_padding_cb.setChecked(False)
        self.canvas.edge_padding = 0.0
        if self.canvas.sound is not None:
            self.canvas._compute_spectrogram()
            self.status.showMessage("Re-analysing formants (defaults restored)...")
            QApplication.processEvents()
            self._run_formant_analysis()
            self.canvas.render()
        self.status.showMessage("Formant analysis reset to defaults")

    def _on_preemphasis_changed(self):
        """Pre-emphasis slider released — re-analyse formants."""
        if self.canvas.sound is None:
            return
        self.status.showMessage("Re-analysing formants (pre-emphasis changed)...")
        QApplication.processEvents()
        self._run_formant_analysis()
        self.canvas.render()
        self.status.showMessage(
            f"Pre-emphasis: {self.controls.contrast_slider.value()} Hz"
        )

    def _on_edge_padding_clicked(self, checked):
        """Edge padding checkbox clicked — recompute spectrogram and formants."""
        self.canvas.edge_padding = EDGE_PADDING_S if checked else 0.0
        if self.canvas.sound is None:
            return
        self.status.showMessage("Re-analysing (edge padding changed)...")
        QApplication.processEvents()
        self.canvas._compute_spectrogram()
        self._run_formant_analysis()
        self.canvas.render()
        self.status.showMessage(
            f"Edge padding {'on' if checked else 'off'}: spectrogram and "
            f"formant tracks {'reach' if checked else 'stop short of'} "
            f"the file edges"
        )

    def _on_num_formants_display_changed(self, index):
        """Show formants dropdown changed — update display immediately."""
        n = self.controls.num_formants_combo.currentData()
        self.canvas.display_n_formants = n
        # If active formant is now beyond display range, clamp it
        if self.canvas.active_formant >= n:
            self.canvas.active_formant = n - 1
            self.controls.update_active_formant_display(n - 1)
        self.canvas.render()

    def _on_edit_toggled(self, active):
        self.canvas.edit_mode = active
        if active:
            self.status.showMessage(
                "EDIT MODE — Click & drag to draw formants. "
                "F1–F5 to select formant. Press Edit again to exit."
            )
        else:
            self.status.showMessage("Edit mode off")
        self.canvas.render()

    def _undo_last_edit(self):
        """Undo last formant edit via button click."""
        if self.canvas.undo():
            self.status.showMessage("Undo")
            self._formants_dirty = True
        else:
            self.status.showMessage("Nothing to undo")

    def _reset_current_formant(self):
        if self.canvas.formant_data is None:
            return
        fd = self.canvas.formant_data
        f_idx = self.canvas.active_formant
        # Capture changes for undo
        changes = []
        for fi in range(fd.n_frames):
            old_val = float(fd.values[f_idx, fi])
            old_mask = bool(fd.edited_mask[f_idx, fi])
            new_val = float(fd.original_values[f_idx, fi])
            if old_val != new_val or old_mask:
                changes.append((f_idx, fi, old_val, old_mask, new_val, False))
        if changes:
            self.canvas._undo_stack.append(
                UndoEntry("Reset formant", changes))
            self.canvas._redo_stack.clear()
            if len(self.canvas._undo_stack) > MAX_UNDO_STEPS:
                self.canvas._undo_stack.pop(0)
        fd.reset_to_original(f_idx)
        self.canvas.render()
        self._formants_dirty = True
        self.status.showMessage(f"Reset {FORMANT_LABELS[f_idx + 1]} to original")

    def _reset_all_formants(self):
        if self.canvas.formant_data is None:
            return
        fd = self.canvas.formant_data
        # Capture changes for undo
        changes = []
        for f_idx in range(fd.n_formants):
            for fi in range(fd.n_frames):
                old_val = float(fd.values[f_idx, fi])
                old_mask = bool(fd.edited_mask[f_idx, fi])
                new_val = float(fd.original_values[f_idx, fi])
                if old_val != new_val or old_mask:
                    changes.append((f_idx, fi, old_val, old_mask, new_val, False))
        if changes:
            self.canvas._undo_stack.append(
                UndoEntry("Reset all formants", changes))
            self.canvas._redo_stack.clear()
            if len(self.canvas._undo_stack) > MAX_UNDO_STEPS:
                self.canvas._undo_stack.pop(0)
        fd.reset_to_original()
        self.canvas.render()
        self._formants_dirty = True
        self.status.showMessage("Reset all formants to original")

    # -------------------------------------------------------------------
    # Close event — unsaved changes prompt
    # -------------------------------------------------------------------

    def closeEvent(self, event):
        unsaved = []
        if self._formants_dirty:
            unsaved.append("formants")
        if self._textgrid_dirty:
            unsaved.append("TextGrid")
        if unsaved:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                f"You have unsaved changes in your {' and '.join(unsaved)}.\n"
                "Do you want to save before closing?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Yes:
                if self._formants_dirty:
                    self.save_formants()
                if self._textgrid_dirty:
                    self.save_textgrid()
                event.accept()
            elif reply == QMessageBox.StandardButton.No:
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Set Windows taskbar icon identity (must be before QApplication)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "FormantStudio.FormantStudio.1"
        )

    app = QApplication(sys.argv)
    _apply_app_theme(app)

    # Application icon (title bar + taskbar)
    from PyQt6.QtGui import QIcon
    icon_path = os.path.join(
        getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))),
        "formant_studio.ico",
    )
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


def _apply_app_theme(app):
    """Give *app* the Fusion style and the dark palette every window uses."""
    app.setStyle("Fusion")
    from PyQt6.QtGui import QPalette
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#1e1e2e"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#cccccc"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#252535"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#2a2a3a"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#cccccc"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#334455"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#cccccc"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#6699cc"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)


if __name__ == "__main__":
    main()
