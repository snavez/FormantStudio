"""
Tests for the waveform panel's drawing of the visible samples.

Zoomed in, every sample is drawn as a line; zoomed out, a min/max envelope
is drawn instead.  Either way the drawing must cover the whole view, right
up to the last visible sample — it must never stop short of the spectrogram
drawn beneath it.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import QApplication

import parselmouth
from formant_editor import SpectrogramCanvas

SR = 44100
DUR = 0.5


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def _canvas(tmp_path, sr):
    rng = np.random.default_rng(0)
    samples = rng.standard_normal(int(DUR * sr)) * 0.01
    # A burst in the final 5 ms: dropped tail samples would hide it.
    samples[-int(0.005 * sr):] = 0.8
    path = str(tmp_path / f"burst_at_end_{sr}.wav")
    parselmouth.Sound(samples, sampling_frequency=sr).save(path, "WAV")
    c = SpectrogramCanvas()
    c.load_sound(path)
    return c


@pytest.fixture
def canvas(qapp, tmp_path):
    return _canvas(tmp_path, SR)


def _draw(c, view_width):
    c.set_view(DUR - view_width, DUR)
    c._draw_waveform()
    if c._wave_line.isVisible():
        x, y = c._wave_line.getData()
        return "line", x, y, y
    x, top = c._wave_fill_pos.getData()
    _, bottom = c._wave_fill_neg.getData()
    return "envelope", x, top, bottom


@pytest.mark.parametrize("view_width", [0.1, 0.11, 0.15, 0.2, 0.5])
class TestWaveformReachesViewEnd:

    def test_drawing_reaches_last_sample(self, canvas, view_width):
        _, x, _, _ = _draw(canvas, view_width)
        last_sample_time = (len(canvas.sound.values[0]) - 1) / SR
        chunk = view_width / 1000
        assert x[-1] >= last_sample_time - chunk

    def test_burst_at_end_is_drawn(self, canvas, view_width):
        _, _, top, _ = _draw(canvas, view_width)
        assert top.max() == pytest.approx(0.8, abs=1e-3)

    def test_drawing_starts_at_view_start(self, canvas, view_width):
        _, x, _, _ = _draw(canvas, view_width)
        chunk = view_width / 1000
        assert x[0] <= canvas.view_start + chunk


class TestEnvelope:

    def test_wide_view_uses_envelope(self, canvas):
        kind, x, top, bottom = _draw(canvas, 0.2)
        assert kind == "envelope"
        assert len(x) <= 1000
        assert np.all(top >= bottom)

    def test_narrow_view_draws_every_sample(self, qapp, tmp_path):
        c = _canvas(tmp_path, 16000)
        kind, x, _, _ = _draw(c, 0.1)
        assert kind == "line"
        assert len(x) == pytest.approx(0.1 * 16000, abs=1)
        assert x[-1] == pytest.approx((len(c.sound.values[0]) - 1) / 16000)

    def test_envelope_bounds_all_samples(self, canvas):
        _, _, top, bottom = _draw(canvas, 0.1)
        i0 = int(canvas.view_start * SR)
        vis = canvas.sound.values[0][i0:]
        assert top.max() == pytest.approx(vis.max())
        assert bottom.min() == pytest.approx(vis.min())

    def test_envelope_times_increase(self, canvas):
        _, x, _, _ = _draw(canvas, 0.1)
        assert np.all(np.diff(x) > 0)
