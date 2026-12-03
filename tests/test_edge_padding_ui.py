"""
Tests for the edge-padding option in the main window's Formant Analysis panel.

Ticking it recomputes the spectrogram and formants so both reach the
recording's edges; the padding itself never shows up as frames outside the
recording.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication

import parselmouth
from formant_editor import FormantData, MainWindow

DUR = 0.5
SR = 16000


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


@pytest.fixture
def window(qapp, tmp_path):
    t = np.arange(int(DUR * SR)) / SR
    signal = sum((1.0 / h) * np.sin(2 * np.pi * 120.0 * h * t)
                 for h in range(1, 30))
    path = str(tmp_path / "vowel.wav")
    parselmouth.Sound(0.5 * signal / np.max(np.abs(signal)),
                      sampling_frequency=SR).save(path, "WAV")
    mw = MainWindow()
    mw._load_recording(path)
    yield mw
    mw._textgrid_dirty = mw._formants_dirty = False
    mw.close()
    mw.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _edge_gaps(mw):
    fd = mw.canvas.formant_data
    return fd.times[0], DUR - fd.times[-1], fd.time_step


class TestEdgePaddingOption:

    def test_off_by_default(self, window):
        assert not window.controls.edge_padding_cb.isChecked()
        first, last, _ = _edge_gaps(window)
        assert first > 0.020 and last > 0.020

    def test_ticking_extends_tracks_to_edges(self, window):
        window.controls.edge_padding_cb.click()
        first, last, step = _edge_gaps(window)
        assert first <= step and last <= step

    def test_ticked_tracks_stay_inside_recording(self, window):
        window.controls.edge_padding_cb.click()
        times = window.canvas.formant_data.times
        assert times.min() >= 0.0 and times.max() <= DUR

    def test_unticking_restores_unpadded_tracks(self, window):
        window.controls.edge_padding_cb.click()
        window.controls.edge_padding_cb.click()
        first, last, _ = _edge_gaps(window)
        assert first > 0.020 and last > 0.020

    def test_reanalyse_keeps_padding(self, window):
        window.controls.edge_padding_cb.click()
        window._reanalyse_formants()
        first, _, step = _edge_gaps(window)
        assert first <= step

    def test_drawing_past_the_end_edits_the_last_frame(self, window):
        window.controls.edge_padding_cb.click()
        c = window.canvas
        fd = c.formant_data
        n_before = fd.n_frames
        c.active_formant = 0
        c._last_frame_idx = -1
        c._apply_edit(DUR + 0.050, 777.0)
        assert fd.n_frames == n_before
        assert fd.values[0, -1] == 777.0
        assert fd.edited_mask[0, -1]
        assert fd.times[-1] <= DUR

    def test_saved_padded_track_stays_inside_recording(self, window, tmp_path):
        window.controls.edge_padding_cb.click()
        fd = window.canvas.formant_data
        fd.set_value(0, fd.n_frames - 1, 777.0)
        path = str(tmp_path / "vowel.formants")
        fd.save(path)
        back = FormantData.load(path)
        np.testing.assert_allclose(back.times, fd.times)
        assert back.times.min() >= 0.0 and back.times.max() <= DUR
        assert back.values[0, -1] == 777.0

    def test_reset_to_defaults_turns_padding_off(self, window):
        window.controls.edge_padding_cb.click()
        window._reset_formant_defaults()
        assert not window.controls.edge_padding_cb.isChecked()
        assert window.canvas.edge_padding == 0.0
        first, _, _ = _edge_gaps(window)
        assert first > 0.020
        assert window.canvas.spec_times[0] > 0.004

    def test_padding_persists_to_next_recording(self, window):
        window.controls.edge_padding_cb.click()
        window._load_recording(window._filepath)
        first, last, step = _edge_gaps(window)
        assert first <= step and last <= step
        assert window.canvas.spec_times[0] <= 0.002


def _spec_image_extent(mw):
    img = mw.canvas._spec_image
    r = img.mapRectToParent(img.boundingRect())
    return r.left(), r.right()


class TestSpectrogramEdges:

    def test_unpadded_spectrogram_stops_short(self, window):
        times = window.canvas.spec_times
        assert times[0] > 0.004 and DUR - times[-1] > 0.004

    def test_padded_spectrogram_reaches_edges(self, window):
        window.controls.edge_padding_cb.click()
        times = window.canvas.spec_times
        step = window.canvas._spec_cell[0]
        assert times[0] <= step and DUR - times[-1] <= step

    def test_padded_spectrogram_frames_stay_inside(self, window):
        window.controls.edge_padding_cb.click()
        c = window.canvas
        assert c.spec_times.min() >= 0.0 and c.spec_times.max() <= DUR
        assert c.spectrogram_data.shape[1] == len(c.spec_times)

    def test_unticking_restores_unpadded_spectrogram(self, window):
        before = window.canvas.spec_times.copy()
        window.controls.edge_padding_cb.click()
        window.controls.edge_padding_cb.click()
        np.testing.assert_allclose(window.canvas.spec_times, before)

    def test_image_covers_frame_cells(self, window):
        c = window.canvas
        c.render()
        left, right = _spec_image_extent(window)
        dt = c._spec_cell[0]
        assert left == pytest.approx(c.spec_times[0] - dt / 2, abs=1e-9)
        assert right == pytest.approx(c.spec_times[-1] + dt / 2, abs=1e-9)

    def test_padded_image_reaches_file_edges(self, window):
        window.controls.edge_padding_cb.click()
        c = window.canvas
        c.render()
        left, right = _spec_image_extent(window)
        assert left <= 0.0005
        assert right >= DUR - 0.0005

    def test_image_frequency_cells_centred_on_bins(self, window):
        c = window.canvas
        c.render()
        img = c._spec_image
        r = img.mapRectToParent(img.boundingRect())
        df = c._spec_cell[1]
        assert r.top() == pytest.approx(c.spec_freqs[0] - df / 2, abs=1e-6)
        assert r.bottom() == pytest.approx(c.spec_freqs[-1] + df / 2, abs=1e-6)
