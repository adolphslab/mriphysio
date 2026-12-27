import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset

from conv_physiologs import convert_physio


def waveform(channel, step, values):
    lines = [f"LogDataType = {channel}", f"SampleTime = {step}"]
    for index, value in enumerate(values):
        lines.append(f"{100 + index * step} {channel} {value}")
    data = "\n".join(lines).encode("ascii")
    header = len(data).to_bytes(4, sys.byteorder).ljust(1024, b"\0")
    return header + data.ljust(1024, b"\0")


class TestPhysioLogs(unittest.TestCase):
    def test_different_tick_intervals(self):
        ds = Dataset()
        ds.AcquisitionNumber = 2
        pulse = waveform("PULS", 2, range(7))
        resp = waveform("RESP", 4, [0, 4, 8, 12])
        ds.add_new((0x7fe1, 0x1010), "OB", pulse + resp)

        with tempfile.TemporaryDirectory() as folder:
            convert_physio(ds, folder, "example")
            metadata = json.loads((Path(folder) / "example.json").read_text())
            samples = np.loadtxt(Path(folder) / "example.tsv")

        # Two ticks per pulse sample, with 2.5 ms per tick.
        self.assertEqual(metadata["SamplingFrequency"], 200)
        np.testing.assert_array_equal(samples[:, 0], np.arange(7))
        np.testing.assert_allclose(samples[:, 1], np.arange(0, 13, 2))
