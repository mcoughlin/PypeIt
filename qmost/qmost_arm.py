"""Read one 4MOST detector (any arm) as bias-level-corrected electrons."""
from astropy.io import fits
import numpy as np

SETUP = ("ESO INS PATH", "ESO DET BINX", "ESO DET BINY", "ESO DET READ CURNAME")


def prepare(path, detector, arm):
    with fits.open(path, memmap=False) as hdus:
        primary = hdus[0].header.copy()
        if tuple(primary[key] for key in SETUP) != (detector, 1, 1, "Science Mode"):
            raise ValueError(f"{path}: unsupported detector setup")
        header = hdus[f"{arm}_DATA"].header
        raw = hdus[f"{arm}_DATA"].data
        ny, nx = header["ESO DET CHIP NY"], header["ESO DET CHIP NX"]
        if raw.shape != (6288, 6272) or (ny, nx) != (6160, 6144):
            raise ValueError(f"{path}: unexpected {arm} geometry {raw.shape}")
        trimmed = np.empty((ny, nx), np.float32)
        for number, (left, bottom) in enumerate(((True, True), (False, True), (False, False), (True, False)), 1):
            prefix = f"ESO DET OUT{number} "
            width, height = 3072, 3080
            x = 32 if left else raw.shape[1] - 32 - width
            y = 32 if bottom else raw.shape[0] - 32 - height
            scan = slice(x + width + 4, x + width + 28) if left else slice(x - 28, x - 4)
            pedestal = np.median(raw[y:y + height, scan], axis=1).astype(np.float32)
            quadrant = (raw[y:y + height, x:x + width].astype(np.float32) - pedestal[:, None]) * header[prefix + "CONAD"]
            x0, y0 = (0 if left else width), (0 if bottom else height)
            trimmed[y0:y0 + height, x0:x0 + width] = quadrant
    return trimmed, primary, header["ESO DET CHIP ID"]
