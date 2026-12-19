"""Load your own microscopy movie (multi-page TIFF) - optional dependency."""
import numpy as np


def load_tiff(path):
    try:
        import tifffile
        return tifffile.imread(path).astype(np.float32)
    except ImportError:
        from PIL import Image
        im = Image.open(path)
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            frames.append(np.array(im, dtype=np.float32))
        return np.stack(frames)
