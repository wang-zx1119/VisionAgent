import numpy as np

from benchmarks.depth_subset import read_disparity


def test_middlebury_pfm_preserves_pixel_disparity(tmp_path):
    path = tmp_path / "disp0.pfm"
    # PFM orders rows bottom to top. This dataset's header records a nonunit scale.
    samples = np.array([[80.0, 120.0], [90.0, np.inf]], dtype="<f4")
    path.write_bytes(b"Pf\n2 2\n-0.003922\n" + samples.tobytes())

    np.testing.assert_array_equal(read_disparity(path), samples[::-1])
