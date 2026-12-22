import av
import numpy as np
import pytest

from streamvl.video import load_window, stream_pairs


@pytest.fixture(scope="module")
def numbered_video(tmp_path_factory):
    """Six seconds at 30 fps where frame n is a flat gray of brightness n."""
    path = tmp_path_factory.mktemp("video") / "numbered.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30, options={"crf": "0", "g": "50"})
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv444p"
        for n in range(180):
            image = np.full((64, 64, 3), n + 40, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize("start,end", [(0, 2), (3, 5), (4, 6)])
def test_samples_newest_visible_frame(numbered_video, start, end):
    frames, indices, _ = load_window(numbered_video, start, end)
    assert frames.shape == ((end - start) * 2, 3, 352, 640)
    assert indices == list(range(start * 2, end * 2))
    seen = frames.mean(axis=(1, 2, 3)) - 40
    expected = [i * 15 for i in indices]  # grid step of 0.5 s is 15 frames
    assert np.abs(seen - expected).max() < 3
    assert (seen < end * 30).all()


def test_rejects_split_pairs_and_missing_video(numbered_video):
    with pytest.raises(ValueError, match="pairs"):
        load_window(numbered_video, 0.5, 2.5)
    with pytest.raises(ValueError, match="ends before"):
        load_window(numbered_video, 4, 8)


def test_stream_matches_windows(numbered_video):
    pairs = dict(stream_pairs(numbered_video))
    assert list(pairs) == list(range(6))
    frames, _, _ = load_window(numbered_video, 2, 5)
    assert np.array_equal(np.concatenate([pairs[i] for i in (2, 3, 4)]), frames)
