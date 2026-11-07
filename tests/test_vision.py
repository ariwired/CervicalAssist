import numpy as np
import pytest
import torch
from PIL import Image

from cervicalassist.errors import InvalidImageError, PreprocessingError
from cervicalassist.inference.preprocessing import Preprocessor
from cervicalassist.vision import load_image


@pytest.fixture(scope="module")
def pre(manifest):
    return Preprocessor(manifest)


@pytest.mark.parametrize("profile", ["sipakmed", "herlev"])
def test_preprocessing_shape(pre, random_image, profile):
    out = pre(load_image(random_image), profile)
    assert tuple(out.tensor.shape) == (3, 224, 224)
    assert torch.isfinite(out.tensor).all()
    assert out.model_input_rgb.shape == out.original_square.shape == (224, 224, 3)


def test_profiles_produce_different_inputs(pre, low_contrast_image):
    img = load_image(low_contrast_image)
    a = pre(img, "sipakmed").model_input_rgb
    b = pre(img, "herlev").model_input_rgb
    assert not np.array_equal(a, b)


def test_unknown_profile_raises(pre, random_image):
    with pytest.raises(PreprocessingError):
        pre(load_image(random_image), "unknown")


def test_load_image_accepts_bytes(random_image):
    import io

    buf = io.BytesIO()
    random_image.save(buf, format="PNG")
    assert load_image(buf.getvalue()).size == random_image.size


@pytest.mark.parametrize("payload", [b"not an image", b""])
def test_load_image_rejects_garbage(payload):
    with pytest.raises(InvalidImageError):
        load_image(payload)


def test_load_image_rejects_tiny():
    with pytest.raises(InvalidImageError):
        load_image(Image.new("RGB", (8, 8)))


@pytest.mark.parametrize(
    "size,n_warnings",
    [((150, 120), 0), ((1400, 1000), 1), ((40, 300), 1), ((3000, 200), 2)],
)
def test_crop_warnings(size, n_warnings):
    from cervicalassist.vision import crop_warnings

    assert len(crop_warnings(Image.new("RGB", size))) == n_warnings
