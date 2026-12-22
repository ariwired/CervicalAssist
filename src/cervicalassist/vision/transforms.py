"""Transformações geométricas próprias do projeto."""

import torchvision.transforms.functional as TF


class PadToSquare:
    """Completa a imagem até o quadrado por reflexão, sem distorcer a célula."""

    def __call__(self, img):
        w, h = img.size
        side = max(w, h)
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        return TF.pad(img, (pad_left, pad_top, pad_right, pad_bottom), padding_mode="reflect")
