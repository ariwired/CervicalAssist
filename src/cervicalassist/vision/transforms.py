"""Transformações geométricas compartilhadas entre treino (IC) e inferência."""

import torchvision.transforms.functional as TF


class PadToSquare:
    """Completa a imagem até o formato quadrado por reflexão das bordas.

    O preenchimento é centralizado; quando a diferença entre os lados é
    ímpar, o pixel extra vai para a direita ou para baixo. Reproduz
    exatamente a transformação usada no treino da IC.
    """

    def __call__(self, img):
        """Aplica o preenchimento.

        Args:
            img: ``PIL.Image`` de qualquer proporção.

        Returns:
            ``PIL.Image`` quadrada com lado igual ao maior lado da entrada.
        """
        w, h = img.size
        side = max(w, h)
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        return TF.pad(img, (pad_left, pad_top, pad_right, pad_bottom), padding_mode="reflect")
