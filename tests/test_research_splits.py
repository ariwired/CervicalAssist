import os

import pandas as pd
import pytest

pytest.importorskip("tqdm")
from cervicalassist.config import SPLITS_DIR
from cervicalassist.research.pipeline import preparar_dados as pdados

RAW_AVAILABLE = all(os.path.isdir(os.environ.get(v, "")) for v in ("SIPAKMED_PATH", "HERLEV_PATH"))


@pytest.mark.parametrize(
    "path,expected",
    [("/x/Herlev/test/severe_dysplastic/153314466-153314473-002.BMP", "153314466-153314473"),
     ("/x/im_Parabasal/CROPPED/001_04.bmp", None)],
)
def test_herlev_group_is_source_image(path, expected):
    if expected is None:
        with pytest.raises(ValueError):
            pdados.extrair_grupo_herlev(path)
    else:
        assert pdados.extrair_grupo_herlev(path) == expected


def test_sipakmed_group_is_parent_image():
    assert pdados.extrair_grupo_sipakmed("/x/CROPPED/001_04.bmp") == "001"


@pytest.mark.skipif(not (SPLITS_DIR / "test_split_clahe.csv").is_file(), reason="split canônico ausente")
def test_canonical_herlev_groups_follow_source_image_rule():
    test = pd.read_csv(SPLITS_DIR / "test_split_clahe.csv", dtype={"patient_id": str})
    herlev = test[test.dataset == "herlev"]
    derived = herlev["filepath"].map(lambda p: pdados.extrair_grupo_herlev(os.path.basename(p).split("_")[-1]))
    assert (derived == herlev["patient_id"]).all()


@pytest.mark.skipif(not RAW_AVAILABLE, reason="defina SIPAKMED_PATH e HERLEV_PATH para verificar contra as bases brutas")
def test_regenerated_splits_match_canonical():
    treino, val, teste = pdados.gerar_particoes(pdados.caminhos_base())
    assert pdados.verificar_contra_canonicas({"train": treino, "val": val, "test": teste}, str(SPLITS_DIR))
