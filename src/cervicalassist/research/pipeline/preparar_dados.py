"""Preparação dos dados da IC: coleta, harmonização Bethesda, partições e CLAHE offline.

Reproduz as partições canônicas de 2026-08-18 (``data/splits/*_split_clahe.csv``)
desde que os dados brutos estejam no mesmo caminho absoluto usado na IC, pois
o nome dos arquivos processados embute esse caminho. Duas regras definem as
partições:

- **Teste:** o split oficial ``test`` do Herlev mais 20% do SIPaKMeD,
  separados por ``StratifiedGroupKFold`` (5 dobras, escolhida a de tamanho
  mais próximo de 20%).
- **Validação:** cerca de 15% do total, retirados do restante pelo mesmo
  método.

Os grupos são a imagem-mãe no SIPaKMeD (prefixo ``001`` de ``001_01.bmp``) e a
imagem-fonte no Herlev (``149143370-149143378`` de
``149143370-149143378-001.BMP``). Nenhuma das bases traz identificador de
paciente, então o isolamento é por imagem de origem, não por paciente.

Uso::

    python -m cervicalassist.research.pipeline.preparar_dados --verificar
    python -m cervicalassist.research.pipeline.preparar_dados --saida data/splits_novos
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from cervicalassist.domain.bethesda import BETHESDA_MAPPING, NATIVE_CLASSES
from cervicalassist.vision.clahe import apply_clahe, obter_clip_limit

EXTENSOES_IMG = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
FRACAO_TESTE_SIPAKMED = 0.2
FRACAO_VALIDACAO_TOTAL = 0.15
ESTADO_ALEATORIO = 42

_GRUPO_SIPAKMED = re.compile(r'^([A-Za-z0-9]+)_')
_GRUPO_HERLEV = re.compile(r'^(\d+-\d+)-\d+\.[A-Za-z]+$')


def caminhos_base() -> dict:
    """Raízes das bases, lidas de ``SIPAKMED_PATH`` e ``HERLEV_PATH`` (ou ``.env``)."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return {
        'sipakmed': os.environ.get('SIPAKMED_PATH', 'data/raw/sipakmed'),
        'herlev': os.environ.get('HERLEV_PATH', 'data/raw/herlev'),
    }


def coletar_sipakmed(base: str) -> pd.DataFrame:
    """Lista os recortes ``CROPPED`` do SIPaKMeD.

    Args:
        base: Raiz do SIPaKMeD (contém as pastas ``im_<Classe>``).

    Returns:
        DataFrame com ``filepath``, ``original_class`` e ``dataset``.
    """
    linhas = []
    for pasta_classe in sorted(os.listdir(base)):
        nome_classe = pasta_classe.replace('im_', '')
        origem = os.path.join(base, pasta_classe, pasta_classe, 'CROPPED')
        if nome_classe not in NATIVE_CLASSES or not os.path.exists(origem):
            continue
        for ext in EXTENSOES_IMG:
            for f in glob.glob(os.path.join(origem, f'*{ext}')):
                linhas.append({'filepath': f, 'original_class': nome_classe, 'dataset': 'sipakmed'})
    return pd.DataFrame(linhas)


def coletar_herlev(base: str) -> pd.DataFrame:
    """Lista as imagens do Herlev preservando o split oficial ``train``/``test``.

    Args:
        base: Raiz do Herlev (contém ``train/`` e ``test/``).

    Returns:
        DataFrame com ``filepath``, ``original_class``, ``dataset`` e
        ``split_original``.
    """
    linhas = []
    for split in ('train', 'test'):
        caminho_split = os.path.join(base, split)
        if not os.path.exists(caminho_split):
            continue
        for nome_classe in sorted(os.listdir(caminho_split)):
            if nome_classe not in NATIVE_CLASSES:
                continue
            for f in glob.glob(os.path.join(caminho_split, nome_classe, '*')):
                if f.lower().endswith(EXTENSOES_IMG):
                    linhas.append({'filepath': f, 'original_class': nome_classe,
                                   'dataset': 'herlev', 'split_original': split})
    return pd.DataFrame(linhas)


def validar_imagens(df: pd.DataFrame) -> pd.DataFrame:
    """Descarta arquivos que o PIL não consegue abrir.

    Não foi necessária na IC (as bases foram verificadas), mas é recomendada
    quando a integridade dos arquivos não é garantida.

    Args:
        df: DataFrame com a coluna ``filepath``.

    Returns:
        Apenas as linhas cujas imagens passaram em ``Image.verify``.
    """
    validos = []
    for caminho in df['filepath']:
        try:
            with Image.open(caminho) as img:
                img.verify()
            validos.append(True)
        except Exception:
            print(f"Imagem inválida descartada: {caminho}")
            validos.append(False)
    return df[validos].reset_index(drop=True)


def extrair_grupo_sipakmed(filepath: str) -> str:
    """Imagem-mãe de um recorte do SIPaKMeD (``001_01.bmp`` → ``001``).

    Raises:
        ValueError: Se o nome não seguir o padrão.
    """
    nome = os.path.basename(filepath)
    m = _GRUPO_SIPAKMED.match(nome)
    if not m:
        raise ValueError(f"Não foi possível extrair o grupo de: {nome}")
    return m.group(1)


def extrair_grupo_herlev(filepath: str) -> str:
    """Imagem-fonte de uma célula do Herlev (``149143370-149143378-001.BMP`` → ``149143370-149143378``).

    Raises:
        ValueError: Se o nome não seguir o padrão.
    """
    nome = os.path.basename(filepath)
    m = _GRUPO_HERLEV.match(nome)
    if not m:
        raise ValueError(f"Não foi possível extrair o grupo de: {nome}")
    return m.group(1)


def exibir_distribuicao(df: pd.DataFrame, nome: str) -> None:
    """Imprime a distribuição percentual das classes Bethesda e nativas."""
    print(f"\n{'=' * 50}\n Distribuição {nome} ({len(df)} imagens)")
    print("\n  Bethesda")
    print((df['target_class'].value_counts(normalize=True) * 100).to_string())
    print("\n  Classes originais")
    print((df['original_class'].value_counts(normalize=True) * 100).to_string())


def verificar_prior_shift(treino: pd.DataFrame, val: pd.DataFrame, teste: pd.DataFrame, limiar: float = 0.05) -> None:
    """Aponta classes cuja proporção difere da do treino em mais de ``limiar``."""
    print(f"\n{'=' * 50}\n Verificação de Prior Probability Shift")
    for col in ('original_class', 'target_class'):
        ref = treino[col].value_counts(normalize=True)
        print(f"\n  [{col}]")
        for nome, split_df in (('val', val), ('teste', teste)):
            diff = (split_df[col].value_counts(normalize=True) - ref).abs().fillna(ref)
            problemas = diff[diff > limiar]
            if problemas.empty:
                print(f"    {nome}: distribuição balanceada")
            else:
                print(f"    {nome}: desvio > {limiar * 100:.0f}pp em {problemas.index.tolist()}")


def split_por_grupo_estratificado(
    df: pd.DataFrame,
    col_grupo: str,
    col_classe_original: str,
    tamanho_teste: float,
    estado_aleatorio: int = ESTADO_ALEATORIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa uma fração do DataFrame sem dividir grupos.

    Usa ``StratifiedGroupKFold`` com ``round(1 / tamanho_teste)`` dobras e
    escolhe a dobra de tamanho mais próximo de ``tamanho_teste``.

    Args:
        df: Dados a separar.
        col_grupo: Coluna de grupo.
        col_classe_original: Coluna usada na estratificação.
        tamanho_teste: Fração desejada para o subconjunto separado.
        estado_aleatorio: Semente.

    Returns:
        ``(restante, separado)``, ambos com índice reiniciado.
    """
    sgkf = StratifiedGroupKFold(n_splits=max(round(1 / tamanho_teste), 2), shuffle=True,
                                random_state=estado_aleatorio)
    melhor_idx, melhor_desvio = None, np.inf
    for _, idx in sgkf.split(df, df[col_classe_original], groups=df[col_grupo]):
        desvio = abs(len(idx) / len(df) - tamanho_teste)
        if desvio < melhor_desvio:
            melhor_desvio, melhor_idx = desvio, idx
    separado = df.iloc[melhor_idx].copy()
    restante = df.drop(index=df.index[melhor_idx]).copy()
    return restante.reset_index(drop=True), separado.reset_index(drop=True)


def aplicar_pipeline_clahe(df: pd.DataFrame, split_nome: str, dir_saida_img: str = 'data/processed_clahe') -> pd.DataFrame:
    """Grava a versão com CLAHE de cada imagem e devolve o DataFrame com os novos caminhos.

    O ``clipLimit`` vem de ``obter_clip_limit`` (regra por caminho). O nome do
    arquivo de saída é o caminho original achatado, regra que o CervicalAssist
    usa para reencontrar a imagem original.
    """
    from tqdm import tqdm

    novos = []
    print(f"\nAplicando CLAHE no split: {split_nome.upper()}...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc=split_nome):
        caminho = row['filepath']
        pasta = os.path.join(dir_saida_img, split_nome, str(row['label']))
        os.makedirs(pasta, exist_ok=True)
        destino = os.path.join(pasta, caminho.replace(os.sep, '_').replace('/', '_').lstrip('_'))
        imagem = Image.open(caminho).convert('RGB')
        apply_clahe(imagem, clip_limit=obter_clip_limit(caminho)).save(destino)
        novos.append(destino)
    processado = df.copy()
    processado['filepath'] = novos
    return processado


def gerar_particoes(caminhos: dict, estado_aleatorio: int = ESTADO_ALEATORIO) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Gera treino, validação e teste a partir dos dados brutos.

    Args:
        caminhos: ``{'sipakmed': raiz, 'herlev': raiz}``.
        estado_aleatorio: Semente.

    Returns:
        ``(treino, validacao, teste)`` com caminhos brutos, ``target_class``,
        ``label`` (ordem alfabética: HSIL=0, LSIL=1, NILM=2) e ``patient_id``.
    """
    sip = coletar_sipakmed(caminhos['sipakmed'])
    her = coletar_herlev(caminhos['herlev'])
    mapa_rotulos = {nome: i for i, nome in enumerate(sorted(set(BETHESDA_MAPPING.values())))}
    for df in (sip, her):
        df['target_class'] = df['original_class'].map(BETHESDA_MAPPING)
        df['label'] = df['target_class'].map(mapa_rotulos)
    sip['patient_id'] = sip['filepath'].apply(extrair_grupo_sipakmed)
    her['patient_id'] = her['filepath'].apply(extrair_grupo_herlev)

    treino_her = her[her['split_original'] == 'train'].copy()
    teste_her = her[her['split_original'] == 'test'].copy()
    resto_sip, teste_sip = split_por_grupo_estratificado(
        sip, 'patient_id', 'original_class', FRACAO_TESTE_SIPAKMED, estado_aleatorio
    )
    teste = pd.concat([teste_sip, teste_her]).reset_index(drop=True)
    pool = pd.concat([resto_sip, treino_her]).reset_index(drop=True)
    fracao_val = int((len(sip) + len(her)) * FRACAO_VALIDACAO_TOTAL) / len(pool)
    treino, val = split_por_grupo_estratificado(pool, 'patient_id', 'original_class', fracao_val, estado_aleatorio)
    return treino, val, teste


def verificar_contra_canonicas(particoes: dict[str, pd.DataFrame], dir_canonico: str = 'data/splits') -> bool:
    """Compara as partições geradas com os CSVs canônicos, arquivo a arquivo.

    A comparação usa o nome achatado do caminho bruto, que é o nome do
    arquivo processado nos CSVs canônicos.

    Returns:
        ``True`` se os três conjuntos de arquivos e os ``patient_id`` coincidirem.
    """
    iguais = True
    for nome, df in particoes.items():
        canonico = pd.read_csv(os.path.join(dir_canonico, f'{nome}_split_clahe.csv'), dtype={'patient_id': str})
        gerado = set(df['filepath'].str.replace(os.sep, '_').str.replace('/', '_').str.lstrip('_'))
        esperado = set(canonico['filepath'].map(os.path.basename))
        grupos_ok = set(df['patient_id'].astype(str)) == set(canonico['patient_id'])
        ok = gerado == esperado and grupos_ok
        iguais &= ok
        print(f"{nome:5s}: gerado {len(df)} · canônico {len(canonico)} · "
              f"{'IGUAL' if ok else f'DIFERENTE ({len(gerado ^ esperado)} arquivos)'}")
    return iguais


def preparar_splits(caminhos: dict, dir_saida: str, aplicar_clahe: bool = True) -> None:
    """Gera as partições, aplica CLAHE e grava os CSVs em ``dir_saida``.

    Raises:
        FileExistsError: Se ``dir_saida`` já contiver partições (as canônicas
            nunca são sobrescritas).
    """
    sufixo = '_clahe.csv' if aplicar_clahe else '.csv'
    if any(os.path.exists(os.path.join(dir_saida, f'{n}_split{sufixo}')) for n in ('train', 'val', 'test')):
        raise FileExistsError(f"Já existem partições em {dir_saida}; escolha outro diretório.")
    treino, val, teste = gerar_particoes(caminhos)
    for df, nome in ((treino, "Treino"), (val, "Validação"), (teste, "Teste")):
        exibir_distribuicao(df, nome)
    verificar_prior_shift(treino, val, teste)
    if aplicar_clahe:
        treino, val, teste = (aplicar_pipeline_clahe(d, n) for d, n in ((treino, 'train'), (val, 'val'), (teste, 'test')))
    os.makedirs(dir_saida, exist_ok=True)
    for df, nome in ((treino, 'train'), (val, 'val'), (teste, 'test')):
        df.to_csv(os.path.join(dir_saida, f'{nome}_split{sufixo}'), index=False)
    print(f"\nCSVs gerados em '{dir_saida}' com sufixo '{sufixo}'.")


def main(argv: list[str] | None = None) -> int:
    """Linha de comando: ``--verificar`` compara com as canônicas sem gravar nada."""
    ap = argparse.ArgumentParser(description="Gera ou verifica as partições da IC.")
    ap.add_argument('--verificar', action='store_true', help="Só compara com data/splits, sem gravar.")
    ap.add_argument('--saida', default=None, help="Diretório para novas partições (nunca data/splits).")
    ap.add_argument('--sem-clahe', action='store_true', help="Não gera as imagens processadas.")
    args = ap.parse_args(argv)
    caminhos = caminhos_base()
    if args.verificar:
        treino, val, teste = gerar_particoes(caminhos)
        return 0 if verificar_contra_canonicas({'train': treino, 'val': val, 'test': teste}) else 1
    if not args.saida:
        ap.error("informe --saida ou --verificar")
    preparar_splits(caminhos, args.saida, aplicar_clahe=not args.sem_clahe)
    return 0


if __name__ == '__main__':
    sys.exit(main())
