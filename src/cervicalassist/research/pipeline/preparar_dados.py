import os
import glob
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from dotenv import load_dotenv
from tqdm import tqdm
from cervicalassist.domain.bethesda import BETHESDA_MAPPING, NATIVE_CLASSES
from cervicalassist.vision.clahe import apply_clahe, obter_clip_limit
import re

load_dotenv()

CAMINHOS_BASE = {
    'sipakmed': os.environ.get('SIPAKMED_PATH', 'data/raw/sipakmed'),
    'herlev': os.environ.get('HERLEV_PATH', 'data/raw/herlev')
}

EXTENSOES_IMG = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


def coletar_sipakmed(base: str) -> tuple[list, list, list]:
    caminhos, classes, datasets = [], [], []

    for pasta_classe in os.listdir(base):
        nome_classe = pasta_classe.replace('im_', '')

        if nome_classe not in NATIVE_CLASSES:
            continue

        origem = os.path.join(
            base,
            pasta_classe,
            pasta_classe,
            'CROPPED'
        )

        if not os.path.exists(origem):
            continue

        arquivos = [
            f
            for ext in EXTENSOES_IMG
            for f in glob.glob(
                os.path.join(origem, f'*{ext}')
            )
        ]

        caminhos.extend(arquivos)
        classes.extend(
            [nome_classe] * len(arquivos)
        )
        datasets.extend(
            ['sipakmed'] * len(arquivos)
        )

    return caminhos, classes, datasets


def coletar_herlev(base: str) -> tuple[list, list, list, list]:
    caminhos = []
    classes = []
    datasets = []
    splits_originais = []

    for split in ['train', 'test']:
        caminho_split = os.path.join(
            base,
            split
        )

        if not os.path.exists(caminho_split):
            continue

        for nome_classe in os.listdir(caminho_split):
            if nome_classe not in NATIVE_CLASSES:
                continue

            origem = os.path.join(
                caminho_split,
                nome_classe
            )

            arquivos = [
                f
                for f in glob.glob(
                    os.path.join(origem, '*')
                )
                if f.lower().endswith(EXTENSOES_IMG)
            ]

            caminhos.extend(arquivos)
            classes.extend(
                [nome_classe] * len(arquivos)
            )
            datasets.extend(
                ['herlev'] * len(arquivos)
            )
            splits_originais.extend(
                [split] * len(arquivos)
            )

    return (
        caminhos,
        classes,
        datasets,
        splits_originais
    )


'''
NOTA: Durante o experimento o pipeline de dados não precisou utilizar
essa função, dado que as imagens do dataset foram feitas em um ambiente
controlado e as imagens foram validadas.

Caso seu ambiente seja inseguro ou você não tenha certeza da integridade
dos arquivos, recomendo utilizar a função abaixo para evitar erros
silenciosos durante o treinamento ou avaliação.

Ela irá abrir cada imagem usando PIL e descartar aquelas que estiverem
corrompidas, garantindo que apenas dados válidos sejam processados.

def validar_imagens(
    caminhos: list,
    classes: list,
    datasets: list,
    splits_originais: list | None = None
) -> tuple:
    usa_splits = splits_originais is not None
    validos = []

    iteravel = (
        zip(
            caminhos,
            classes,
            datasets,
            splits_originais
        )
        if usa_splits
        else zip(
            caminhos,
            classes,
            datasets
        )
    )

    for entrada in iteravel:
        caminho = entrada[0]

        try:
            with Image.open(caminho) as img:
                img.verify()

            validos.append(entrada)

        except Exception:
            print(
                f"Imagem inválida descartada, "
                f"verifique: {caminho}"
            )

    if not validos:
        return (
            ([], [], [], [])
            if usa_splits
            else ([], [], [])
        )

    transposto = list(zip(*validos))

    cs = list(transposto[0])
    cls_ = list(transposto[1])
    ds = list(transposto[2])

    print(
        f"-> Validação concluída. "
        f"{len(cs)} imagens alocadas."
    )

    if usa_splits:
        return (
            cs,
            cls_,
            ds,
            list(transposto[3])
        )

    return cs, cls_, ds
'''


def aplicar_mapeamento_bethesda(
    df: pd.DataFrame
) -> pd.DataFrame:
    df['target_class'] = df[
        'original_class'
    ].map(BETHESDA_MAPPING)

    return df


def exibir_distribuicao(
    df: pd.DataFrame,
    nome: str
) -> None:
    print(f"\n{'=' * 50}")
    print(
        f" Distribuição {nome} "
        f"({len(df)} imagens)"
    )

    print("\n  Bethesda")

    bethesda = (
        df['target_class']
        .value_counts(normalize=True)
        * 100
    )

    print(
        bethesda.to_string()
    )

    print("\n  Classes originais")

    originais = (
        df['original_class']
        .value_counts(normalize=True)
        * 100
    )

    print(
        originais.to_string()
    )


def verificar_prior_shift(
    treino: pd.DataFrame,
    val: pd.DataFrame,
    teste: pd.DataFrame,
    limiar: float = 0.05
) -> None:
    print(f"\n{'=' * 50}")
    print(" Verificação de Prior Probability Shift")

    for col in [
        'original_class',
        'target_class'
    ]:
        ref = (
            treino[col]
            .value_counts(normalize=True)
        )

        print(f"\n  [{col}]")

        for split_nome, split_df in [
            ('val', val),
            ('teste', teste)
        ]:
            dist = (
                split_df[col]
                .value_counts(normalize=True)
            )

            diff = (
                (dist - ref)
                .abs()
                .fillna(ref)
            )

            problemas = diff[
                diff > limiar
            ]

            if not problemas.empty:
                print(
                    f"    {split_nome}: "
                    f"desvio > {limiar * 100:.0f}pp "
                    f"em {problemas.index.tolist()}"
                )

            else:
                print(
                    f"   {split_nome}: "
                    f"distribuição balanceada"
                )


_CELL_ID_RE = re.compile(
    r'^([A-Za-z0-9]+)_'
)


def extrair_cell_id(filepath: str) -> str:
    nome = os.path.basename(filepath)
    m = _CELL_ID_RE.match(nome)

    if not m:
        raise ValueError(
            f"Não foi possível extrair "
            f"cell_id de: {nome}"
        )

    return m.group(1)


def split_por_grupo_estratificado(
    df: pd.DataFrame,
    col_grupo: str,
    col_classe_original: str,
    tamanho_teste: float = 0.3,
    estado_aleatorio: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_splits = max(
        round(1 / tamanho_teste),
        2
    )

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=estado_aleatorio
    )

    y = df[col_classe_original]
    groups = df[col_grupo]

    melhor_fold_idx = None
    melhor_desvio = np.inf

    for _, idx_teste in sgkf.split(
        df,
        y,
        groups=groups
    ):
        fracao_obtida = (
            len(idx_teste) / len(df)
        )

        desvio = abs(
            fracao_obtida - tamanho_teste
        )

        if desvio < melhor_desvio:
            melhor_desvio = desvio
            melhor_fold_idx = idx_teste

    df_teste = df.iloc[
        melhor_fold_idx
    ].copy()

    df_treino = df.drop(
        index=df.index[melhor_fold_idx]
    ).copy()

    return (
        df_treino.reset_index(drop=True),
        df_teste.reset_index(drop=True)
    )


def aplicar_pipeline_clahe(
    df: pd.DataFrame,
    split_nome: str,
    dir_saida_img: str = 'data/processed_clahe'
) -> pd.DataFrame:
    pasta_split = os.path.join(
        dir_saida_img,
        split_nome
    )

    os.makedirs(
        pasta_split,
        exist_ok=True
    )

    novos_caminhos = []

    print(
        f"\nAplicando CLAHE no split: "
        f"{split_nome.upper()}..."
    )

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=split_nome
    ):
        caminho_img = row['filepath']

        nome_arquivo = (
            caminho_img
            .replace(os.sep, '_')
            .replace('/', '_')
            .lstrip('_')
        )

        classe = str(
            row['label']
        )

        pasta_classe = os.path.join(
            pasta_split,
            classe
        )

        os.makedirs(
            pasta_classe,
            exist_ok=True
        )

        caminho_salvo = os.path.join(
            pasta_classe,
            nome_arquivo
        )

        image = Image.open(
            caminho_img
        ).convert('RGB')

        limite_clahe = obter_clip_limit(
            caminho_img
        )

        image_clahe = apply_clahe(
            image,
            clip_limit=limite_clahe
        )

        if isinstance(
            image_clahe,
            np.ndarray
        ):
            image_clahe = Image.fromarray(
                image_clahe
            )

        image_clahe.save(
            caminho_salvo
        )

        novos_caminhos.append(
            caminho_salvo
        )

    df_processado = df.copy()

    df_processado[
        'filepath'
    ] = novos_caminhos

    return df_processado


def preparar_splits(
    caminhos_base: dict = CAMINHOS_BASE,
    dir_saida: str = 'data/splits',
    estado_aleatorio: int = 42,
    aplicar_clahe: bool = True
) -> None:
    caminhos_s, classes_s, datasets_s = coletar_sipakmed(
        caminhos_base['sipakmed']
    )

    (
        caminhos_h,
        classes_h,
        datasets_h,
        splits_h
    ) = coletar_herlev(
        caminhos_base['herlev']
    )

    df_sipakmed = aplicar_mapeamento_bethesda(
        pd.DataFrame({
            'filepath': caminhos_s,
            'original_class': classes_s,
            'dataset': datasets_s
        })
    )

    df_herlev = aplicar_mapeamento_bethesda(
        pd.DataFrame({
            'filepath': caminhos_h,
            'original_class': classes_h,
            'dataset': datasets_h,
            'split_original': splits_h
        })
    )

    nomes_classes = sorted(
        set(
            BETHESDA_MAPPING.values()
        )
    )

    mapa_classes = {
        nome: i
        for i, nome in enumerate(
            nomes_classes
        )
    }

    df_sipakmed[
        'label'
    ] = df_sipakmed[
        'target_class'
    ].map(mapa_classes)

    df_herlev[
        'label'
    ] = df_herlev[
        'target_class'
    ].map(mapa_classes)

    df_sipakmed[
        'patient_id'
    ] = df_sipakmed[
        'filepath'
    ].apply(extrair_cell_id)

    df_herlev[
        'patient_id'
    ] = df_herlev[
        'filepath'
    ]

    pool_treino_her = df_herlev[
        df_herlev[
            'split_original'
        ] == 'train'
    ].copy()

    teste_her = df_herlev[
        df_herlev[
            'split_original'
        ] == 'test'
    ].copy()

    proporcao_teste_herlev = (
        len(teste_her)
        / len(df_herlev)
    )

    (
        treino_residual_sip,
        teste_sip
    ) = split_por_grupo_estratificado(
        df_sipakmed,
        col_grupo='patient_id',
        col_classe_original='original_class',
        tamanho_teste=proporcao_teste_herlev,
        estado_aleatorio=estado_aleatorio
    )

    teste_df = pd.concat(
        [
            teste_sip,
            teste_her
        ]
    ).reset_index(drop=True)

    pool_treino_combinado = pd.concat(
        [
            treino_residual_sip,
            pool_treino_her
        ]
    ).reset_index(drop=True)

    total_imagens = (
        len(df_sipakmed)
        + len(df_herlev)
    )

    tamanho_alvo_val = int(
        total_imagens * 0.15
    )

    proporcao_val_no_pool = (
        tamanho_alvo_val
        / len(pool_treino_combinado)
    )

    (
        treino_df,
        val_df
    ) = split_por_grupo_estratificado(
        pool_treino_combinado,
        col_grupo='patient_id',
        col_classe_original='original_class',
        tamanho_teste=proporcao_val_no_pool,
        estado_aleatorio=estado_aleatorio
    )

    print(
        f"\nClasses Bethesda "
        f"({len(nomes_classes)}): "
        f"{nomes_classes}"
    )

    print(
        f"Classes originais "
        f"({len(NATIVE_CLASSES)}): "
        f"{sorted(NATIVE_CLASSES)}"
    )

    exibir_distribuicao(
        treino_df,
        "Treino"
    )

    exibir_distribuicao(
        val_df,
        "Validação"
    )

    exibir_distribuicao(
        teste_df,
        "Teste"
    )

    verificar_prior_shift(
        treino_df,
        val_df,
        teste_df
    )

    if aplicar_clahe:
        treino_df = aplicar_pipeline_clahe(
            treino_df,
            'train'
        )

        val_df = aplicar_pipeline_clahe(
            val_df,
            'val'
        )

        teste_df = aplicar_pipeline_clahe(
            teste_df,
            'test'
        )

        sufixo = '_clahe.csv'

    else:
        sufixo = '.csv'

    os.makedirs(
        dir_saida,
        exist_ok=True
    )

    treino_df.to_csv(
        os.path.join(
            dir_saida,
            f'train_split{sufixo}'
        ),
        index=False
    )

    val_df.to_csv(
        os.path.join(
            dir_saida,
            f'val_split{sufixo}'
        ),
        index=False
    )

    teste_df.to_csv(
        os.path.join(
            dir_saida,
            f'test_split{sufixo}'
        ),
        index=False
    )

    print(
        f"\nArquivos CSV gerados em "
        f"'{dir_saida}' com sufixo "
        f"'{sufixo}'."
    )


if __name__ == '__main__':
    preparar_splits()