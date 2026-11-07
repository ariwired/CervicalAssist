"""Validação estatística das partições: *prior shift*, vazamento e viés de domínio.

Gera ``relatorio_validacao<sufixo>.md`` com seis verificações: qui-quadrado
de homogeneidade, divergência de Jensen-Shannon, entropia de Shannon,
interseção de caminhos, interseção de grupos (``patient_id``) e
predominância de uma base por classe.

Uso::

    python -m cervicalassist.research.pipeline.validar_splits
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency

DIR_SPLITS = 'data/splits'
DIR_SAIDA = 'data/splits'
LIMIAR_JSD = 0.02
LIMIAR_P_VALOR = 0.05
LIMIAR_DOMINIO_PCT = 90.0


def carregar_splits(dir_splits: str = DIR_SPLITS, sufixo: str = '_clahe') -> dict:
    """Lê ``train``, ``val`` e ``test`` de ``dir_splits``.

    Raises:
        FileNotFoundError: Se algum CSV faltar.
    """
    splits = {}
    for nome in ('train', 'val', 'test'):
        caminho = os.path.join(dir_splits, f'{nome}_split{sufixo}.csv')
        if not os.path.exists(caminho):
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        splits[nome] = pd.read_csv(caminho, dtype={'patient_id': str})
    return splits


def teste_qui_quadrado(df_total: pd.DataFrame, splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Qui-quadrado de homogeneidade de cada partição contra o restante da população."""
    classes = sorted(df_total[col].unique())
    total = df_total[col].value_counts().reindex(classes, fill_value=0)
    resultados = []
    for nome, df in splits.items():
        contagem = df[col].value_counts().reindex(classes, fill_value=0)
        estatistica, p_valor, gl, _ = chi2_contingency(np.array([contagem.values, (total - contagem).values]))
        resultados.append({'split': nome, 'estatistica_chi2': estatistica, 'graus_liberdade': gl,
                           'p_valor': p_valor, 'passou': p_valor >= LIMIAR_P_VALOR})
    return pd.DataFrame(resultados)


def calcular_jsd(df_total: pd.DataFrame, splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Divergência de Jensen-Shannon (base 2) entre partições e contra a população."""
    classes = sorted(df_total[col].unique())

    def proporcoes(df):
        return df[col].value_counts(normalize=True).reindex(classes, fill_value=0).values

    prop_total = proporcoes(df_total)
    props = {nome: proporcoes(df) for nome, df in splits.items()}
    resultados = [
        {'comparacao': f'{nome}_vs_populacao_total', 'jsd': jensenshannon(p, prop_total, base=2)}
        for nome, p in props.items()
    ]
    nomes = list(props)
    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            resultados.append({'comparacao': f'{nomes[i]}_vs_{nomes[j]}',
                               'jsd': jensenshannon(props[nomes[i]], props[nomes[j]], base=2)})
    df = pd.DataFrame(resultados)
    df['passou'] = df['jsd'] < LIMIAR_JSD
    return df


def calcular_entropia(splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Entropia de Shannon da distribuição de classes e razão H/H_max por partição."""
    resultados = []
    for nome, df in splits.items():
        p = df[col].value_counts(normalize=True).values
        p = p[p > 0]
        n_classes = df[col].nunique()
        h_max = np.log2(n_classes)
        h = -np.sum(p * np.log2(p))
        resultados.append({'split': nome, 'n_classes': n_classes, 'entropia': h, 'entropia_maxima': h_max,
                           'razao_h_hmax': h / h_max if h_max > 0 else np.nan})
    return pd.DataFrame(resultados)


def _checar_intersecoes(splits: dict, col: str, tipo: str) -> pd.DataFrame:
    conjuntos = {nome: set(df[col]) for nome, df in splits.items()}
    nomes = list(conjuntos)
    pares = [(f'{nomes[i]} ∩ {nomes[j]}', conjuntos[nomes[i]] & conjuntos[nomes[j]])
             for i in range(len(nomes)) for j in range(i + 1, len(nomes))]
    if len(nomes) >= 3:
        pares.append((' ∩ '.join(nomes), set.intersection(*conjuntos.values())))
    return pd.DataFrame([
        {'comparacao': nome, 'tipo': tipo, 'n_intersecao': len(inter), 'passou': not inter,
         'observacao': '' if not inter else f"{len(inter)} valores duplicados: {sorted(inter)[:5]}"}
        for nome, inter in pares
    ])


def checar_leakage_paths(splits: dict, col: str = 'filepath') -> pd.DataFrame:
    """Interseção de arquivos entre partições (deve ser vazia)."""
    return _checar_intersecoes(splits, col, 'paths')


def checar_leakage_cells(splits: dict, col: str = 'patient_id') -> pd.DataFrame:
    """Interseção de grupos (``patient_id``) entre partições (deve ser vazia)."""
    if not all(col in df.columns for df in splits.values()):
        return pd.DataFrame([{'comparacao': 'N/A', 'tipo': 'grupos', 'n_intersecao': None,
                              'passou': None, 'observacao': f'coluna {col} ausente'}])
    return _checar_intersecoes(splits, col, 'grupos')


def checar_domain_shift(df_total: pd.DataFrame, col_classe: str = 'target_class', col_dominio: str = 'dataset') -> pd.DataFrame:
    """Aponta classes compostas por mais de 90% de uma única base de origem."""
    if col_dominio not in df_total.columns:
        return pd.DataFrame()
    cruzamento = pd.crosstab(df_total[col_classe], df_total[col_dominio], normalize='index') * 100
    resultados = []
    for classe in cruzamento.index:
        linha = cruzamento.loc[classe]
        resultados.append({
            'classe': classe,
            'dataset_dominante_pct': linha.max(),
            'distribuicao': ", ".join(f"{dom}: {v:.1f}%" for dom, v in linha.items() if v > 0),
            'passou': linha.max() <= LIMIAR_DOMINIO_PCT,
        })
    return pd.DataFrame(resultados)


def _status_md(passou) -> str:
    if passou is None:
        return 'N/A'
    return 'PASSOU' if passou else 'FALHOU'


def _tabela(df: pd.DataFrame, colunas: list[str], formatos: dict | None = None) -> str:
    t = df.copy()
    for col, fmt in (formatos or {}).items():
        t[col] = t[col].map(fmt)
    if 'passou' in t.columns:
        t['status'] = t['passou'].map(_status_md)
    return t[[c for c in colunas if c in t.columns]].to_markdown(index=False)


def gerar_relatorio(df_qui2, df_jsd, df_entropia, df_leak_paths, df_leak_cells, df_domain,
                    dir_saida: str = DIR_SAIDA, sufixo: str = '_clahe') -> str:
    """Monta e grava o relatório Markdown; devolve o texto."""
    f4 = '{:.4f}'.format
    secoes = [
        '# Relatório de Validação dos Splits\n',
        'Verifica (1) ausência de Prior Probability Shift entre treino, validação e teste, '
        '(2) ausência de vazamento entre eles e (3) dependência entre classe e base de origem.\n',
        '## 1. Teste Qui-Quadrado de Homogeneidade\n',
        f'H0: a distribuição de classes do split é igual à da população total. Limiar: p ≥ {LIMIAR_P_VALOR}.\n',
        _tabela(df_qui2, ['split', 'estatistica_chi2', 'graus_liberdade', 'p_valor', 'status'],
                {'p_valor': f4, 'estatistica_chi2': f4}),
        f'\n## 2. Divergência de Jensen-Shannon (JSD)\n\nLimiar de referência: JSD < {LIMIAR_JSD}.\n',
        _tabela(df_jsd, ['comparacao', 'jsd', 'status'], {'jsd': f4}),
        '\n## 3. Entropia de Shannon (desbalanceamento)\n',
        'Razão H/H_max próxima de 1 indica distribuição balanceada; valores baixos motivam pesos na perda.\n',
        _tabela(df_entropia, ['split', 'n_classes', 'entropia', 'entropia_maxima', 'razao_h_hmax'],
                {'entropia': f4, 'entropia_maxima': f4, 'razao_h_hmax': f4}),
        '\n## 4. Vazamento — interseção de caminhos de imagens\n\nA interseção dos caminhos deve ser vazia.\n',
        _tabela(df_leak_paths, ['comparacao', 'n_intersecao', 'status', 'observacao']),
        '\n## 5. Vazamento — interseção de grupos (patient_id)\n',
        'A interseção de grupos entre splits deve ser vazia. No SIPaKMeD, o grupo é a imagem-mãe dos recortes '
        '(prefixo do nome do arquivo); no Herlev, é a imagem-fonte (prefixo `NNNNNNNNN-NNNNNNNNN`). Nenhuma das '
        'bases traz identificador de paciente, de modo que a verificação garante isolamento por imagem de '
        'origem, não por paciente. O split `test` do Herlev é o oficial da base, por isso um grupo pode cruzar '
        'treino e teste.\n',
        _tabela(df_leak_cells, ['comparacao', 'tipo', 'n_intersecao', 'status', 'observacao']),
        '\n## 6. Viés de Domínio\n',
        f'Verifica se alguma classe Bethesda é composta por mais de {LIMIAR_DOMINIO_PCT:.0f}% de imagens de uma '
        'única base. Se falhar, o modelo pode aprender características da base (microscópio, coloração, '
        'resolução) em vez de características celulares.\n',
        _tabela(df_domain, ['classe', 'dataset_dominante_pct', 'distribuicao', 'status'],
                {'dataset_dominante_pct': lambda x: f'{x:.1f}%'}),
        '',
    ]
    relatorio = '\n'.join(secoes)
    os.makedirs(dir_saida, exist_ok=True)
    caminho = os.path.join(dir_saida, f'relatorio_validacao{sufixo}.md')
    with open(caminho, 'w', encoding='utf-8') as f:
        f.write(relatorio)
    print(f"\nRelatório gerado em '{caminho}'")
    return relatorio


def validar(dir_splits: str = DIR_SPLITS, dir_saida: str = DIR_SAIDA, sufixo: str = '_clahe') -> None:
    """Executa todas as verificações e grava o relatório."""
    splits = carregar_splits(dir_splits, sufixo=sufixo)
    df_total = pd.concat(splits.values(), ignore_index=True)
    df_domain = checar_domain_shift(df_total)
    print(df_domain.to_string(index=False))
    gerar_relatorio(
        teste_qui_quadrado(df_total, splits),
        calcular_jsd(df_total, splits),
        calcular_entropia(splits),
        checar_leakage_paths(splits),
        checar_leakage_cells(splits),
        df_domain,
        dir_saida,
        sufixo,
    )


if __name__ == '__main__':
    validar()
