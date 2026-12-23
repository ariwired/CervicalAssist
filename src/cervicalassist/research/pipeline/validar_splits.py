"""Validação das partições da iniciação científica: distribuição das classes e vazamento."""

import os
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from scipy.spatial.distance import jensenshannon

DIR_SPLITS = 'data/splits'
DIR_SAIDA = 'data/splits'
LIMIAR_JSD = 0.02
LIMIAR_P_VALOR = 0.05


def carregar_splits(dir_splits: str = DIR_SPLITS, sufixo: str = '_clahe') -> dict:
    """Lê os três CSV de partição."""
    splits = {}
    for nome in ['train', 'val', 'test']:
        caminho = os.path.join(dir_splits, f'{nome}_split{sufixo}.csv')
        if not os.path.exists(caminho):
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        splits[nome] = pd.read_csv(caminho)
    return splits


def distribuicao_classes(df: pd.DataFrame, col: str = 'target_class') -> pd.Series:
    """Contagem de células por classe."""
    return df[col].value_counts().sort_index()


def teste_qui_quadrado(df_total: pd.DataFrame, splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Compara as classes de cada partição com as do restante dos dados."""
    classes_ordenadas = sorted(df_total[col].unique())
    contagem_total = df_total[col].value_counts().reindex(classes_ordenadas, fill_value=0)

    resultados = []
    for nome, df_split in splits.items():
        contagem_split = df_split[col].value_counts().reindex(classes_ordenadas, fill_value=0)

        contagem_resto = contagem_total - contagem_split
        tabela = np.array([contagem_split.values, contagem_resto.values])

        estatistica, p_valor, gl, _ = chi2_contingency(tabela)
        resultados.append({
            'split': nome,
            'estatistica_chi2': estatistica,
            'graus_liberdade': gl,
            'p_valor': p_valor,
            'passou': p_valor >= LIMIAR_P_VALOR
        })

    return pd.DataFrame(resultados)


def calcular_jsd(df_total: pd.DataFrame, splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Distância de Jensen-Shannon entre as distribuições de classes das partições."""
    classes_ordenadas = sorted(df_total[col].unique())

    def proporcoes(df):
        return df[col].value_counts(normalize=True).reindex(classes_ordenadas, fill_value=0).values

    prop_total = proporcoes(df_total)
    prop_splits = {nome: proporcoes(df) for nome, df in splits.items()}

    resultados = []

    for nome, prop in prop_splits.items():
        jsd = jensenshannon(prop, prop_total, base=2)
        resultados.append({
            'comparacao': f'{nome}_vs_populacao_total',
            'jsd': jsd,
            'passou': jsd < LIMIAR_JSD
        })

    nomes = list(prop_splits.keys())
    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            n1, n2 = nomes[i], nomes[j]
            jsd = jensenshannon(prop_splits[n1], prop_splits[n2], base=2)
            resultados.append({
                'comparacao': f'{n1}_vs_{n2}',
                'jsd': jsd,
                'passou': jsd < LIMIAR_JSD
            })

    return pd.DataFrame(resultados)


def calcular_entropia(splits: dict, col: str = 'target_class') -> pd.DataFrame:
    """Entropia das classes de cada partição, também como fração da máxima."""
    resultados = []
    for nome, df in splits.items():
        proporcoes = df[col].value_counts(normalize=True).values
        proporcoes = proporcoes[proporcoes > 0]

        n_classes = df[col].nunique()
        h_max = np.log2(n_classes)

        entropia = -np.sum(proporcoes * np.log2(proporcoes))
        razao = entropia / h_max if h_max > 0 else np.nan

        resultados.append({
            'split': nome,
            'n_classes': n_classes,
            'entropia': entropia,
            'entropia_maxima': h_max,
            'razao_h_hmax': razao
        })

    return pd.DataFrame(resultados)


def checar_leakage_paths(splits: dict, col: str = 'filepath') -> pd.DataFrame:
    """Procura arquivos repetidos entre partições."""
    return _checar_intersecoes(splits, col, 'paths')


def checar_leakage_cells(splits: dict, col: str = 'patient_id') -> pd.DataFrame:
    """Procura grupos repetidos entre partições."""
    if not all(col in df.columns for df in splits.values()):
        return pd.DataFrame([{
            'comparacao': 'N/A',
            'tipo': 'cells',
            'n_intersecao': None,
            'passou': None,
        }])

    return _checar_intersecoes(splits, col, 'cells')

def checar_domain_shift(df_total: pd.DataFrame, col_classe: str = 'target_class', col_dominio: str = 'dataset') -> pd.DataFrame:
    """Informa as classes em que uma só base passa de 90% das células."""
    if col_dominio not in df_total.columns:
        return pd.DataFrame()
        
    cruzamento = pd.crosstab(df_total[col_classe], df_total[col_dominio], normalize='index') * 100
    resultados = []
    
    for classe in cruzamento.index:
        dominios_str = ", ".join([f"{dom}: {cruzamento.loc[classe, dom]:.1f}%" for dom in cruzamento.columns if cruzamento.loc[classe, dom] > 0])
        
        max_dominio = cruzamento.loc[classe].max()
        passou = max_dominio <= 90.0
        
        resultados.append({
            'classe': classe,
            'dataset_dominante_pct': max_dominio,
            'distribuicao': dominios_str,
            'passou': passou
        })
        
    return pd.DataFrame(resultados)

def _checar_intersecoes(splits: dict, col: str, tipo: str) -> pd.DataFrame:
    """Conta os valores comuns a cada par de partições e às três."""
    conjuntos = {nome: set(df[col]) for nome, df in splits.items()}
    nomes = list(conjuntos.keys())
    resultados = []

    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            n1, n2 = nomes[i], nomes[j]
            intersecao = conjuntos[n1] & conjuntos[n2]
            resultados.append({
                'comparacao': f'{n1} ∩ {n2}',
                'tipo': tipo,
                'n_intersecao': len(intersecao),
                'passou': len(intersecao) == 0,
                'observacao': '' if len(intersecao) == 0 else f"{len(intersecao)} valores duplicados encontrados"
            })

    if len(nomes) >= 3:
        intersecao_global = set.intersection(*conjuntos.values())
        resultados.append({
            'comparacao': ' ∩ '.join(nomes),
            'tipo': tipo,
            'n_intersecao': len(intersecao_global),
            'passou': len(intersecao_global) == 0,
            'observacao': '' if len(intersecao_global) == 0 else f"{len(intersecao_global)} valores duplicados encontrados"
        })

    return pd.DataFrame(resultados)


def _status_md(passou) -> str:
    """Texto do resultado de uma verificação."""
    if passou is None:
        return 'N/A'
    return 'PASSOU' if passou else 'FALHOU'


def gerar_relatorio(df_qui2: pd.DataFrame, df_jsd: pd.DataFrame, df_entropia: pd.DataFrame, df_leak_paths: pd.DataFrame, df_leak_cells: pd.DataFrame, df_domain: pd.DataFrame, dir_saida: str = DIR_SAIDA, sufixo: str = '_clahe') -> str:
    """Grava o relatório da validação em Markdown e devolve o seu caminho."""
    linhas = []
    linhas.append('# Relatório de Validação dos Splits\n')
    linhas.append(
        'Este relatório verifica (1) ausência de Prior Probability Shift entre os conjuntos de treino, validação e teste, e (2) ausência de Data Leakage entre eles.\n'
    )

    linhas.append('## 1. Teste Qui-Quadrado de Homogeneidade\n')
    linhas.append(
        f'H0: a distribuição de classes do split é igual à da população total. '
        f'Limiar: p_valor >= {LIMIAR_P_VALOR}.\n'
    )
    tabela = df_qui2.copy()
    tabela['p_valor'] = tabela['p_valor'].map(lambda x: f'{x:.4f}')
    tabela['estatistica_chi2'] = tabela['estatistica_chi2'].map(lambda x: f'{x:.4f}')
    tabela['status'] = tabela['passou'].map(_status_md)
    tabela = tabela[['split', 'estatistica_chi2', 'graus_liberdade', 'p_valor', 'status']]
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    linhas.append(f'\n## 2. Divergência de Jensen-Shannon (JSD)\n')
    linhas.append(f'Limiar de referência: JSD < {LIMIAR_JSD}.\n')
    tabela = df_jsd.copy()
    tabela['jsd'] = tabela['jsd'].map(lambda x: f'{x:.4f}')
    tabela['status'] = tabela['passou'].map(_status_md)
    tabela = tabela[['comparacao', 'jsd', 'status']]
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    linhas.append('\n## 3. Entropia de Shannon (desbalanceamento)\n')
    linhas.append(
        'Razão H/H_max próxima de 1 indica distribuição balanceada; valores baixos indicam desbalanceamento e motivam o uso de pesos na função de perda.\n'
    )
    tabela = df_entropia.copy()
    tabela['entropia'] = tabela['entropia'].map(lambda x: f'{x:.4f}')
    tabela['entropia_maxima'] = tabela['entropia_maxima'].map(lambda x: f'{x:.4f}')
    tabela['razao_h_hmax'] = tabela['razao_h_hmax'].map(lambda x: f'{x:.4f}')
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    linhas.append('\n## 4. Data Leakage — Interseção de caminhos de imagens\n')
    linhas.append('A interseção dos caminhos (filepath) entre splits deve ser vazia.\n')
    tabela = df_leak_paths.copy()
    tabela['status'] = tabela['passou'].map(_status_md)
    tabela = tabela[['comparacao', 'n_intersecao', 'status', 'observacao']]
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    linhas.append('\n## 5. Data Leakage — Interseção de patient_id\n')
    linhas.append('A interseção de identificadores entre splits deve ser vazia. No SIPaKMeD, patient_id corresponde ao cell_id extraído dos crops, garantindo que recortes da mesma célula permaneçam no mesmo subconjunto. Na versão histórica do pipeline utilizada neste repositório, as imagens do Herlev utilizam o próprio filepath como identificador. Portanto, essa verificação garante isolamento em nível de imagem para o Herlev, não em nível de paciente ou imagem-fonte.\n')
    tabela = df_leak_cells.copy()
    tabela['status'] = tabela['passou'].map(_status_md)
    cols = ['comparacao', 'tipo', 'n_intersecao', 'status', 'observacao']
    tabela = tabela[[c for c in cols if c in tabela.columns]]
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    linhas.append('\n## 6. Viés de Domínio (Domain Shift)\n')
    linhas.append(
        'Verifica se alguma classe Bethesda é composta quase inteiramente (>90%) por imagens de um único dataset de origem. Se falhar, o modelo corre o risco de aprender a "assinatura" do microscópio" em vez das características biológicas reais da célula.\n'
    )
    tabela = df_domain.copy()
    tabela['status'] = tabela['passou'].map(_status_md)
    tabela['dataset_dominante_pct'] = tabela['dataset_dominante_pct'].map(lambda x: f'{x:.1f}%')
    tabela = tabela[['classe', 'dataset_dominante_pct', 'distribuicao', 'status']]
    linhas.append(tabela.to_markdown(index=False))
    linhas.append('')

    relatorio = '\n'.join(linhas)

    os.makedirs(dir_saida, exist_ok=True)
    caminho_saida = os.path.join(dir_saida, f'relatorio_validacao{sufixo}.md')
    with open(caminho_saida, 'w', encoding='utf-8') as f:
        f.write(relatorio)

    print(f"\nRelatório gerado em '{caminho_saida}'")
    return relatorio


def validar(dir_splits: str = DIR_SPLITS, dir_saida: str = DIR_SAIDA, sufixo: str = '_clahe') -> None:
    """Executa todas as verificações das partições e grava o relatório."""
    splits = carregar_splits(dir_splits, sufixo=sufixo)
    df_total = pd.concat(splits.values(), ignore_index=True)

    print("Executando Teste Qui-Quadrado de Homogeneidade...")
    df_qui2 = teste_qui_quadrado(df_total, splits)

    print("\nCalculando Divergência de Jensen-Shannon...")
    df_jsd = calcular_jsd(df_total, splits)

    print("\nCalculando Entropia de Shannon...")
    df_entropia = calcular_entropia(splits)

    print("\nVerificando Data Leakage (caminhos de imagens)...")
    df_leak_paths = checar_leakage_paths(splits)

    print("\nVerificando Data Leakage (cell_id)...")
    df_leak_cells = checar_leakage_cells(splits)
    
    print("\nVerificando Viés de Domínio por Dataset...")
    df_domain = checar_domain_shift(df_total)
    print(df_domain.to_string(index=False))

    gerar_relatorio(df_qui2, df_jsd, df_entropia, df_leak_paths, df_leak_cells, df_domain, dir_saida, sufixo)


if __name__ == '__main__':
    validar()