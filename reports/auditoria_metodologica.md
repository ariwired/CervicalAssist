# Auditoria metodológica

Verificação dos pontos críticos da metodologia herdada da iniciação científica, com o que foi feito em cada um. Os números estão nos artefatos indicados; este documento não repete valores.

## 1. Geração canônica dos experimentos

- Achado: havia pelo menos duas gerações de experimentos incompatíveis (teste de 1.092 células no CervicalAssist; teste de 1.540 linhas e predições de 675 células no repositório de pesquisa), com campeões diferentes de meta-modelo e checkpoints fora dos repositórios.
- Verificação: os três checkpoints `*_best.pth` foram inferidos, com o pré-processamento do manifesto, sobre todas as células de validação e de teste da geração de 1.092 e comparados com as probabilidades salvas (`scripts/reproduce_generation.py`).
- Resultado: reprodução abaixo da tolerância em todas as células e nenhuma troca de classe prevista (`outputs/metrics/generation_reproduction.json`). A geração de 1.092 é a canônica.
- Ação: `models/model_manifest.json` recebeu `canonical_generation` (splits com contagens e hashes, predições registradas) e `checkpoint_sha256` dos três modelos e `meta_model_sha256`. O carregamento falha se o hash divergir. Os splits foram reconstruídos em `data/splits/` (`scripts/build_splits.py`).

## 2. Vazamento de grupos no Herlev

- Hipótese: recortes com o mesmo prefixo `AAAAAAAAA-BBBBBBBBB` vêm do mesmo campo de imagem. A hipótese não pôde ser confirmada por documentação da base e foi adotada como conservadora: o prefixo é o grupo em toda reamostragem e teste agrupado.
- Verificação na geração canônica (`scripts/audit_groups.py`, `outputs/metrics/audit_groups.json`): nenhum grupo compartilhado entre treino e validação e entre validação e teste; um grupo compartilhado entre treino e teste, com uma célula no teste. O vazamento grande relatado para a outra geração não ocorre na canônica, porque a validação do Herlev saiu da partição original de treino e o teste da partição original de teste.
- Sensibilidade: métricas do teste sem a célula do grupo vazado (`internal_sensitivity.json`).
- OOF do meta-modelo: não foi possível atribuir as linhas do OOF às dobras (ver limitações em `reports/desvios_de_protocolo.md`). Dentro do treino há grupos do Herlev com mais de uma célula; como o OOF da IC usou o arquivo como grupo, células irmãs podem ter ficado em dobras diferentes. Declarado como limitação do meta-modelo.

## 3. Grupos do SIPaKMeD

- O grupo é `(classe nativa, número da imagem de agrupamento)`. Não há interseção entre partições, nem por classe e número, nem só por número (`audit_groups.json`).

## 4. Seleção do meta-modelo

- O critério da IC está no código: maior F1 macro na validação cruzada, entre RandomForest, regressão logística e GradientBoosting. Os registros salvos dessa escolha são de execuções anteriores e apontam RandomForest ou GradientBoosting; aplicada às predições fora das dobras que treinaram o meta-modelo usado, a mesma regra escolhe a regressão logística. A escolha do meta-modelo usado não ficou registrada.
- A regressão logística foi fixada como meta-modelo primário pelo requisito de explicação local aditiva e exata, registrado em `configs/protocol_cric.yaml` antes do CRIC. RandomForest e GradientBoosting com os hiperparâmetros registrados aparecem como sensibilidade (`internal_meta_model_sensitivity.json` e `external_sensitivity.json`).
- As métricas de teste do stacking são declaradas como não livres de seleção.

## 5. Comparador da H1

- Escolhido pela sensibilidade para HSIL na validação canônica, antes do CRIC (`validation_selection.json`), e fixado no protocolo.

## 6. Origem da imagem escolhida pelo usuário

- A interface usa o perfil "Externo" por padrão; os perfis por base ficam em opções avançadas, marcados como reprodução de pesquisa e com aviso. No CRIC, o perfil primário é o externo e clipLimit 1,0 é sensibilidade.

## 7. Confundimento entre HSIL e Herlev

- Todas as métricas internas são relatadas por origem ao lado do agregado.
- Teste de atalho: regressão logística prevendo a origem a partir das nove probabilidades, restrita a LSIL e NILM da validação, com validação cruzada agrupada e IC por bootstrap agrupado (`internal_sensitivity.json`).
- No CRIC, rótulos Bethesda nativos permitem verificar se a sensibilidade para HSIL cai mais que a das outras classes (`external_h2.json`).

## 8. Estatística da IC

- Reimplementada em `src/cervicalassist/evaluation/` com bootstrap agrupado e estratificado, McNemar exato e agrupado, Holm, kappas com IC, calibração e cobertura-risco. Cada grandeza tem implementação independente de verificação e testes com valores conhecidos (`tests/evaluation/`).
- Os números da tabela da IC foram reproduzidos a partir das predições canônicas (`internal_ic_reproduction.json`, teste `tests/evaluation/test_ic_reproduction.py`). Os p-valores de McNemar publicados correspondem ao qui-quadrado com correção de continuidade.

## 9. Artefatos e integridade

- Hashes preenchidos e verificados antes de abrir checkpoints e o meta-modelo (que usa pickle). A API não sobe o motor se algum hash divergir e `/health` responde 503 com o motivo.
- Cada análise persiste versão do modelo, hashes dos artefatos, versão do código e versão e hash da política de triagem.

## 10. Ambiente

- Python 3.12, torch 2.5.1+cu121, torchvision 0.20.1, scikit-learn 1.7.2 e numpy 1.26.4, iguais aos do manifesto. Cada artefato do ledger registra versões, plataforma e commit. As versões estão fixadas em `requirements.lock`.

## Mapeamento TRIPOD+AI e CLAIM 2024 (itens aplicáveis)

| Item | Status | Evidência |
|---|---|---|
| Título e resumo identificam desenvolvimento ou validação, população e desfecho | parcial | tratado no texto da monografia |
| Fontes de dados, datas e licenças | atendido | README, `protocol_cric.yaml` |
| Critérios de elegibilidade e mapeamento de rótulos para Bethesda | atendido | `domain/bethesda.py`, `external/cric/dataset.py` |
| Desfecho e padrão de referência | atendido | rótulos nativos das bases; harmonização declarada como limitação |
| Preditores e pré-processamento | atendido | manifesto, `inference/preprocessing.py` |
| Tamanho amostral e poder | atendido | `external_design.json` (antes da inferência) |
| Dados ausentes e exclusões | atendido | `outputs/cric/exclusions.csv` |
| Partição dos dados sem vazamento | atendido com limitação | `audit_groups.json`; OOF não verificável |
| Especificação do modelo e do meta-modelo | atendido | manifesto, proveniência do meta-modelo |
| Medidas de desempenho com IC | atendido | `internal_*.json`, `external_*.json` |
| Calibração | atendido | idem |
| Análises de subgrupo (origem) | atendido | idem |
| Avaliação externa independente | atendido | CRIC, protocolo congelado em commit anterior à inferência |
| Comparação com o desempenho de referência | atendido | comparador definido na validação |
| Análise de falhas e casos | atendido | pranchas em `outputs/figures/xai/` |
| Explicabilidade | atendido, exploratória | `xai_quantitative.json` |
| Equidade e grupos sensíveis | não se aplica | bases sem dados demográficos |
| Disponibilidade de código e modelo | atendido | repositório; pesos fora do git |
| Uso pretendido e integração ao fluxo | atendido | README, página "Sobre o modelo" |
| Avaliação com usuários | não atendido | fora do escopo ético |
| Limitações | atendido | README |
