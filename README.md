# CervicalAssist

Aplicação web de apoio à triagem citológica do colo do útero. O sistema recebe imagens de células já recortadas; o recorte é feito antes, fora dele. Para cada célula, o sistema sugere uma classe do Sistema Bethesda, mostra o que pesou na sugestão, ordena a fila de revisão e registra a decisão do profissional. As classes são três: negativa (NILM), lesão de baixo grau (LSIL) e lesão de alto grau (HSIL).

É o protótipo de pesquisa de um trabalho de conclusão de curso. Não tem validação clínica, não emite laudo e não substitui o citopatologista.

## O problema

O Instituto Nacional de Câncer estima cerca de 19 mil casos novos de câncer do colo do útero por ano no Brasil entre 2026 e 2028, o terceiro tipo mais incidente entre as mulheres do país (INCA, 2026). O SUS incorporou em 2024 o teste molecular para HPV (Brasil, 2024), e as diretrizes de 2025 o adotaram como exame primário (Brasil, 2025). A citologia passou a ser o exame de triagem das mulheres com teste positivo. A leitura da lâmina continua manual: um profissional examina as células ao microscópio e as classifica pelo Sistema Bethesda (Nayar e Wilbur, 2017). É um trabalho demorado e subjetivo (Rezende et al., 2021).

Redes neurais passam de 99% de acurácia na base SIPaKMeD e ficam entre 95% e 99% na base Herlev quando treino e teste vêm da mesma base (Bhatt et al., 2021; Kaur et al., 2025). Esses números não dizem como o modelo se sai com lâminas de outro laboratório, que têm outra coloração e outro equipamento de captura. Uma revisão de 77 estudos publicados entre 2022 e 2025 encontrou o SIPaKMeD e o Herlev como as bases mais usadas e apontou a pouca representatividade clínica das bases (Valles-Coral et al., 2026).

A explicação também fica incompleta quando várias redes são combinadas: um mapa de calor por rede não mostra por que a sugestão final foi aquela.

### O que o protótipo busca resolver

O CervicalAssist permite estudar o apoio à leitura dessas células num computador comum, com a decisão mantida com o profissional. O sistema:

- sugere uma classe para cada célula a partir de três redes, ResNet50 (He et al., 2016), EfficientNet-B0 (Tan e Le, 2019) e ViT-B/16 (Dosovitskiy et al., 2021), combinadas por uma regressão logística (*stacking*; Wolpert, 1992);
- explica a sugestão em dois níveis: um mapa Grad-CAM por rede (Selvaraju et al., 2017) e a contribuição de cada rede para a pontuação final, cuja soma com o termo constante dá a pontuação exata;
- separa as células em revisão prioritária, inconclusiva e rotina, e ordena os casos pela prioridade e pelo maior risco de HSIL;
- grava a decisão do profissional sem alterar a sugestão, num histórico que só aceita inserção.

### O que a avaliação mostrou

As redes foram treinadas com o SIPaKMeD (Plissiti et al., 2018) e o Herlev (Jantzen et al., 2005) e avaliadas no CRIC (Rezende et al., 2021), base que não participou do desenvolvimento, com protocolo registrado antes da inferência. Todas as células HSIL do desenvolvimento vêm do Herlev.

A sensibilidade da combinação para HSIL foi de 73,47% no teste interno e de 21,79% no CRIC, e no CRIC a EfficientNet-B0 e a ViT-B/16 isoladas superaram a combinação. O valor externo varia com o tamanho do recorte: 38,52% com janela de 105 pixels e 1,29% com janela de 210 pixels, contra os 140 pixels do protocolo. O limiar da fila foi escolhido na validação para pelo menos 95% de sensibilidade; com ele, a fila priorizou 87,07% das HSIL do teste interno e 36,52% das externas. Para isso, mandou para a revisão prioritária 67,52% das células do Herlev no teste interno e nenhuma do SIPaKMeD. Os modelos não estão prontos para uso clínico. Os desvios em relação ao planejado estão em [reports/desvios_de_protocolo.md](reports/desvios_de_protocolo.md).

O sistema trabalha com células isoladas. Não avalia a lâmina inteira nem a adequação da amostra e não reconhece ASC-US, ASC-H e carcinoma como categorias próprias. Também não tem autenticação nem ligação com o exame da paciente.

## Arquitetura

![Camadas do CervicalAssist: a interface web conversa por HTTP com a API, que chama os serviços; os serviços usam o núcleo de inferência, o banco SQLite e os arquivos de imagens e mapas; o núcleo confere os pesos pelo manifesto do modelo](docs/imagens/arquitetura.png)

O sistema tem quatro camadas:

| Camada | Onde está | O que faz |
|---|---|---|
| Interface web | `frontend/` | React com TypeScript. Mostra fila, novo caso, caso, relatório, modelo e auditoria |
| API | `src/cervicalassist/api/` | FastAPI. Passa aos serviços a criação de casos e as revisões, lê o banco nas consultas e devolve JSON, imagens e mapas |
| Serviços | `src/cervicalassist/services/` | Criam casos, processam análises, registram revisões e gravam no banco |
| Núcleo de inferência | `src/cervicalassist/{inference,models,stacking,vision,xai}/` | Pré-processamento, três redes, regressão logística e Grad-CAM. Não conhece a API nem o banco |

A política de fila fica em `src/cervicalassist/triage/`, com os limiares em [configs/triage_policy.yaml](configs/triage_policy.yaml). A avaliação dos modelos usa a mesma política e o mesmo código de pré-processamento, com uma diferença: no teste interno, o realce de contraste das células do Herlev tem limite 1,0, como no treino, e na aplicação o padrão é 2,0 para qualquer imagem.

Fora da aplicação ficam `src/cervicalassist/evaluation/` (métricas, estatística e registros), `src/cervicalassist/external/` (leitura e recorte do CRIC), `src/cervicalassist/research/` (código de treino, parte dele herdada da iniciação científica) e `scripts/` (comandos de avaliação).

### Como as partes se comunicam

1. A interface envia as imagens para `POST /api/cases`. Em desenvolvimento, o Vite repassa `/api` ao serviço; no Docker, o Nginx faz isso.
2. A API confere formato, tamanho e dimensões de cada imagem. As inválidas voltam com o motivo, e o caso segue com as demais.
3. O serviço grava o caso e as análises pendentes no SQLite e responde. O processamento continua em segundo plano, uma imagem por vez.
4. Para cada imagem, o núcleo aplica o pré-processamento, executa as três redes, combina as probabilidades e gera os mapas. O serviço aplica a política de fila e grava a sugestão, as contribuições, a prioridade e as versões usadas.
5. A interface consulta o caso a cada 1,5 segundo até o fim do processamento.
6. A decisão do profissional vai para `POST /api/analyses/{id}/review` e entra como uma nova linha. Gatilhos no banco impedem alterar ou apagar revisões e eventos de auditoria.

Antes de abrir os pesos, o sistema compara o SHA-256 de cada arquivo com o do [manifesto](models/model_manifest.json). Se algum divergir, o modelo não é carregado, `/health` informa o motivo e a interface bloqueia novos envios.

O modelo de dados e as decisões de projeto estão em [docs/arquitetura.md](docs/arquitetura.md), e as rotas, em [docs/api.md](docs/api.md).

## Protótipo web

[![Prévia da demonstração do CervicalAssist, em velocidade dobrada](docs/video/demonstracao.gif)](docs/video/demonstracao.mp4)

> **Apenas para visualização.** O vídeo usa células de bases públicas de pesquisa e um roteiro preparado. Não mostra dados que identifiquem pacientes, e as sugestões exibidas não servem para uso clínico.

A imagem acima é uma prévia sem som, em velocidade dobrada. O vídeo ([docs/video/demonstracao.mp4](docs/video/demonstracao.mp4), 2 min) mostra três partes:

- Um caso com cinco células do teste interno. As duas HSIL vão para a revisão prioritária. Numa delas aparecem os mapas de cada rede e as contribuições, e o profissional concorda com a sugestão.
- Um caso com quatro células do CRIC. O sistema sugere NILM para uma célula que é HSIL na referência; o profissional discorda, escolhe HSIL e justifica. A sugestão original continua gravada.
- A fila ordenada, a trilha de auditoria e a página com o desempenho do modelo em cada base.

As células são das bases SIPaKMeD (Plissiti et al., 2018), Herlev (Jantzen et al., 2005) e CRIC (Rezende et al., 2021; licença CC BY 4.0).

## Como executar

Requisitos: Python 3.12 e Node 22.

```bash
python -m venv .venv
source .venv/bin/activate         # PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
npm ci --prefix frontend
```

Para GPU, instale o PyTorch com o índice CUDA correspondente (por exemplo `cu121`). As versões exatas usadas nos resultados estão em [requirements.lock](requirements.lock).

Os pesos das redes não são distribuídos com o repositório. Com `resnet50_best.pth`, `efficientnet_best.pth` e `vit_best.pth` em `results/models/`, inicie os dois processos, cada um num terminal:

```bash
uvicorn cervicalassist.api.main:app_factory --factory --port 8000
npm run dev --prefix frontend     # http://localhost:5173
```

Sem os pesos, troque o primeiro comando por um servidor com pesos aleatórios. As sugestões dele não têm significado, mas a interface funciona inteira:

```bash
python scripts/serve_synthetic.py --port 8000
```

Com Docker, os pesos são montados como volume somente leitura a partir de `CERVICALASSIST_WEIGHTS_DIR`, e o serviço roda em CPU. Sem os pesos, o serviço fica indisponível e a interface não sobe:

```bash
cp .env.example .env
docker compose up --build         # http://localhost:8080
```

### Testes

```bash
pytest --cov
cd frontend
npm test
npm run build                     # o teste de ponta a ponta usa a versão compilada
npx playwright install chromium
npm run e2e
```

Os testes da API usam pesos sintéticos. Os que dependem dos pesos reais só rodam quando os arquivos estão no disco.

## Reprodução dos resultados

As bases ficam fora do repositório, em `~/datasets` ou no caminho da variável `CERVICALASSIST_DATASETS`, nas pastas `Sipakmed/`, `Herlev/` e `CRIC/`. Cada comando de avaliação grava um registro em `outputs/metrics/` com semente, commit, versões e hashes dos insumos. Os argumentos de cada script estão no seu cabeçalho ou em `--help`.

Duas etapas já foram executadas e não devem ser repetidas: a escolha na validação regrava a política de fila com a data do dia, o que muda o seu hash e bloqueia a avaliação externa, e o congelamento recusa um protocolo que já existe.

| Etapa | Comando |
|---|---|
| Predições a partir dos pesos | `python scripts/reproduce_generation.py` |
| Partições | `python scripts/build_splits.py` |
| Grupos presentes em mais de uma partição | `python scripts/audit_groups.py` |
| Comparador, limiares e temperaturas, na validação (não repetir) | `python scripts/select_on_validation.py` |
| Avaliação interna | `python scripts/evaluate_internal.py` |
| Download do CRIC | `python scripts/download_cric.py` |
| Desenho da avaliação externa, só com rótulos | `python scripts/describe_cric.py` |
| Congelamento do protocolo (não repetir) | `python scripts/freeze_protocol.py --margin 0.05 --ethics-note "..."` |
| Recortes do CRIC | `python scripts/prepare_cric.py` |
| Avaliação externa | `python scripts/evaluate_external.py` |
| Mapas Grad-CAM, uma etapa por vez | `python scripts/evaluate_xai.py --primary-side 140 --stage sanity` (e `concentration`, `removal`, `cric`, `plates`) |
| Modelo 2, treinado também com o CRIC (exploratório) | `python scripts/model2_build_splits.py`, `model2_train.py` e `model2_evaluate.py` |
| Imagem de campo inteiro (exploratório) | `python scripts/fullfield_build.py`, `fullfield_detect.py`, `fullfield_train.py`, `fullfield_infer.py` e `fullfield_evaluate.py`; o de detecção roda no ambiente de `requirements-detect.lock` |
| Latência | `python scripts/benchmark_latency.py` |
| Testes, cobertura e acessibilidade | `python scripts/collect_engineering.py` |
| Relatório de resultados, gravado em `reports/resultados.md` | `python scripts/build_results.py` |
| Conferência de todos os números | `python scripts/verify_results.py` |

O protocolo da avaliação externa ([configs/protocol_cric.yaml](configs/protocol_cric.yaml)) foi congelado num commit próprio antes da inferência. As datas são as dos commits locais; o envio desse commit ao GitHub foi posterior à avaliação. O script de avaliação externa não roda se o hash do protocolo ou dos artefatos divergir, nem com alterações não commitadas no código. As predições no CRIC não estão no repositório; sem elas, `verify_results.py` confere só o teste interno e, se o relatório já tiver sido gerado, os números dele.

## Licença e uso

O repositório tem duas licenças:

- O código, as configurações e o meta-modelo versionado estão sob a licença [MIT](LICENSE). Pode-se usar, modificar e redistribuir, desde que o aviso de copyright e o texto da licença sejam mantidos.
- Este README, os textos de `docs/` e `reports/`, a figura da arquitetura, o vídeo, os registros e as figuras de `outputs/` e as predições de `results/` estão sob a licença [Creative Commons Atribuição 4.0 Internacional](LICENSE-CC-BY-4.0.txt) (CC BY 4.0). O uso exige citar a autoria, indicar a licença e dizer se houve mudanças.

As duas não alcançam as imagens de células, que continuam sob os termos das bases de origem, nem as bibliotecas de terceiros.

O experimento de campo inteiro usa o Ultralytics 8.4.228, distribuído sob a licença AGPL-3.0, num ambiente separado ([requirements-detect.lock](requirements-detect.lock)), chamado só por [scripts/fullfield_detect.py](scripts/fullfield_detect.py). O uso, a modificação e a redistribuição desse ambiente seguem os termos da AGPL-3.0. A aplicação e o classificador não dependem do Ultralytics.

As imagens completas das bases não estão no repositório. As listas de partição ([data/splits/](data/splits/), [data/splits_model2/](data/splits_model2/) e [data/fullfield/](data/fullfield/)) descrevem arquivos e rótulos, e as pranchas em [outputs/figures/xai/](outputs/figures/xai/) e o vídeo mostram algumas células. Esse material segue os termos de cada base:

- SIPaKMeD (Plissiti et al., 2018), usada no desenvolvimento e no teste interno. A página da base permite o uso para fins experimentais e pede a citação do artigo.
- Herlev (Jantzen et al., 2005), usada no desenvolvimento e no teste interno. A página de obtenção pede a citação do endereço da base e dos estudos relacionados.
- CRIC Cervix Cell Classification (Rezende et al., 2021), licença CC BY 4.0, com atribuição obrigatória. É a base da avaliação externa da combinação das três redes, chamada de modelo 1 nos registros. O modelo 2, análise exploratória registrada como emenda ao protocolo, usa uma partição do CRIC no treino.

As bases são distribuídas sem identificação de pacientes, e a aplicação não tem campos para esses dados. O CervicalAssist não é dispositivo médico e não deve ser usado para decisão clínica.

# Referências

Bhatt, A. R., Ganatra, A. e Kotecha, K. (2021). Cervical cancer detection in pap smear whole slide images using ConvNet with transfer learning and progressive resizing. PeerJ Computer Science, 7:e348. https://doi.org/10.7717/peerj-cs.348

Brasil. Ministério da Saúde (2024). Portaria SECTICS/MS nº 3, de 7 de março de 2024: torna pública a decisão de incorporar, no âmbito do Sistema Único de Saúde, a testagem molecular para detecção de HPV oncogênico. Diário Oficial da União, 8 mar. 2024. https://www.gov.br/saude/pt-br/assuntos/saude-de-a-a-z/h/hpv/legislacao

Brasil. Ministério da Saúde (2025). Portaria Conjunta SAES/SECTICS nº 13, de 29 de julho de 2025: aprova as Diretrizes Brasileiras para o Rastreamento do Câncer do Colo do Útero, Parte I. Diário Oficial da União. https://www.gov.br/conitec/pt-br/midias/relatorios/portaria/2025/portaria-conjunta-saes-sectics-no-13-de-29-de-julho-de-2025

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J. e Houlsby, N. (2021). An image is worth 16x16 words: transformers for image recognition at scale. In International Conference on Learning Representations (ICLR).

He, K., Zhang, X., Ren, S. e Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), p. 770-778. https://doi.org/10.1109/CVPR.2016.90

INCA (2026). Estimativa 2026: incidência de câncer no Brasil. Rio de Janeiro: Instituto Nacional de Câncer. https://www.gov.br/inca/estimativa

Jantzen, J., Norup, J., Dounias, G. e Bjerregaard, B. (2005). Pap-smear benchmark data for pattern classification. In Proceedings of Nature Inspired Smart Information Systems (NiSIS 2005), p. 1-9.

Kaur, H., Sharma, R. e Kaur, J. (2025). Comparison of deep transfer learning models for classification of cervical cancer from pap smear images. Scientific Reports, 15:3945. https://doi.org/10.1038/s41598-024-74531-0

Nayar, R. e Wilbur, D. C. (2017). The Bethesda System for Reporting Cervical Cytology: A Historical Perspective. Acta Cytologica, 61(4-5):359-372. https://doi.org/10.1159/000477556

Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O. e Charchanti, A. (2018). SIPaKMeD: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images. In Proceedings of the 25th IEEE International Conference on Image Processing (ICIP), p. 3144-3148. https://doi.org/10.1109/ICIP.2018.8451588

Rezende, M. T., Silva, R., Bernardo, F. O., Tobias, A. H. G., Oliveira, P. H. C., Machado, T. M., Costa, C. S., Medeiros, F. N. S., Ushizima, D. M., Carneiro, C. M. e Bianchi, A. G. C. (2021). CRIC searchable image database as a public platform for conventional Pap smear cytology data. Scientific Data, 8:151. https://doi.org/10.1038/s41597-021-00933-8

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. e Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), p. 618-626. https://doi.org/10.1109/ICCV.2017.74

Tan, M. e Le, Q. V. (2019). EfficientNet: rethinking model scaling for convolutional neural networks. In Proceedings of the 36th International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, v. 97, p. 6105-6114.

Valles-Coral, M. A., Pinedo, L., Rodríguez, C., Rodríguez, D., Sánchez-Dávila, K., Arévalo-Fasanando, L. e Reátegui-Lozano, N. (2026). Application of artificial intelligence in cervical cytology: a systematic review of deep learning models, datasets, and reported metrics. Frontiers in Big Data, 8:1678863. https://doi.org/10.3389/fdata.2025.1678863

Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5(2):241-259. https://doi.org/10.1016/S0893-6080(05)80023-1
