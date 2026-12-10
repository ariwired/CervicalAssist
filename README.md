# CervicalAssist

Aplicação de apoio à triagem citológica cervical. Para cada imagem de célula isolada, um ensemble de três redes (ResNet50, EfficientNet-B0 e ViT-B/16, combinadas por regressão logística) sugere uma classe Bethesda (NILM, LSIL ou HSIL), sinaliza a incerteza, ordena a fila de revisão e mostra mapas de explicação. O profissional registra a decisão final, que fica separada da sugestão.

## O que é e o que não é

- É um protótipo de pesquisa desenvolvido em trabalho de conclusão de curso, a partir de iniciação científica.
- Não tem validação clínica, não emite laudo e não substitui o citopatologista. A palavra "diagnóstico" não é usada para a saída do sistema.
- Trabalha com células isoladas. Não avalia a lâmina inteira nem a adequação da amostra, e não reconhece ASC-US, ASC-H e carcinoma como categorias próprias.

### Posicionamento no SUS

Desde 2024 o Ministério da Saúde incorporou o teste de DNA-HPV como rastreamento primário do câncer do colo do útero; a citologia passou a ser o exame de triagem das mulheres com teste positivo. O CervicalAssist foi pensado como apoio a essa citologia de triagem, não ao rastreamento primário.

## Arquitetura

Backend em Python (FastAPI, SQLAlchemy com SQLite e Alembic) sobre o motor de inferência; frontend em React com TypeScript. Detalhes em [docs/arquitetura.md](docs/arquitetura.md) e contrato da API em [docs/api.md](docs/api.md).

## Instalação

Requisitos: Python 3.12 e Node 22.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
cd frontend && npm ci && cd ..
```

Para GPU, instale o PyTorch com o índice CUDA correspondente (por exemplo `cu121`). As versões exatas usadas nos resultados estão em `requirements.lock`.

### Pesos

Os pesos não são versionados. Coloque os três checkpoints em `results/models/`:

```
results/models/resnet50_best.pth
results/models/efficientnet_best.pth
results/models/vit_best.pth
```

O SHA-256 de cada arquivo está em `models/model_manifest.json`. Se o arquivo não corresponder, o serviço não carrega o modelo e informa o motivo em `/health`.

## Execução

### Sem Docker

```bash
uvicorn cervicalassist.api.main:app_factory --factory --port 8000
cd frontend && npm run dev        # http://localhost:5173
```

Para testar a interface sem os pesos reais, há um servidor com pesos aleatórios (as sugestões não têm significado):

```bash
python scripts/serve_synthetic.py --port 8000
```

### Com Docker

```bash
cp .env.example .env
docker compose up --build         # http://localhost:8080
```

Os pesos são montados como volume somente leitura a partir de `CERVICALASSIST_WEIGHTS_DIR`. O backend roda em CPU, com usuário sem privilégio, e o banco e as imagens ficam no volume `cervicalassist-data`.

## Reprodução dos resultados

As bases ficam fora do repositório, em `~/datasets` (ou no caminho da variável `CERVICALASSIST_DATASETS`): `Sipakmed/`, `Herlev/` e `CRIC/`. Cada comando grava um artefato em `outputs/metrics/` com seed, commit, versões e hashes dos insumos.

| Etapa | Comando |
|---|---|
| Reprodução das predições da geração canônica | `python scripts/reproduce_generation.py` |
| Reconstrução dos splits | `python scripts/build_splits.py` |
| Auditoria de grupos entre partições | `python scripts/audit_groups.py` |
| Escolhas feitas na validação (comparador, limiares, temperaturas) | `python scripts/select_on_validation.py` |
| Avaliação interna | `python scripts/evaluate_internal.py` |
| Download do CRIC | `python scripts/download_cric.py` |
| Desenho da avaliação externa (só rótulos) | `python scripts/describe_cric.py` |
| Congelamento do protocolo | `python scripts/freeze_protocol.py --margin 0.05 --ethics-note "..."` |
| Recortes do CRIC | `python scripts/prepare_cric.py` |
| Avaliação externa | `python scripts/evaluate_external.py` |
| Explicabilidade (uma etapa por vez) | `python scripts/evaluate_xai.py --primary-side 140 --stage sanity` (e `concentration`, `removal`, `cric`, `plates`) |
| Latência | `python scripts/benchmark_latency.py` |
| Testes, cobertura e acessibilidade | `python scripts/collect_engineering.py` |
| Documento da API | `python scripts/export_openapi.py` |
| Relatório de resultados | `python scripts/build_results.py` |
| Verificação de todos os números | `python scripts/verify_results.py` |

O protocolo da avaliação externa (`configs/protocol_cric.yaml`) foi congelado em commit próprio antes da inferência; o script de avaliação externa recusa rodar se o hash do protocolo ou dos artefatos divergir ou se houver alterações não commitadas no código.

## Testes

```bash
pytest --cov
cd frontend && npm test && npm run e2e
```

Os testes da API usam pesos sintéticos. Os testes com pesos reais são executados quando os checkpoints estão presentes.

## Licença e uso

### Código

A licença do código ainda não foi definida. Enquanto não houver licença, valem os direitos autorais padrão.

O experimento de campo inteiro usa o Ultralytics 8.4.228, distribuído sob a licença AGPL-3.0, num ambiente separado ([requirements-detect.lock](requirements-detect.lock)), chamado só por [scripts/fullfield_detect.py](scripts/fullfield_detect.py). O uso, a modificação e a redistribuição desse ambiente seguem os termos da AGPL-3.0. A aplicação e o classificador não dependem do Ultralytics.

### Bases de dados e material de terceiros

As imagens das bases não estão no repositório. As listas de partição ([data/splits/](data/splits/), [data/splits_model2/](data/splits_model2/) e [data/fullfield/](data/fullfield/)) descrevem arquivos e rótulos das bases, e as pranchas em [outputs/figures/xai/](outputs/figures/xai/) mostram células das bases. Esse material segue os termos de cada base:

- SIPaKMeD (Plissiti et al., 2018): desenvolvimento e teste interno. A página da base permite o uso para fins experimentais e pede a citação do artigo.
- Herlev (Jantzen et al., 2005): desenvolvimento e teste interno. A página de obtenção pede a citação do endereço da base e dos estudos relacionados.
- CRIC Cervix Cell Classification (Rezende et al., 2021, Scientific Data 8:151), licença CC BY 4.0, com atribuição obrigatória: avaliação externa do modelo 1, fora do desenvolvimento. O modelo 2, análise exploratória registrada como emenda ao protocolo, usa uma partição do CRIC no treino.

As bases são distribuídas sem identificação de pacientes. A aplicação não tem campos de identificação de pacientes.

### Uso

Protótipo de pesquisa. Não é dispositivo médico e não deve ser usado para decisão clínica.
