# CervicalAssist

Sistema explicável de apoio à triagem citológica cervical, desenvolvido como TCC (Análise e Desenvolvimento de Sistemas, IFPE Campus Palmares, 2026) a partir de uma Iniciação Científica (PIBITI).

> **Protótipo de pesquisa.** Não constitui diagnóstico médico e não possui validação clínica.

O sistema recebe o recorte de uma célula e a origem da imagem e devolve:

- a classe NILM, LSIL ou HSIL (Sistema Bethesda) prevista por um *stacking* de três modelos (ResNet50, EfficientNet-B0 e ViT-B/16);
- as probabilidades de cada modelo e do ensemble;
- o mapa Grad-CAM de cada modelo-base;
- a contribuição de cada probabilidade na decisão do stacking;
- o tempo de processamento por etapa.

Os modelos vêm da IC e **não são retreinados**.

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-demo.txt
pip install -e . --no-deps        # extras: .[app] .[research] .[dev]
```

Os checkpoints (`results/models/{resnet50,efficientnet,vit}_best.pth`) não são versionados. O carregamento confere o SHA-256 de cada um contra `models/model_manifest.json` e recusa arquivos diferentes.

## Uso

```bash
streamlit run demo/app.py --server.fileWatcherType none     # interface
python -m pytest                                            # testes
```

Ver [demo/README.md](demo/README.md) para o roteiro da demonstração.

## Avaliação

```bash
python scripts/evaluate.py internal                          # teste interno: 4 classificadores, IC agrupado, McNemar + Holm
python scripts/evaluate.py profile-sensitivity --raw <SIPaKMeD> <Herlev>   # efeito do perfil de CLAHE
python scripts/evaluate.py cric check  --protocol protocols/cric_v1.json  # valida o protocolo, sem inferência
python scripts/evaluate.py cric freeze --protocol protocols/cric_v1.json  # congela protocolo e artefatos
python scripts/evaluate.py cric run    --protocol protocols/cric_v1.json  # exige congelamento e confirmação ética
```

Cada execução grava em um diretório novo de `results/evaluation/`, com `run.json` (commit, SHA-256 das entradas e parâmetros).

## Rastreabilidade

| Artefato | Onde está registrado |
|---|---|
| Checkpoints dos modelos-base | `checkpoint_sha256` no manifest, verificado ao carregar |
| Meta-modelo (`models/stacking_logreg.joblib`) | `stacking.artifact_sha256`, verificado **antes** de desserializar; proveniência em `.provenance.json` |
| Hiperparâmetros efetivos do treino | `models/training_provenance.json` (HPO de 18/08/2026) |
| Partições | `data/splits/*.csv`, com SHA-256 em `data_splits` no manifest; regeneráveis com `preparar_dados --verificar` |
| Cada análise na interface | botão "Baixar registro da análise (JSON)": entrada, versões, *hashes* e probabilidades |

## Estrutura

```
src/cervicalassist/
  config/      caminhos, manifest e integridade (SHA-256, revisão Git)
  domain/      harmonização das classes nativas para o Sistema Bethesda
  vision/      leitura de imagens, CLAHE e PadToSquare
  models/      registro de arquiteturas, checkpoints e repositório
  stacking/    features, meta-modelo e reconstrução a partir dos OOF
  xai/         Grad-CAM (manual para CNNs; pytorch-grad-cam para o ViT)
  inference/   InferenceEngine
  app/         interface Streamlit
  evaluation/  avaliação interna, CRIC e robustez (lateral: não é importado pelo núcleo)
  research/    código da IC (preparação de dados, treino e validações)
models/        manifest, meta-modelo e proveniências
protocols/     protocolo da avaliação externa
results/       predições históricas da IC e avaliações do TCC
```

## Limitações

- Toda HSIL de treino e de teste vem do Herlev. A sensibilidade HSIL interna mede apenas essa base, e o modelo pode ter associado a classe a características do conjunto.
- O sistema não detecta entradas fora de distribuição: qualquer imagem é classificada em uma das três classes. A interface avisa quando o tamanho ou a proporção fogem do padrão dos recortes de treino.
- As probabilidades não são calibradas.
- O Grad-CAM é um instrumento de inspeção, não evidência de que a rede reconhece critérios morfológicos.
- O tempo medido é por célula e não permite inferir o tempo de análise de uma lâmina.
