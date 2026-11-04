# CervicalAssist — demo (IC → TCC)

Protótipo experimental. **Resultado de pesquisa; não constitui diagnóstico médico.** Sem validação clínica.

## Artefatos necessários
- `results/models/resnet50_best.pth`, `results/models/efficientnet_best.pth` (ou `efficient_best.pth`), `results/models/vit_best.pth`
- `models/stacking_logreg.joblib` (versionado; reconstruível com `python scripts/rebuild_stacking_meta.py --force`)

## Instalação e execução (a partir da raiz do repositório)
```bash
source .venv/bin/activate
pip install -r requirements-demo.txt
pip install -e . --no-deps
streamlit run demo/app.py --server.fileWatcherType none
```

## Testes
```bash
python -m pytest
```
Os testes de checkpoints reais são pulados quando `results/models/*.pth` não existe; os demais usam pesos sintéticos gerados em diretório temporário.

## Uso
Escolha a **origem** (SIPaKMeD/Herlev), envie a imagem **original** (o CLAHE é aplicado internamente) e clique em *Analisar imagem*.

## Pesquisa (IC)
```bash
python -m cervicalassist.research.training.otimizador
python -m cervicalassist.research.pipeline.preparar_dados
python -m cervicalassist.research.pipeline.validar_splits
```
