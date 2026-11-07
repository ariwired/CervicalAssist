# CervicalAssist — demonstração

Protótipo experimental. **Resultado de pesquisa; não constitui diagnóstico médico.** Sem validação clínica.

## Artefatos necessários

- `results/models/resnet50_best.pth`, `results/models/efficientnet_best.pth` (ou `efficient_best.pth`), `results/models/vit_best.pth`. O SHA-256 de cada um precisa coincidir com o manifest.
- `models/stacking_logreg.joblib` (versionado; reconstruível com `python scripts/rebuild_stacking_meta.py --force`).

## Execução (a partir da raiz do repositório)

```bash
source .venv/bin/activate
pip install -r requirements-demo.txt
pip install -e . --no-deps
python scripts/prepare_demo_samples.py --raw /home/ari/datasets/Sipakmed /home/ari/datasets/Herlev   # uma vez
streamlit run demo/app.py --server.fileWatcherType none
```

Os modelos são carregados e aquecidos uma única vez, na primeira abertura da página. Depois disso, uma análise leva cerca de 0,3 s em GPU e 1,1 s em CPU.

## Uso

- **Exemplo do teste interno:** escolha um dos seis exemplos. A origem é preenchida automaticamente e o resultado mostra o rótulo de referência.
- **Enviar imagem:** envie o recorte **original** da célula (o CLAHE é aplicado internamente) e escolha a origem (SIPaKMeD ou Herlev), que define o `clipLimit`.

Se a origem mudar depois de uma análise, a página avisa e pede nova análise. Quando os três modelos-base discordam, aparece um alerta de divergência. Cada resultado pode ser exportado em JSON.

## Checklist antes da defesa

1. Abra a página uma vez antes de começar, para que carregamento e aquecimento já tenham ocorrido.
2. Confira os quatro ✅ na barra lateral. Eles indicam arquivo presente e SHA-256 conferido.
3. Tenha os checkpoints em dois lugares (são ignorados pelo Git) e um vídeo ou capturas da demonstração (`docs/assets/`) como plano B.
4. Roteiro sugerido:
   - **SIPaKMeD · LSIL:** acerto unânime.
   - **Herlev · HSIL:** Grad-CAM dos três modelos lado a lado.
   - **Herlev · HSIL → NILM:** erro do stacking; mostra honestidade e o limite do sistema.
   - **Herlev · divergência:** alerta de revisão.
   - **Registro JSON:** rastreabilidade.
