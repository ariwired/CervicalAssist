# Exemplos da demonstração

Pasta gerada por `scripts/prepare_demo_samples.py` e não versionada: as imagens pertencem ao SIPaKMeD e ao Herlev.

```bash
python scripts/prepare_demo_samples.py --raw /home/ari/datasets/Sipakmed /home/ari/datasets/Herlev
```

O script copia seis imagens **originais** (sem CLAHE) do teste interno, uma por critério, e grava `samples.json` com origem, rótulo de referência e motivo da escolha. Para cada critério, a imagem é a de probabilidade do ensemble mais próxima da mediana entre os candidatos, e não uma escolha manual. Dois exemplos são erros do stacking, incluídos de propósito.

Com `samples.json` presente, a interface oferece a opção "Exemplo do teste interno" e mostra o rótulo de referência junto ao resultado.
