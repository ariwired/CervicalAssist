# Resultados do CervicalAssist

Documento gerado a partir dos artefatos numéricos do projeto. Proporções em porcentagem com duas casas, κ e AUROC com três casas, p-valores com três casas. Intervalos de confiança de 95% por bootstrap agrupado por imagem de origem, salvo indicação.


## Identificação da versão avaliada

- Geração canônica: `ic-1092`, reproduzida a partir dos checkpoints (ver auditoria).
- Versão do modelo: `ic-baseline-v1`.
- Commit das escolhas na validação: `d8d723249a1a`.
- Protocolo externo congelado em 16/11/2026, commit de código `5082f7b5d44c`.
- `results/models/resnet50_best.pth`: `f8fdfa5c7098`
- `results/models/efficientnet_best.pth`: `17115887bb6e`
- `results/models/vit_best.pth`: `8f7b4bd5afbf`
- `models/stacking_logreg.joblib`: `c0198a43b991`
- `models/model_manifest.json`: `d9d62c86a117`
- `configs/triage_policy.yaml`: `c9a209e908bd`
- `data/splits/train_split.csv`: `1ad07bfe6b95`
- `data/splits/val_split.csv`: `261bce726a05`
- `data/splits/test_split.csv`: `6dac4988970f`
- Commit da execução externa: `4b08c347775e`; hash do protocolo `022c91994b24`.


## Mudanças em relação ao pré-projeto

- Geração canônica verificada por reprodução das predições a partir dos pesos.
- Interface web com fila de trabalho, revisão humana registrada, relatório e auditoria, no lugar do Streamlit; API, persistência e contêiner deixaram de ser trabalhos futuros.
- Perfil de pré-processamento externo por padrão, sem a escolha da base de origem pelo usuário.
- Comparador da H1 escolhido na validação (maior sensibilidade para HSIL), e não no teste.
- Margem de não inferioridade da H1 de 5 p.p., confirmada antes do congelamento.
- Regressão logística fixada como meta-modelo pelo requisito de explicação aditiva exata; alternativas como sensibilidade.
- Estatística agrupada por imagem, kappas, calibração, predição seletiva, política de triagem e explicabilidade quantitativa.


## Auditoria metodológica

- Reprodução: os checkpoints reproduziram as probabilidades salvas de validação e teste dentro da tolerância em todas as células (reproduz: sim), sem troca de classe sugerida.
- Grupos do Herlev compartilhados entre partições: treino × validação 0, treino × teste 1, validação × teste 0. SIPaKMeD: 0, 0 e 0.
- Meta-modelo: não há registro do critério que levou à regressão logística na iniciação científica; as métricas de teste do stacking não são livres de seleção.
- Comparador da H1 escolhido na validação: ResNet50.
- Detalhes em reports/auditoria_metodologica.md e desvios em reports/desvios_de_protocolo.md.


### Reprodução da tabela da iniciação científica

| Classificador | Acurácia | Acurácia Herlev | Acurácia SIPaKMeD | Sensibilidade HSIL | HSIL→NILM |
|---|---|---|---|---|---|
| ResNet50 | 87,36% | 60,58% | 96,33% | 61,90% | 48 |
| EfficientNet-B0 | 88,64% | 63,50% | 97,07% | 69,39% | 36 |
| ViT-B/16 | 90,20% | 70,44% | 96,82% | 79,59% | 13 |
| Stacking | 89,38% | 65,69% | 97,31% | 73,47% | 31 |

| Par | McNemar qui-quadrado com correção de continuidade | McNemar exato |
|---|---|---|
| ResNet50 × EfficientNet-B0 | 0,141 | 0,141 |
| ResNet50 × ViT-B/16 | 0,002 | 0,002 |
| EfficientNet-B0 × ViT-B/16 | 0,047 | 0,046 |

Os valores coincidem com os do pré-projeto; os p-valores publicados correspondem ao teste qui-quadrado com correção de continuidade.


## Dados

| Partição | Origem | Células | HSIL | LSIL | NILM | Grupos |
|---|---|---|---|---|---|---|
| Treino | SIPaKMeD | 2679 | 0 | 1063 | 1616 | 635 |
| Treino | Herlev | 490 | 265 | 98 | 127 | 288 |
| Validação | SIPaKMeD | 552 | 0 | 218 | 334 | 131 |
| Validação | Herlev | 153 | 81 | 30 | 42 | 81 |
| Teste | SIPaKMeD | 818 | 0 | 357 | 461 | 200 |
| Teste | Herlev | 274 | 147 | 54 | 73 | 170 |

CRIC: 11534 células em 400 imagens; mediana de 22 células por imagem.

| Classe Bethesda | Células | Imagens com a classe |
|---|---|---|
| NILM | 6779 | 379 |
| ASC-US | 606 | 180 |
| LSIL | 1360 | 188 |
| ASC-H | 925 | 41 |
| HSIL | 1703 | 44 |
| SCC | 161 | 21 |

Janela de recorte primária de 140 px (sensibilidade: 105 e 210 px), definida pela razão núcleo/recorte das células NILM do SIPaKMeD no treino (mediana 0,230) e pelo diâmetro mediano de núcleo NILM medido no CRIC (32,820 px). Células com janela completada por reflexão: 1017.

Planejamento antes da inferência: efeito de delineamento para HSIL no CRIC de 24,195, meia-amplitude esperada do IC da sensibilidade para HSIL de 10,31 p.p.; a diferença verdadeira mínima para poder convencional (oitenta por cento) de concluir não inferioridade foi de 5,50 p.p., ou seja, a H1 só tem poder adequado se o stacking for de fato melhor que o comparador.

Exclusões no CRIC: 0 células.


## Avaliação interna

Todo HSIL do teste interno vem do Herlev e o SIPaKMeD não tem HSIL. Os resultados agregados aparecem sempre ao lado dos resultados por origem.


### Desempenho por classificador

| Conjunto | Classificador | Sensibilidade HSIL | HSIL→NILM | Acurácia balanceada | F1 macro | Acurácia |
|---|---|---|---|---|---|---|
| SIPaKMeD | ResNet50 | — | — | 96,24% (93,45% a 98,40%) | 96,27% (93,21% a 98,46%) | 96,33% (93,38% a 98,49%) |
| SIPaKMeD | EfficientNet-B0 | — | — | 97,08% (95,41% a 98,47%) | 97,02% (95,16% a 98,45%) | 97,07% (95,29% a 98,49%) |
| SIPaKMeD | ViT-B/16 | — | — | 96,83% (94,67% a 98,53%) | 96,77% (94,37% a 98,52%) | 96,82% (94,51% a 98,55%) |
| SIPaKMeD | Stacking | — | — | 97,27% (95,21% a 98,82%) | 97,27% (94,95% a 98,86%) | 97,31% (95,13% a 98,89%) |
| Herlev | ResNet50 | 61,90% (51,70% a 71,71%) | 32,65% (23,03% a 42,95%) | 59,22% (51,50% a 67,27%) | 59,27% (51,53% a 66,32%) | 60,58% (53,24% a 67,58%) |
| Herlev | EfficientNet-B0 | 69,39% (59,38% a 78,87%) | 24,49% (15,23% a 34,44%) | 59,86% (52,27% a 68,02%) | 60,39% (52,58% a 67,76%) | 63,50% (56,14% a 70,76%) |
| Herlev | ViT-B/16 | 79,59% (72,14% a 86,75%) | 8,84% (4,17% a 14,18%) | 65,57% (58,30% a 73,47%) | 66,76% (59,30% a 73,77%) | 70,44% (63,60% a 77,07%) |
| Herlev | Stacking | 73,47% (64,42% a 82,17%) | 21,09% (12,73% a 30,07%) | 61,06% (53,40% a 69,27%) | 62,06% (54,08% a 69,52%) | 65,69% (58,36% a 72,79%) |
| Agregado | ResNet50 | 61,90% (51,70% a 71,71%) | 32,65% (23,03% a 42,95%) | 81,38% (77,41% a 85,13%) | 82,06% (77,99% a 85,62%) | 87,36% (84,29% a 90,12%) |
| Agregado | EfficientNet-B0 | 69,39% (59,38% a 78,87%) | 24,49% (15,23% a 34,44%) | 84,12% (80,36% a 87,58%) | 84,18% (80,36% a 87,53%) | 88,64% (86,01% a 91,07%) |
| Agregado | ViT-B/16 | 79,59% (72,14% a 86,75%) | 8,84% (4,17% a 14,18%) | 87,68% (84,60% a 90,57%) | 86,87% (83,47% a 89,90%) | 90,20% (87,57% a 92,55%) |
| Agregado | Stacking | 73,47% (64,42% a 82,17%) | 21,09% (12,73% a 30,07%) | 85,57% (81,98% a 88,87%) | 85,28% (81,56% a 88,57%) | 89,38% (86,65% a 91,83%) |


### Concordância e discriminação

| Conjunto | Classificador | κ de Cohen | κ ponderado quadrático | MCC | AUROC macro | AUROC HSIL |
|---|---|---|---|---|---|---|
| SIPaKMeD | ResNet50 | 0,925 (0,864 a 0,969) | 0,925 (0,864 a 0,969) | 0,925 (0,865 a 0,969) | 0,993 (0,987 a 0,998) | — |
| SIPaKMeD | EfficientNet-B0 | 0,940 (0,903 a 0,969) | 0,940 (0,903 a 0,969) | 0,940 (0,904 a 0,969) | 0,994 (0,988 a 0,998) | — |
| SIPaKMeD | ViT-B/16 | 0,935 (0,887 a 0,970) | 0,935 (0,887 a 0,970) | 0,936 (0,888 a 0,970) | 0,994 (0,987 a 0,999) | — |
| SIPaKMeD | Stacking | 0,945 (0,899 a 0,977) | 0,945 (0,899 a 0,977) | 0,945 (0,900 a 0,977) | 0,996 (0,991 a 0,999) | — |
| Herlev | ResNet50 | 0,355 (0,235 a 0,470) | 0,282 (0,128 a 0,435) | 0,358 (0,239 a 0,477) | 0,768 (0,710 a 0,828) | 0,702 (0,617 a 0,785) |
| Herlev | EfficientNet-B0 | 0,389 (0,271 a 0,505) | 0,363 (0,212 a 0,511) | 0,391 (0,274 a 0,509) | 0,777 (0,710 a 0,844) | 0,741 (0,661 a 0,819) |
| Herlev | ViT-B/16 | 0,495 (0,383 a 0,605) | 0,525 (0,378 a 0,667) | 0,497 (0,389 a 0,608) | 0,851 (0,800 a 0,900) | 0,813 (0,749 a 0,875) |
| Herlev | Stacking | 0,417 (0,297 a 0,534) | 0,401 (0,245 a 0,555) | 0,420 (0,301 a 0,540) | 0,781 (0,711 a 0,851) | 0,748 (0,670 a 0,825) |
| Agregado | ResNet50 | 0,788 (0,735 a 0,833) | 0,682 (0,598 a 0,756) | 0,788 (0,736 a 0,834) | 0,961 (0,947 a 0,972) | 0,955 (0,937 a 0,970) |
| Agregado | EfficientNet-B0 | 0,811 (0,766 a 0,851) | 0,730 (0,651 a 0,800) | 0,811 (0,767 a 0,851) | 0,965 (0,951 a 0,976) | 0,964 (0,949 a 0,977) |
| Agregado | ViT-B/16 | 0,838 (0,794 a 0,876) | 0,806 (0,736 a 0,865) | 0,838 (0,795 a 0,877) | 0,977 (0,967 a 0,985) | 0,974 (0,961 a 0,984) |
| Agregado | Stacking | 0,823 (0,778 a 0,863) | 0,751 (0,674 a 0,820) | 0,824 (0,778 a 0,864) | 0,967 (0,952 a 0,978) | 0,956 (0,937 a 0,972) |


### Métricas por classe

SIPaKMeD:

| Classificador | Classe | Sensibilidade | Especificidade | VPP | VPN | F1 |
|---|---|---|---|---|---|---|
| ResNet50 | LSIL | 95,52% (91,95% a 98,26%) | 96,96% (92,46% a 99,76%) | 96,06% (89,89% a 99,71%) | 96,54% (93,67% a 98,72%) | 95,79% (92,11% a 98,30%) |
| ResNet50 | NILM | 96,96% (92,46% a 99,76%) | 95,52% (91,95% a 98,26%) | 96,54% (93,67% a 98,72%) | 96,06% (89,89% a 99,71%) | 96,75% (94,10% a 98,67%) |
| EfficientNet-B0 | LSIL | 97,20% (95,20% a 98,84%) | 96,96% (94,15% a 99,09%) | 96,12% (92,07% a 98,89%) | 97,81% (95,99% a 99,15%) | 96,66% (94,33% a 98,33%) |
| EfficientNet-B0 | NILM | 96,96% (94,15% a 99,09%) | 97,20% (95,20% a 98,84%) | 97,81% (95,99% a 99,15%) | 96,12% (92,07% a 98,89%) | 97,39% (95,72% a 98,68%) |
| ViT-B/16 | LSIL | 96,92% (94,44% a 98,88%) | 96,75% (93,10% a 99,24%) | 95,84% (90,78% a 99,09%) | 97,59% (95,49% a 99,17%) | 96,38% (93,44% a 98,40%) |
| ViT-B/16 | NILM | 96,75% (93,10% a 99,24%) | 96,92% (94,44% a 98,88%) | 97,59% (95,49% a 99,17%) | 95,84% (90,78% a 99,09%) | 97,17% (95,05% a 98,73%) |
| Stacking | LSIL | 96,92% (94,44% a 98,80%) | 97,61% (94,12% a 99,74%) | 96,92% (92,07% a 99,67%) | 97,61% (95,62% a 99,10%) | 96,92% (94,10% a 98,76%) |
| Stacking | NILM | 97,61% (94,12% a 99,74%) | 96,92% (94,44% a 98,80%) | 97,61% (95,62% a 99,10%) | 96,92% (92,07% a 99,67%) | 97,61% (95,64% a 99,02%) |

Herlev:

| Classificador | Classe | Sensibilidade | Especificidade | VPP | VPN | F1 |
|---|---|---|---|---|---|---|
| ResNet50 | HSIL | 61,90% (51,70% a 71,71%) | 65,35% (54,55% a 76,32%) | 67,41% (55,36% a 78,95%) | 59,71% (49,30% a 70,15%) | 64,54% (55,12% a 72,38%) |
| ResNet50 | LSIL | 50,00% (34,88% a 65,31%) | 94,09% (90,05% a 97,55%) | 67,50% (50,00% a 84,62%) | 88,46% (82,69% a 93,43%) | 57,45% (42,86% a 70,00%) |
| ResNet50 | NILM | 65,75% (51,28% a 81,36%) | 74,63% (66,67% a 82,23%) | 48,48% (36,70% a 61,25%) | 85,71% (76,74% a 93,45%) | 55,81% (45,03% a 66,27%) |
| EfficientNet-B0 | HSIL | 69,39% (59,38% a 78,87%) | 63,78% (53,94% a 74,36%) | 68,92% (57,66% a 79,43%) | 64,29% (53,28% a 75,21%) | 69,15% (60,34% a 76,74%) |
| EfficientNet-B0 | LSIL | 44,44% (29,31% a 60,00%) | 94,09% (90,38% a 97,31%) | 64,86% (46,67% a 82,05%) | 87,34% (81,25% a 92,52%) | 52,75% (37,50% a 65,96%) |
| EfficientNet-B0 | NILM | 65,75% (51,68% a 81,82%) | 79,60% (71,74% a 86,81%) | 53,93% (41,30% a 67,50%) | 86,49% (77,83% a 94,05%) | 59,26% (48,65% a 69,68%) |
| ViT-B/16 | HSIL | 79,59% (72,14% a 86,75%) | 64,57% (53,84% a 75,45%) | 72,22% (61,49% a 82,31%) | 73,21% (63,06% a 83,05%) | 75,73% (68,23% a 82,21%) |
| ViT-B/16 | LSIL | 50,00% (35,42% a 64,82%) | 91,82% (87,26% a 95,83%) | 60,00% (42,86% a 77,05%) | 88,21% (82,48% a 93,22%) | 54,55% (40,40% a 66,67%) |
| ViT-B/16 | NILM | 67,12% (51,85% a 83,87%) | 91,04% (86,51% a 95,07%) | 73,13% (61,29% a 84,62%) | 88,41% (80,26% a 95,31%) | 70,00% (58,89% a 80,58%) |
| Stacking | HSIL | 73,47% (64,42% a 82,17%) | 62,20% (51,43% a 73,39%) | 69,23% (58,14% a 79,75%) | 66,95% (56,14% a 77,78%) | 71,29% (62,82% a 78,57%) |
| Stacking | LSIL | 42,59% (27,42% a 58,00%) | 95,45% (92,04% a 98,42%) | 69,70% (50,00% a 87,81%) | 87,14% (81,18% a 92,31%) | 52,87% (37,04% a 66,07%) |
| Stacking | NILM | 67,12% (52,11% a 83,87%) | 82,09% (75,00% a 88,63%) | 57,65% (45,00% a 71,08%) | 87,30% (78,67% a 94,86%) | 62,03% (50,79% a 72,85%) |

Agregado:

| Classificador | Classe | Sensibilidade | Especificidade | VPP | VPN | F1 |
|---|---|---|---|---|---|---|
| ResNet50 | HSIL | 61,90% (51,70% a 71,71%) | 95,34% (93,23% a 97,13%) | 67,41% (55,36% a 78,95%) | 94,15% (92,07% a 96,00%) | 64,54% (55,12% a 72,38%) |
| ResNet50 | LSIL | 89,54% (84,75% a 93,25%) | 96,04% (92,89% a 98,39%) | 93,16% (87,32% a 97,27%) | 93,83% (91,09% a 96,11%) | 91,32% (87,29% a 94,35%) |
| ResNet50 | NILM | 92,70% (88,00% a 96,52%) | 87,99% (83,86% a 91,50%) | 88,08% (83,73% a 91,73%) | 92,64% (87,60% a 96,54%) | 90,33% (87,05% a 93,08%) |
| EfficientNet-B0 | HSIL | 69,39% (59,38% a 78,87%) | 95,13% (93,11% a 96,93%) | 68,92% (57,66% a 79,43%) | 95,23% (93,22% a 96,96%) | 69,15% (60,34% a 76,74%) |
| EfficientNet-B0 | LSIL | 90,27% (86,07% a 93,58%) | 96,04% (93,86% a 97,88%) | 93,22% (88,94% a 96,51%) | 94,24% (91,76% a 96,27%) | 91,72% (88,44% a 94,28%) |
| EfficientNet-B0 | NILM | 92,70% (88,89% a 95,99%) | 90,86% (87,27% a 93,85%) | 90,66% (86,76% a 93,82%) | 92,86% (88,72% a 96,22%) | 91,67% (88,77% a 94,00%) |
| ViT-B/16 | HSIL | 79,59% (72,14% a 86,75%) | 95,24% (93,05% a 97,06%) | 72,22% (61,49% a 82,31%) | 96,77% (95,31% a 98,07%) | 75,73% (68,23% a 82,21%) |
| ViT-B/16 | LSIL | 90,75% (86,58% a 94,04%) | 95,15% (92,41% a 97,45%) | 91,87% (86,67% a 95,79%) | 94,46% (92,06% a 96,49%) | 91,31% (87,66% a 94,09%) |
| ViT-B/16 | NILM | 92,70% (88,31% a 96,31%) | 94,80% (92,41% a 96,82%) | 94,47% (91,72% a 96,67%) | 93,13% (88,69% a 96,65%) | 93,57% (90,86% a 95,74%) |
| Stacking | HSIL | 73,47% (64,42% a 82,17%) | 94,92% (92,73% a 96,77%) | 69,23% (58,14% a 79,75%) | 95,83% (94,07% a 97,38%) | 71,29% (62,82% a 78,57%) |
| Stacking | LSIL | 89,78% (85,29% a 93,33%) | 96,92% (94,42% a 98,80%) | 94,62% (89,87% a 97,94%) | 94,02% (91,51% a 96,11%) | 92,13% (88,51% a 94,80%) |
| Stacking | NILM | 93,45% (89,24% a 96,96%) | 91,58% (88,24% a 94,43%) | 91,39% (87,79% a 94,37%) | 93,59% (89,20% a 97,12%) | 92,41% (89,53% a 94,75%) |


### Análise binária: anormal (LSIL ou HSIL) versus NILM

| Conjunto | Classificador | Sensibilidade anormal | Especificidade anormal | AUROC anormal | PABAK | Índice de prevalência | Índice de viés |
|---|---|---|---|---|---|---|---|
| Herlev | ResNet50 | 74,63% (66,67% a 82,23%) | 65,75% (51,28% a 81,36%) | 0,763 (0,678 a 0,850) | 0,445 (0,301 a 0,586) | 0,372 (0,258 a 0,483) | -0,095 (-0,184 a -0,004) |
| Herlev | EfficientNet-B0 | 79,60% (71,74% a 86,81%) | 65,75% (51,68% a 81,82%) | 0,792 (0,699 a 0,890) | 0,518 (0,372 a 0,659) | 0,409 (0,293 a 0,518) | -0,058 (-0,146 a 0,031) |
| Herlev | ViT-B/16 | 91,04% (86,51% a 95,07%) | 67,12% (51,85% a 83,87%) | 0,916 (0,868 a 0,961) | 0,693 (0,563 a 0,811) | 0,489 (0,375 a 0,599) | 0,022 (-0,044 a 0,095) |
| Herlev | Stacking | 82,09% (75,00% a 88,63%) | 67,12% (52,11% a 83,87%) | 0,811 (0,718 a 0,908) | 0,562 (0,419 a 0,698) | 0,423 (0,307 a 0,535) | -0,044 (-0,125 a 0,041) |
| Agregado | ResNet50 | 87,99% (83,86% a 91,50%) | 92,70% (88,00% a 96,52%) | 0,956 (0,937 a 0,972) | 0,806 (0,747 a 0,858) | -0,004 (-0,139 a 0,135) | -0,026 (-0,055 a 0,005) |
| Agregado | EfficientNet-B0 | 90,86% (87,27% a 93,85%) | 92,70% (88,89% a 95,99%) | 0,964 (0,945 a 0,980) | 0,835 (0,785 a 0,880) | 0,011 (-0,125 a 0,151) | -0,011 (-0,037 a 0,014) |
| Agregado | ViT-B/16 | 94,80% (92,41% a 96,82%) | 92,70% (88,31% a 96,31%) | 0,985 (0,975 a 0,992) | 0,875 (0,827 a 0,916) | 0,031 (-0,107 a 0,173) | 0,009 (-0,013 a 0,034) |
| Agregado | Stacking | 91,58% (88,24% a 94,43%) | 93,45% (89,24% a 96,96%) | 0,973 (0,955 a 0,987) | 0,850 (0,798 a 0,894) | 0,011 (-0,125 a 0,151) | -0,011 (-0,037 a 0,015) |


### Calibração

| Conjunto | Classificador | Brier | ECE (faixas iguais) | ECE (frequência igual) | ECE após temperatura |
|---|---|---|---|---|---|
| SIPaKMeD | ResNet50 | 0,054 (0,029 a 0,086) | 0,010 (0,009 a 0,026) | 0,010 (0,009 a 0,031) | 0,018 (0,015 a 0,033) |
| SIPaKMeD | EfficientNet-B0 | 0,057 (0,037 a 0,081) | 0,044 (0,036 a 0,057) | 0,044 (0,033 a 0,057) | 0,033 (0,025 a 0,044) |
| SIPaKMeD | ViT-B/16 | 0,048 (0,023 a 0,084) | 0,010 (0,009 a 0,030) | 0,010 (0,007 a 0,025) | 0,017 (0,012 a 0,032) |
| SIPaKMeD | Stacking | 0,052 (0,031 a 0,081) | 0,078 (0,074 a 0,090) | 0,077 (0,069 a 0,087) | 0,022 (0,017 a 0,035) |
| Herlev | ResNet50 | 0,665 (0,544 a 0,791) | 0,306 (0,239 a 0,380) | 0,293 (0,230 a 0,370) | 0,288 (0,225 a 0,363) |
| Herlev | EfficientNet-B0 | 0,545 (0,439 a 0,657) | 0,211 (0,153 a 0,284) | 0,206 (0,155 a 0,283) | 0,223 (0,170 a 0,303) |
| Herlev | ViT-B/16 | 0,461 (0,357 a 0,565) | 0,184 (0,132 a 0,247) | 0,182 (0,130 a 0,245) | 0,156 (0,107 a 0,218) |
| Herlev | Stacking | 0,490 (0,387 a 0,596) | 0,158 (0,104 a 0,232) | 0,161 (0,116 a 0,236) | 0,228 (0,165 a 0,301) |
| Agregado | ResNet50 | 0,208 (0,166 a 0,253) | 0,069 (0,052 a 0,097) | 0,066 (0,048 a 0,093) | 0,060 (0,044 a 0,087) |
| Agregado | EfficientNet-B0 | 0,180 (0,144 a 0,219) | 0,032 (0,021 a 0,056) | 0,037 (0,028 a 0,060) | 0,040 (0,027 a 0,065) |
| Agregado | ViT-B/16 | 0,152 (0,115 a 0,192) | 0,048 (0,031 a 0,070) | 0,048 (0,032 a 0,070) | 0,030 (0,018 a 0,051) |
| Agregado | Stacking | 0,162 (0,128 a 0,201) | 0,061 (0,053 a 0,078) | 0,060 (0,053 a 0,081) | 0,049 (0,031 a 0,074) |


### Concordância entre classificadores

| Par | κ de Cohen | Concordância observada |
|---|---|---|
| ResNet50 × EfficientNet-B0 | 0,874 (0,841 a 0,903) | 92,49% (90,61% a 94,25%) |
| ResNet50 × ViT-B/16 | 0,854 (0,818 a 0,885) | 91,21% (89,14% a 93,10%) |
| ResNet50 × Stacking | 0,917 (0,891 a 0,939) | 95,05% (93,53% a 96,38%) |
| EfficientNet-B0 × ViT-B/16 | 0,891 (0,859 a 0,919) | 93,41% (91,53% a 95,11%) |
| EfficientNet-B0 × Stacking | 0,939 (0,916 a 0,959) | 96,34% (95,00% a 97,57%) |
| ViT-B/16 × Stacking | 0,924 (0,900 a 0,945) | 95,42% (93,98% a 96,70%) |

κ de Fleiss entre os três modelos-base (teste interno): 0,873 (0,845 a 0,898).


### Comparações pareadas

Acurácia por célula — Herlev:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -2,92 p.p. (-8,51 p.p. a 2,46 p.p.) | 23 / 31 | 0,341 | 0,615 | 0,278 | 0,557 |
| ResNet50 × ViT-B/16 | -9,85 p.p. (-16,41 p.p. a -3,40 p.p.) | 21 / 48 | 0,002 | 0,009 | 0,003 | 0,018 |
| ResNet50 × Stacking | -5,11 p.p. (-10,34 p.p. a -0,33 p.p.) | 13 / 27 | 0,038 | 0,140 | 0,073 | 0,218 |
| EfficientNet-B0 × ViT-B/16 | -6,93 p.p. (-11,89 p.p. a -2,09 p.p.) | 12 / 31 | 0,005 | 0,027 | 0,004 | 0,020 |
| EfficientNet-B0 × Stacking | -2,19 p.p. (-5,62 p.p. a 1,12 p.p.) | 9 / 15 | 0,307 | 0,615 | 0,426 | 0,557 |
| ViT-B/16 × Stacking | 4,74 p.p. (0,37 p.p. a 9,19 p.p.) | 23 / 10 | 0,035 | 0,140 | 0,011 | 0,045 |

Sensibilidade para HSIL (restrito às células HSIL) — Herlev:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -7,48 p.p. (-15,53 p.p. a 0,00 p.p.) | 8 / 19 | 0,052 | 0,157 | 0,039 | 0,117 |
| ResNet50 × ViT-B/16 | -17,69 p.p. (-27,74 p.p. a -7,86 p.p.) | 9 / 35 | < 0,001 | < 0,001 | < 0,001 | 0,003 |
| ResNet50 × Stacking | -11,56 p.p. (-18,98 p.p. a -5,04 p.p.) | 2 / 19 | < 0,001 | 0,001 | 0,003 | 0,013 |
| EfficientNet-B0 × ViT-B/16 | -10,20 p.p. (-18,24 p.p. a -2,17 p.p.) | 8 / 23 | 0,011 | 0,043 | 0,019 | 0,074 |
| EfficientNet-B0 × Stacking | -4,08 p.p. (-8,97 p.p. a 0,67 p.p.) | 4 / 10 | 0,180 | 0,186 | 0,315 | 0,315 |
| ViT-B/16 × Stacking | 6,12 p.p. (-0,76 p.p. a 13,28 p.p.) | 16 / 7 | 0,093 | 0,186 | 0,054 | 0,117 |

Acurácia por célula — Agregado:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -1,28 p.p. (-3,18 p.p. a 0,55 p.p.) | 32 / 46 | 0,141 | 0,422 | 0,211 | 0,422 |
| ResNet50 × ViT-B/16 | -2,84 p.p. (-4,77 p.p. a -0,97 p.p.) | 31 / 62 | 0,002 | 0,010 | 0,002 | 0,014 |
| ResNet50 × Stacking | -2,01 p.p. (-3,52 p.p. a -0,59 p.p.) | 15 / 37 | 0,003 | 0,016 | 0,044 | 0,131 |
| EfficientNet-B0 × ViT-B/16 | -1,56 p.p. (-3,03 p.p. a -0,17 p.p.) | 24 / 41 | 0,046 | 0,185 | 0,006 | 0,030 |
| EfficientNet-B0 × Stacking | -0,73 p.p. (-1,90 p.p. a 0,38 p.p.) | 15 / 23 | 0,256 | 0,465 | 0,425 | 0,425 |
| ViT-B/16 × Stacking | 0,82 p.p. (-0,41 p.p. a 2,08 p.p.) | 27 / 18 | 0,233 | 0,465 | 0,019 | 0,077 |

Sensibilidade para HSIL (restrito às células HSIL) — Agregado:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -7,48 p.p. (-15,53 p.p. a 0,00 p.p.) | 8 / 19 | 0,052 | 0,157 | 0,039 | 0,117 |
| ResNet50 × ViT-B/16 | -17,69 p.p. (-27,74 p.p. a -7,86 p.p.) | 9 / 35 | < 0,001 | < 0,001 | < 0,001 | 0,003 |
| ResNet50 × Stacking | -11,56 p.p. (-18,98 p.p. a -5,04 p.p.) | 2 / 19 | < 0,001 | 0,001 | 0,003 | 0,013 |
| EfficientNet-B0 × ViT-B/16 | -10,20 p.p. (-18,24 p.p. a -2,17 p.p.) | 8 / 23 | 0,011 | 0,043 | 0,019 | 0,074 |
| EfficientNet-B0 × Stacking | -4,08 p.p. (-8,97 p.p. a 0,67 p.p.) | 4 / 10 | 0,180 | 0,186 | 0,315 | 0,315 |
| ViT-B/16 × Stacking | 6,12 p.p. (-0,76 p.p. a 13,28 p.p.) | 16 / 7 | 0,093 | 0,186 | 0,054 | 0,117 |

A decisão usa o McNemar para dados agrupados com correção de Holm dentro de cada família de seis pares; o teste exato não agrupado aparece para comparação com a iniciação científica.

![Matrizes de confusão do teste interno por origem](../outputs/figures/results/matrizes_internas.png)

![Diagrama de confiabilidade do teste interno](../outputs/figures/results/confiabilidade_interna.png)


### Sensibilidade ao vazamento de grupos

Células removidas por pertencerem a grupos presentes em outra partição: 1. Sensibilidade para HSIL do stacking sem elas: 73,47% (64,39% a 82,14%); acurácia: 89,37% (86,66% a 91,79%).


### Teste de atalho de origem

AUROC de uma regressão logística que prevê a origem (SIPaKMeD ou Herlev) a partir das nove probabilidades dos modelos-base, em LSIL e NILM da validação, com validação cruzada agrupada: 0,813 (0,706 a 0,890). Valores acima do acaso indicam que as saídas carregam assinatura da base de origem, além da classe.


### Meta-modelos alternativos (sensibilidade)

| Conjunto | Meta-modelo | Sensibilidade HSIL | F1 macro |
|---|---|---|---|
| Agregado | Regressão logística | 73,47% (64,42% a 82,17%) | 85,28% (81,56% a 88,57%) |
| Agregado | RandomForest | 68,71% (58,47% a 78,43%) | 84,20% (80,27% a 87,68%) |
| Agregado | GradientBoosting | 65,31% (54,75% a 75,38%) | 83,73% (79,74% a 87,24%) |
| Herlev | Regressão logística | 73,47% (64,42% a 82,17%) | 62,06% (54,08% a 69,52%) |
| Herlev | RandomForest | 68,71% (58,47% a 78,43%) | 60,57% (52,57% a 68,28%) |
| Herlev | GradientBoosting | 65,31% (54,75% a 75,38%) | 61,32% (53,45% a 68,83%) |


## Avaliação externa no CRIC

Métricas primárias apenas nas células NILM, LSIL e HSIL, com rótulos nativos.


### Desempenho por classificador

| Conjunto | Classificador | Sensibilidade HSIL | HSIL→NILM | Acurácia balanceada | F1 macro | Acurácia |
|---|---|---|---|---|---|---|
| CRIC | ResNet50 | 6,99% (2,08% a 13,27%) | 10,39% (2,52% a 20,16%) | 36,47% (34,10% a 38,93%) | 17,83% (14,29% a 21,60%) | 20,37% (17,50% a 23,43%) |
| CRIC | EfficientNet-B0 | 26,89% (15,18% a 38,55%) | 1,41% (0,42% a 2,78%) | 45,33% (41,23% a 49,42%) | 29,65% (24,12% a 34,41%) | 26,97% (23,75% a 30,34%) |
| CRIC | ViT-B/16 | 26,95% (14,32% a 39,86%) | 2,17% (0,65% a 4,19%) | 45,66% (41,38% a 50,02%) | 29,95% (23,89% a 35,19%) | 26,69% (23,38% a 30,16%) |
| CRIC | Stacking | 21,79% (9,80% a 34,20%) | 2,58% (0,52% a 5,70%) | 42,24% (38,12% a 46,56%) | 25,27% (19,24% a 30,61%) | 23,01% (19,76% a 26,50%) |


### Concordância e discriminação

| Conjunto | Classificador | κ de Cohen | κ ponderado quadrático | MCC | AUROC macro | AUROC HSIL |
|---|---|---|---|---|---|---|
| CRIC | ResNet50 | 0,023 (0,004 a 0,042) | 0,044 (-0,018 a 0,095) | 0,061 (0,011 a 0,107) | 0,596 (0,553 a 0,641) | 0,640 (0,542 a 0,737) |
| CRIC | EfficientNet-B0 | 0,096 (0,066 a 0,126) | 0,210 (0,142 a 0,274) | 0,211 (0,160 a 0,255) | 0,764 (0,723 a 0,803) | 0,826 (0,741 a 0,906) |
| CRIC | ViT-B/16 | 0,096 (0,066 a 0,128) | 0,216 (0,143 a 0,284) | 0,221 (0,171 a 0,268) | 0,787 (0,761 a 0,812) | 0,903 (0,862 a 0,941) |
| CRIC | Stacking | 0,067 (0,040 a 0,097) | 0,164 (0,097 a 0,233) | 0,176 (0,120 a 0,228) | 0,680 (0,640 a 0,719) | 0,729 (0,617 a 0,837) |


### Métricas por classe

CRIC:

| Classificador | Classe | Sensibilidade | Especificidade | VPP | VPN | F1 |
|---|---|---|---|---|---|---|
| ResNet50 | HSIL | 6,99% (2,08% a 13,27%) | 98,39% (97,77% a 98,92%) | 47,60% (18,75% a 67,95%) | 83,49% (77,90% a 88,98%) | 12,19% (3,77% a 21,90%) |
| ResNet50 | LSIL | 93,31% (88,49% a 96,52%) | 11,55% (8,68% a 14,71%) | 14,47% (11,63% a 17,66%) | 91,50% (84,96% a 95,81%) | 25,05% (20,68% a 29,76%) |
| ResNet50 | NILM | 9,10% (6,98% a 11,34%) | 93,34% (87,69% a 97,86%) | 75,15% (59,03% a 91,38%) | 31,69% (26,06% a 37,40%) | 16,24% (12,68% a 19,84%) |
| EfficientNet-B0 | HSIL | 26,89% (15,18% a 38,55%) | 97,43% (96,43% a 98,21%) | 68,67% (48,16% a 80,66%) | 86,43% (81,34% a 91,24%) | 38,65% (23,27% a 51,17%) |
| EfficientNet-B0 | LSIL | 95,96% (92,85% a 98,12%) | 18,11% (15,07% a 21,33%) | 15,82% (12,77% a 19,22%) | 96,54% (93,67% a 98,47%) | 27,16% (22,53% a 32,04%) |
| EfficientNet-B0 | NILM | 13,14% (11,27% a 15,09%) | 98,92% (98,07% a 99,60%) | 96,43% (93,42% a 98,74%) | 33,98% (27,98% a 39,92%) | 23,13% (20,17% a 26,12%) |
| ViT-B/16 | HSIL | 26,95% (14,32% a 39,86%) | 98,88% (98,30% a 99,37%) | 83,45% (66,22% a 91,67%) | 86,61% (81,66% a 91,34%) | 40,75% (23,74% a 54,93%) |
| ViT-B/16 | LSIL | 97,65% (95,82% a 98,94%) | 16,46% (13,36% a 19,91%) | 15,78% (12,74% a 19,18%) | 97,76% (95,93% a 99,04%) | 27,17% (22,52% a 32,07%) |
| ViT-B/16 | NILM | 12,39% (10,70% a 14,10%) | 98,76% (97,63% a 99,63%) | 95,67% (91,47% a 98,79%) | 33,75% (27,77% a 39,65%) | 21,94% (19,23% a 24,59%) |
| Stacking | HSIL | 21,79% (9,80% a 34,20%) | 98,76% (98,08% a 99,30%) | 78,60% (55,36% a 89,43%) | 85,78% (80,69% a 90,65%) | 34,11% (16,74% a 48,89%) |
| Stacking | LSIL | 96,32% (93,34% a 98,26%) | 12,43% (9,42% a 15,81%) | 14,99% (12,07% a 18,25%) | 95,47% (91,40% a 97,98%) | 25,95% (21,44% a 30,70%) |
| Stacking | NILM | 8,61% (7,11% a 10,21%) | 98,43% (96,69% a 99,62%) | 92,41% (84,12% a 98,24%) | 32,74% (26,88% a 38,56%) | 15,76% (13,18% a 18,41%) |


### Análise binária: anormal (LSIL ou HSIL) versus NILM

| Conjunto | Classificador | Sensibilidade anormal | Especificidade anormal | AUROC anormal | PABAK | Índice de prevalência | Índice de viés |
|---|---|---|---|---|---|---|---|
| CRIC | ResNet50 | 93,34% (87,69% a 97,86%) | 9,10% (6,98% a 11,34%) | 0,583 (0,522 a 0,647) | -0,294 (-0,391 a -0,196) | 0,228 (0,165 a 0,289) | 0,605 (0,543 a 0,666) |
| CRIC | EfficientNet-B0 | 98,92% (98,07% a 99,60%) | 13,14% (11,27% a 15,09%) | 0,751 (0,707 a 0,793) | -0,203 (-0,303 a -0,103) | 0,217 (0,150 a 0,283) | 0,595 (0,543 a 0,646) |
| CRIC | ViT-B/16 | 98,76% (97,63% a 99,63%) | 12,39% (10,70% a 14,10%) | 0,713 (0,668 a 0,757) | -0,215 (-0,314 a -0,115) | 0,222 (0,156 a 0,287) | 0,600 (0,547 a 0,652) |
| CRIC | Stacking | 98,43% (96,69% a 99,62%) | 8,61% (7,11% a 10,21%) | 0,606 (0,548 a 0,666) | -0,269 (-0,371 a -0,165) | 0,247 (0,184 a 0,309) | 0,625 (0,570 a 0,679) |


### Calibração

| Conjunto | Classificador | Brier | ECE (faixas iguais) | ECE (frequência igual) | ECE após temperatura |
|---|---|---|---|---|---|
| CRIC | ResNet50 | 1,457 (1,394 a 1,519) | 0,717 (0,682 a 0,752) | 0,717 (0,682 a 0,751) | 0,701 (0,666 a 0,736) |
| CRIC | EfficientNet-B0 | 1,173 (1,109 a 1,236) | 0,569 (0,529 a 0,608) | 0,569 (0,528 a 0,608) | 0,589 (0,550 a 0,628) |
| CRIC | ViT-B/16 | 1,285 (1,217 a 1,350) | 0,638 (0,599 a 0,674) | 0,637 (0,598 a 0,674) | 0,611 (0,572 a 0,648) |
| CRIC | Stacking | 1,212 (1,152 a 1,270) | 0,588 (0,548 a 0,626) | 0,588 (0,548 a 0,626) | 0,667 (0,628 a 0,705) |


### Concordância entre classificadores

| Par | κ de Cohen | Concordância observada |
|---|---|---|
| ResNet50 × EfficientNet-B0 | 0,311 (0,266 a 0,354) | 83,25% (80,45% a 85,86%) |
| ResNet50 × ViT-B/16 | 0,267 (0,208 a 0,322) | 83,18% (80,32% a 85,81%) |
| ResNet50 × Stacking | 0,503 (0,456 a 0,543) | 89,95% (87,77% a 91,95%) |
| EfficientNet-B0 × ViT-B/16 | 0,493 (0,434 a 0,546) | 86,25% (84,47% a 88,03%) |
| EfficientNet-B0 × Stacking | 0,621 (0,571 a 0,664) | 90,67% (89,28% a 92,04%) |
| ViT-B/16 × Stacking | 0,673 (0,614 a 0,724) | 92,40% (91,28% a 93,43%) |

κ de Fleiss entre os três modelos-base (CRIC): 0,363 (0,317 a 0,406).


### Comparações pareadas

Acurácia por célula — CRIC:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -6,59 p.p. (-8,84 p.p. a -4,50 p.p.) | 379 / 1028 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| ResNet50 × ViT-B/16 | -6,32 p.p. (-8,72 p.p. a -4,05 p.p.) | 445 / 1067 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| ResNet50 × Stacking | -2,64 p.p. (-4,67 p.p. a -0,77 p.p.) | 313 / 573 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| EfficientNet-B0 × ViT-B/16 | 0,27 p.p. (-1,01 p.p. a 1,50 p.p.) | 597 / 570 | 0,447 | 0,447 | 0,769 | 0,769 |
| EfficientNet-B0 × Stacking | 3,95 p.p. (2,94 p.p. a 5,06 p.p.) | 574 / 185 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| ViT-B/16 × Stacking | 3,68 p.p. (2,86 p.p. a 4,58 p.p.) | 528 / 166 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |

Sensibilidade para HSIL (restrito às células HSIL) — CRIC:

| Par (primeiro × segundo) | Diferença (primeiro − segundo) | Só o primeiro acerta / só o segundo | McNemar exato | Exato, Holm | McNemar agrupado | Agrupado, Holm |
|---|---|---|---|---|---|---|
| ResNet50 × EfficientNet-B0 | -19,91 p.p. (-28,70 p.p. a -11,32 p.p.) | 29 / 368 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| ResNet50 × ViT-B/16 | -19,96 p.p. (-29,35 p.p. a -10,87 p.p.) | 19 / 359 | < 0,001 | < 0,001 | < 0,001 | < 0,001 |
| ResNet50 × Stacking | -14,80 p.p. (-22,86 p.p. a -6,80 p.p.) | 6 / 258 | < 0,001 | < 0,001 | < 0,001 | 0,002 |
| EfficientNet-B0 × ViT-B/16 | -0,06 p.p. (-5,81 p.p. a 5,66 p.p.) | 154 / 155 | 1,000 | 1,000 | 0,314 | 0,314 |
| EfficientNet-B0 × Stacking | 5,11 p.p. (0,73 p.p. a 10,54 p.p.) | 154 / 67 | < 0,001 | < 0,001 | 0,010 | 0,019 |
| ViT-B/16 × Stacking | 5,17 p.p. (2,42 p.p. a 8,74 p.p.) | 117 / 29 | < 0,001 | < 0,001 | 0,006 | 0,017 |

A decisão usa o McNemar para dados agrupados com correção de Holm dentro de cada família de seis pares; o teste exato não agrupado aparece para comparação com a iniciação científica.

![Matrizes de confusão no CRIC](../outputs/figures/results/matrizes_cric.png)

![Diagrama de confiabilidade no CRIC](../outputs/figures/results/confiabilidade_cric.png)


### H1: não inferioridade do stacking em sensibilidade para HSIL

Comparador definido na validação: ResNet50. Diferença pareada (stacking − comparador): 14,80 p.p. (7,98 p.p. a 21,60 p.p.) (IC bilateral de 90%). Limite inferior unilateral de 95%: 7,98 p.p.; margem: -5,00 p.p.

Decisão: H1 confirmada (não inferior): sim <!-- check external_cric|cric|stacking-minus-resnet50|h1_non_inferior|sim -->; superioridade: sim <!-- check external_cric|cric|stacking-minus-resnet50|h1_superior|sim -->.

A decisão formal compara o stacking apenas com o comparador pré-especificado. Em valores absolutos, a sensibilidade para HSIL no CRIC foi: ResNet50 6,99% (2,08% a 13,27%); EfficientNet-B0 26,89% (15,18% a 38,55%); ViT-B/16 26,95% (14,32% a 39,86%); Stacking 21,79% (9,80% a 34,20%). A confirmação da H1 não indica desempenho adequado para uso; ver H2 e as matrizes de confusão.

Sensibilidade para NILM no CRIC (proporção de células negativas reconhecidas como NILM): ResNet50 9,10% (6,98% a 11,34%); EfficientNet-B0 13,14% (11,27% a 15,09%); ViT-B/16 12,39% (10,70% a 14,10%); Stacking 8,61% (7,11% a 10,21%). As matrizes de confusão mostram que a maior parte das células foi sugerida como LSIL, o que caracteriza falha de generalização por mudança de domínio (esfregaço convencional, coloração e aquisição diferentes das bases de desenvolvimento).

![Gráfico de floresta da H1](../outputs/figures/results/floresta_h1.png)


### H2: queda do teste interno para o CRIC

Interno: Herlev.

| Classificador | Métrica | Interno | CRIC | Diferença (interno − CRIC) | H2 confirmada |
|---|---|---|---|---|---|
| ResNet50 | Sensibilidade HSIL | 61,90% | 6,99% | 54,92 p.p. (43,38 p.p. a 66,20 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|resnet50|h2_confirmed_sensitivity_HSIL|sim --> |
| ResNet50 | F1 macro | 59,27% | 17,83% | 41,44 p.p. (33,10 p.p. a 49,65 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|resnet50|h2_confirmed_f1_macro|sim --> |
| ResNet50 | Acurácia balanceada | 59,22% | 36,47% | 22,75 p.p. (14,81 p.p. a 31,48 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|resnet50|h2_confirmed_balanced_accuracy|sim --> |
| ResNet50 | Sensibilidade LSIL | 50,00% | 93,31% | -43,31 p.p. (-58,51 p.p. a -26,74 p.p.) | — |
| ResNet50 | Sensibilidade NILM | 65,75% | 9,10% | 56,65 p.p. (42,30 p.p. a 72,62 p.p.) | — |
| EfficientNet-B0 | Sensibilidade HSIL | 69,39% | 26,89% | 42,49 p.p. (27,14 p.p. a 57,61 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|efficientnet|h2_confirmed_sensitivity_HSIL|sim --> |
| EfficientNet-B0 | F1 macro | 60,39% | 29,65% | 30,74 p.p. (21,79 p.p. a 40,22 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|efficientnet|h2_confirmed_f1_macro|sim --> |
| EfficientNet-B0 | Acurácia balanceada | 59,86% | 45,33% | 14,53 p.p. (6,17 p.p. a 23,93 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|efficientnet|h2_confirmed_balanced_accuracy|sim --> |
| EfficientNet-B0 | Sensibilidade LSIL | 44,44% | 95,96% | -51,51 p.p. (-66,91 p.p. a -35,35 p.p.) | — |
| EfficientNet-B0 | Sensibilidade NILM | 65,75% | 13,14% | 52,61 p.p. (38,82 p.p. a 68,73 p.p.) | — |
| ViT-B/16 | Sensibilidade HSIL | 79,59% | 26,95% | 52,64 p.p. (37,67 p.p. a 67,37 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|vit|h2_confirmed_sensitivity_HSIL|sim --> |
| ViT-B/16 | F1 macro | 66,76% | 29,95% | 36,80 p.p. (27,96 p.p. a 46,21 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|vit|h2_confirmed_f1_macro|sim --> |
| ViT-B/16 | Acurácia balanceada | 65,57% | 45,66% | 19,91 p.p. (11,49 p.p. a 29,20 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|vit|h2_confirmed_balanced_accuracy|sim --> |
| ViT-B/16 | Sensibilidade LSIL | 50,00% | 97,65% | -47,65 p.p. (-61,72 p.p. a -32,76 p.p.) | — |
| ViT-B/16 | Sensibilidade NILM | 67,12% | 12,39% | 54,73 p.p. (39,88 p.p. a 72,10 p.p.) | — |
| Stacking | Sensibilidade HSIL | 73,47% | 21,79% | 51,68 p.p. (36,25 p.p. a 66,77 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|stacking|h2_confirmed_sensitivity_HSIL|sim --> |
| Stacking | F1 macro | 62,06% | 25,27% | 36,79 p.p. (27,52 p.p. a 46,64 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|stacking|h2_confirmed_f1_macro|sim --> |
| Stacking | Acurácia balanceada | 61,06% | 42,24% | 18,82 p.p. (10,35 p.p. a 28,43 p.p.) | sim <!-- check external_h2|test:herlev-minus-cric|stacking|h2_confirmed_balanced_accuracy|sim --> |
| Stacking | Sensibilidade LSIL | 42,59% | 96,32% | -53,73 p.p. (-69,02 p.p. a -37,36 p.p.) | — |
| Stacking | Sensibilidade NILM | 67,12% | 8,61% | 58,51 p.p. (43,83 p.p. a 75,95 p.p.) | — |

Interno: Agregado.

| Classificador | Métrica | Interno | CRIC | Diferença (interno − CRIC) | H2 confirmada |
|---|---|---|---|---|---|
| ResNet50 | Sensibilidade HSIL | 61,90% | 6,99% | 54,92 p.p. (43,38 p.p. a 66,20 p.p.) | sim <!-- check external_h2|test-minus-cric|resnet50|h2_confirmed_sensitivity_HSIL|sim --> |
| ResNet50 | F1 macro | 82,06% | 17,83% | 64,24 p.p. (58,82 p.p. a 69,38 p.p.) | sim <!-- check external_h2|test-minus-cric|resnet50|h2_confirmed_f1_macro|sim --> |
| ResNet50 | Acurácia balanceada | 81,38% | 36,47% | 44,91 p.p. (40,24 p.p. a 49,38 p.p.) | sim <!-- check external_h2|test-minus-cric|resnet50|h2_confirmed_balanced_accuracy|sim --> |
| ResNet50 | Sensibilidade LSIL | 89,54% | 93,31% | -3,77 p.p. (-9,45 p.p. a 2,25 p.p.) | — |
| ResNet50 | Sensibilidade NILM | 92,70% | 9,10% | 83,59 p.p. (78,50 p.p. a 88,05 p.p.) | — |
| EfficientNet-B0 | Sensibilidade HSIL | 69,39% | 26,89% | 42,49 p.p. (27,14 p.p. a 57,61 p.p.) | sim <!-- check external_h2|test-minus-cric|efficientnet|h2_confirmed_sensitivity_HSIL|sim --> |
| EfficientNet-B0 | F1 macro | 84,18% | 29,65% | 54,53 p.p. (48,51 p.p. a 60,98 p.p.) | sim <!-- check external_h2|test-minus-cric|efficientnet|h2_confirmed_f1_macro|sim --> |
| EfficientNet-B0 | Acurácia balanceada | 84,12% | 45,33% | 38,79 p.p. (33,30 p.p. a 44,15 p.p.) | sim <!-- check external_h2|test-minus-cric|efficientnet|h2_confirmed_balanced_accuracy|sim --> |
| EfficientNet-B0 | Sensibilidade LSIL | 90,27% | 95,96% | -5,69 p.p. (-10,33 p.p. a -1,21 p.p.) | — |
| EfficientNet-B0 | Sensibilidade NILM | 92,70% | 13,14% | 79,55 p.p. (75,29 p.p. a 83,35 p.p.) | — |
| ViT-B/16 | Sensibilidade HSIL | 79,59% | 26,95% | 52,64 p.p. (37,67 p.p. a 67,37 p.p.) | sim <!-- check external_h2|test-minus-cric|vit|h2_confirmed_sensitivity_HSIL|sim --> |
| ViT-B/16 | F1 macro | 86,87% | 29,95% | 56,92 p.p. (50,75 p.p. a 63,68 p.p.) | sim <!-- check external_h2|test-minus-cric|vit|h2_confirmed_f1_macro|sim --> |
| ViT-B/16 | Acurácia balanceada | 87,68% | 45,66% | 42,02 p.p. (36,77 p.p. a 47,27 p.p.) | sim <!-- check external_h2|test-minus-cric|vit|h2_confirmed_balanced_accuracy|sim --> |
| ViT-B/16 | Sensibilidade LSIL | 90,75% | 97,65% | -6,89 p.p. (-11,05 p.p. a -3,15 p.p.) | — |
| ViT-B/16 | Sensibilidade NILM | 92,70% | 12,39% | 80,31 p.p. (75,75 p.p. a 84,36 p.p.) | — |
| Stacking | Sensibilidade HSIL | 73,47% | 21,79% | 51,68 p.p. (36,25 p.p. a 66,77 p.p.) | sim <!-- check external_h2|test-minus-cric|stacking|h2_confirmed_sensitivity_HSIL|sim --> |
| Stacking | F1 macro | 85,28% | 25,27% | 60,00 p.p. (53,48 p.p. a 66,83 p.p.) | sim <!-- check external_h2|test-minus-cric|stacking|h2_confirmed_f1_macro|sim --> |
| Stacking | Acurácia balanceada | 85,57% | 42,24% | 43,32 p.p. (37,85 p.p. a 48,61 p.p.) | sim <!-- check external_h2|test-minus-cric|stacking|h2_confirmed_balanced_accuracy|sim --> |
| Stacking | Sensibilidade LSIL | 89,78% | 96,32% | -6,54 p.p. (-11,36 p.p. a -1,94 p.p.) | — |
| Stacking | Sensibilidade NILM | 93,45% | 8,61% | 84,83 p.p. (80,42 p.p. a 88,66 p.p.) | — |

A H2 é avaliada apenas nas três métricas primárias; as sensibilidades de LSIL e NILM mostram se a queda de HSIL é maior que a das outras classes.

![Queda de sensibilidade para HSIL entre o teste interno e o CRIC](../outputs/figures/results/floresta_h2.png)


### Classes sem correspondência direta

| Classe | Classificador | Proporção sugerida como LSIL (ASC-US) ou HSIL | Proporção sugerida como anormal |
|---|---|---|---|
| ASC-US | ResNet50 | 91,75% (88,46% a 94,64%) | 96,53% (94,25% a 98,42%) |
| ASC-US | EfficientNet-B0 | 93,07% (89,82% a 95,74%) | 96,37% (94,29% a 98,08%) |
| ASC-US | ViT-B/16 | 96,70% (94,76% a 98,29%) | 98,68% (97,54% a 99,54%) |
| ASC-US | Stacking | 94,55% (91,94% a 96,68%) | 97,85% (96,39% a 99,02%) |
| ASC-H | ResNet50 | 2,49% (0,94% a 4,56%) | 99,14% (97,90% a 100,00%) |
| ASC-H | EfficientNet-B0 | 10,70% (4,57% a 19,21%) | 99,68% (99,16% a 100,00%) |
| ASC-H | ViT-B/16 | 13,41% (5,08% a 24,06%) | 99,89% (99,68% a 100,00%) |
| ASC-H | Stacking | 6,59% (2,21% a 12,70%) | 100,00% (100,00% a 100,00%) |
| SCC | ResNet50 | 2,48% (0,56% a 5,26%) | 78,88% (54,72% a 98,08%) |
| SCC | EfficientNet-B0 | 3,73% (0,68% a 8,33%) | 87,58% (69,02% a 100,00%) |
| SCC | ViT-B/16 | 8,70% (3,64% a 15,19%) | 95,65% (91,71% a 99,28%) |
| SCC | Stacking | 3,11% (0,84% a 6,40%) | 90,68% (75,74% a 100,00%) |


### Análise por imagem (exploratória)

| Rótulo da imagem | Imagens positivas | AUROC do risco | Sensibilidade no limiar de triagem | Especificidade no limiar de triagem |
|---|---|---|---|---|
| Alguma célula HSIL ou SCC | 45 | 0,817 (0,746 a 0,880) | 60,00% (45,24% a 74,36%) | 83,66% (79,77% a 87,32%) |
| Alguma célula anormal | 341 | 0,374 (0,324 a 0,424) | 24,63% (20,06% a 29,20%) | 98,31% (94,23% a 100,00%) |

O risco da imagem é o maior P(HSIL) do ensemble entre as células anotadas; análise exploratória, sem hipótese.


### Análises de sensibilidade pré-registradas

| Variante | Células | Sensibilidade HSIL do stacking | Sensibilidade HSIL do ResNet50 | Não inferior |
|---|---|---|---|---|
| Realce de contraste alternativo | 9842 | 23,90% (11,97% a 36,23%) | 6,05% (1,94% a 10,95%) | sim <!-- check external_sensitivity|cric:clahe_1|stacking-minus-resnet50|h1_non_inferior|sim --> |
| Janela reduzida | 9842 | 38,52% (23,52% a 53,53%) | 17,38% (8,72% a 27,23%) | sim <!-- check external_sensitivity|cric:window_factor_0.75|stacking-minus-resnet50|h1_non_inferior|sim --> |
| Janela ampliada | 9842 | 1,29% (0,12% a 2,86%) | 0,06% (0,00% a 0,19%) | sim <!-- check external_sensitivity|cric:window_factor_1.5|stacking-minus-resnet50|h1_non_inferior|sim --> |
| Sem células com reflexão | 8877 | 21,99% (9,74% a 34,70%) | 7,05% (2,12% a 13,37%) | sim <!-- check external_sensitivity|cric:no_reflection|stacking-minus-resnet50|h1_non_inferior|sim --> |

| Meta-modelo | Sensibilidade HSIL | F1 macro |
|---|---|---|
| Regressão logística | 21,79% (9,80% a 34,20%) | 25,27% (19,24% a 30,61%) |
| RandomForest | 26,48% (13,45% a 39,88%) | 27,99% (21,89% a 33,32%) |
| GradientBoosting | 16,97% (6,41% a 28,46%) | 24,60% (18,85% a 30,00%) |


## Incerteza e triagem

| Conjunto | Células com os três modelos concordando | Acurácia (unanimidade) | Acurácia (com discordância) | Sensibilidade HSIL (unanimidade) | Sensibilidade HSIL (com discordância) | AURC (entropia) |
|---|---|---|---|---|---|---|
| Herlev | 67,52% (61,72% a 73,21%) | 72,97% (64,44% a 80,98%) | 50,56% (39,00% a 62,20%) | 81,91% (72,09% a 90,48%) | 58,49% (43,48% a 73,14%) | 0,240 (0,158 a 0,338) |
| Agregado | 88,64% (86,18% a 90,91%) | 93,60% (91,37% a 95,53%) | 56,45% (46,53% a 65,96%) | 81,91% (72,09% a 90,48%) | 58,49% (43,48% a 73,14%) | 0,066 (0,036 a 0,102) |
| CRIC | 76,79% (73,42% a 80,02%) | 19,30% (15,94% a 23,04%) | 35,29% (30,38% a 40,05%) | 7,10% (1,18% a 16,73%) | 48,51% (33,23% a 59,50%) | 0,749 (0,698 a 0,797) |

Política de triagem congelada na validação: limiar de P(HSIL) 0,400 (sensibilidade para HSIL na validação 95,06%) e limiar de entropia 0,563.

| Conjunto | HSIL na fila prioritária | Anormais na fila prioritária | Fração de células prioritárias | Fração inconclusiva |
|---|---|---|---|---|
| Herlev | 87,07% (81,17% a 92,86%) | 79,10% (72,83% a 85,12%) | 67,52% (61,11% a 73,78%) | 8,39% (5,17% a 12,00%) |
| Agregado | 87,07% (81,17% a 92,86%) | 28,49% (23,21% a 34,63%) | 16,94% (14,29% a 19,89%) | 7,05% (4,60% a 9,84%) |
| CRIC | 36,52% (22,15% a 50,75%) | 23,47% (14,68% a 32,36%) | 9,76% (6,63% a 13,26%) | 20,87% (18,14% a 23,76%) |

![Curvas de cobertura-risco](../outputs/figures/results/cobertura_risco.png)


## Explicabilidade

Todas as medidas desta seção são exploratórias. Concentração do mapa no núcleo não demonstra raciocínio morfológico.

Teste de sanidade por randomização cumulativa de camadas, do topo para a entrada (correlação entre o mapa original e o do modelo randomizado; valores próximos de zero indicam que o mapa depende dos pesos):

| Modelo | Camadas randomizadas até | Spearman | SSIM |
|---|---|---|---|
| ResNet50 | fc | 0,030 (-0,122 a 0,151) | 0,308 (0,244 a 0,366) |
| ResNet50 | layer4 | -0,123 (-0,257 a 0,034) | 0,310 (0,242 a 0,391) |
| ResNet50 | layer3 | -0,145 (-0,275 a 0,009) | 0,312 (0,242 a 0,397) |
| ResNet50 | layer2 | -0,141 (-0,279 a -0,003) | 0,380 (0,327 a 0,432) |
| ResNet50 | layer1 | 0,104 (0,022 a 0,185) | 0,469 (0,416 a 0,523) |
| ResNet50 | conv1+bn1 | -0,017 (-0,105 a 0,065) | 0,457 (0,416 a 0,486) |
| EfficientNet-B0 | classifier | 0,004 (-0,114 a 0,096) | 0,324 (0,293 a 0,358) |
| EfficientNet-B0 | features.8 | -0,146 (-0,265 a 0,012) | 0,192 (0,159 a 0,223) |
| EfficientNet-B0 | features.6+features.7 | -0,052 (-0,270 a 0,170) | 0,337 (0,217 a 0,438) |
| EfficientNet-B0 | features.4+features.5 | -0,036 (-0,232 a 0,167) | 0,354 (0,232 a 0,455) |
| EfficientNet-B0 | features.2+features.3 | -0,035 (-0,230 a 0,168) | 0,355 (0,232 a 0,456) |
| EfficientNet-B0 | features.0+features.1 | -0,035 (-0,231 a 0,168) | 0,355 (0,232 a 0,456) |
| ViT-B/16 | heads | 0,923 (0,884 a 0,958) | 0,884 (0,858 a 0,912) |
| ViT-B/16 | encoder.layers.encoder_layer_9+encoder.layers.encoder_layer_10+encoder.layers.encoder_layer_11 | 0,868 (0,827 a 0,915) | 0,783 (0,751 a 0,820) |
| ViT-B/16 | encoder.layers.encoder_layer_6+encoder.layers.encoder_layer_7+encoder.layers.encoder_layer_8 | 0,635 (0,556 a 0,732) | 0,541 (0,488 a 0,606) |
| ViT-B/16 | encoder.layers.encoder_layer_3+encoder.layers.encoder_layer_4+encoder.layers.encoder_layer_5 | 0,505 (0,410 a 0,610) | 0,416 (0,377 a 0,465) |
| ViT-B/16 | encoder.layers.encoder_layer_0+encoder.layers.encoder_layer_1+encoder.layers.encoder_layer_2 | 0,439 (0,312 a 0,584) | 0,389 (0,344 a 0,446) |
| ViT-B/16 | conv_proj | 0,375 (0,236 a 0,538) | 0,362 (0,310 a 0,429) |

Concentração no núcleo e na célula (SIPaKMeD, teste):

| Mapa | Energia no núcleo | Energia na célula | Pico no núcleo |
|---|---|---|---|
| ResNet50 | 8,45% (7,59% a 9,33%) | 57,41% (55,45% a 59,36%) | 7,46% (5,19% a 9,94%) |
| EfficientNet-B0 | 12,97% (11,85% a 14,07%) | 64,80% (63,09% a 66,46%) | 62,10% (56,32% a 67,85%) |
| ViT-B/16 (sem suavização) | 8,70% (7,62% a 9,81%) | 63,99% (61,48% a 66,64%) | 10,15% (7,41% a 13,13%) |
| ViT-B/16 (suavização da interface) | 8,83% (7,78% a 9,92%) | 63,50% (61,03% a 66,12%) | 10,15% (7,35% a 13,20%) |
| Linha de base: mapa uniforme | 6,38% (5,77% a 6,98%) | 44,20% (42,92% a 45,46%) | 0,00% (0,00% a 0,00%) |
| Linha de base: mapa centrado | 24,65% (22,41% a 26,86%) | 87,00% (85,96% a 87,97%) | 68,09% (62,90% a 73,13%) |

Fidelidade por remoção (área sob a curva da probabilidade da classe; deleção menor e inserção maior que a ordem aleatória indicam mapa informativo):

| Modelo | Deleção (mapa) | Deleção (aleatória) | Inserção (mapa) | Inserção (aleatória) |
|---|---|---|---|---|
| ResNet50 | 0,526 (0,441 a 0,594) | 0,640 (0,591 a 0,683) | 0,773 (0,735 a 0,807) | 0,640 (0,590 a 0,682) |
| EfficientNet-B0 | 0,586 (0,533 a 0,641) | 0,640 (0,586 a 0,693) | 0,803 (0,764 a 0,842) | 0,643 (0,593 a 0,694) |
| ViT-B/16 | 0,719 (0,653 a 0,786) | 0,770 (0,717 a 0,820) | 0,773 (0,720 a 0,821) | 0,773 (0,720 a 0,821) |

No CRIC, distância do pico do mapa ao centro do núcleo, normalizada pelo lado da janela (o recorte é centrado no núcleo, então um mapa centrado teria distância 0,003):

| Modelo | Distância do pico ao núcleo |
|---|---|
| ResNet50 | 0,245 (0,217 a 0,262) |
| EfficientNet-B0 | 0,236 (0,152 a 0,304) |
| ViT-B/16 | 0,338 (0,293 a 0,375) |

Pranchas de casos selecionados por regra determinística em outputs/figures/xai/.

Contribuição média absoluta de cada modelo-base para a pontuação de cada classe no stacking:

| Conjunto | Modelo-base | HSIL | LSIL | NILM |
|---|---|---|---|---|
| Agregado | ResNet50 | 0,418 | 0,496 | 0,546 |
| Agregado | EfficientNet-B0 | 0,447 | 0,487 | 0,592 |
| Agregado | ViT-B/16 | 0,419 | 0,505 | 0,592 |
| CRIC | ResNet50 | 0,388 | 0,679 | 0,391 |
| CRIC | EfficientNet-B0 | 0,375 | 0,631 | 0,454 |
| CRIC | ViT-B/16 | 0,347 | 0,663 | 0,461 |


## Análises exploratórias registradas depois da avaliação externa

Duas emendas ao protocolo, registradas depois da avaliação externa e antes de qualquer treino, em `configs/protocol_model2.yaml` e `configs/protocol_fullfield.yaml`. Não alteram as hipóteses H1 e H2 nem o resultado principal. O modelo 2 é uma EfficientNet-B0 treinada em SIPaKMeD, Herlev e CRIC, com o mesmo realce de contraste para todas as bases, perda focal e amostragem que equilibra as classes dentro de cada base. O experimento de campo inteiro compara, no SIPaKMeD, o recorte manual, a detecção com YOLO e com Cellpose seguida do classificador de recortes e um classificador da imagem de campo inteira.


### Modelo 2: dados

| Partição | Base | Células | HSIL | LSIL | NILM | Imagens de origem | Imagens com HSIL |
|---|---|---|---|---|---|---|---|
| Treino | SIPaKMeD | 2679 | 0 | 1063 | 1616 | 635 | 0 |
| Treino | Herlev | 490 | 265 | 98 | 127 | 288 | 128 |
| Treino | CRIC | 6230 | 1067 | 816 | 4347 | 237 | 27 |
| Validação | SIPaKMeD | 552 | 0 | 218 | 334 | 131 | 0 |
| Validação | Herlev | 153 | 81 | 30 | 42 | 81 | 37 |
| Validação | CRIC | 1586 | 236 | 293 | 1057 | 79 | 9 |
| Teste | SIPaKMeD | 818 | 0 | 357 | 461 | 200 | 0 |
| Teste | Herlev | 274 | 147 | 54 | 73 | 170 | 78 |
| Teste | CRIC | 2187 | 561 | 251 | 1375 | 79 | 9 |

Grupos (imagens de origem) presentes em mais de uma partição: 1, o do Herlev já registrado na auditoria. O CRIC foi dividido por imagem; nenhuma base informa a paciente.


### Modelo 2: escolhas na validação

| Classificador | Temperatura | Limiar de HSIL | Sensibilidade HSIL na validação |
|---|---|---|---|
| Modelo 2 | 1,381 | 0,441 | 90,22% |
| Stacking (modelo 1) | 0,687 | 0,652 | 90,12% |
| EfficientNet-B0 (modelo 1) | 0,865 | 0,565 | 90,12% |

O modelo 2 usa a validação das três bases; o modelo 1, a validação canônica (SIPaKMeD e Herlev). O limiar é o maior com sensibilidade para HSIL de pelo menos 90% na validação.


### Modelo 2: teste por base de origem

| Conjunto | Classificador | Sensibilidade HSIL | HSIL→NILM | Sensibilidade NILM | Acurácia balanceada | F1 macro | AUPRC HSIL | AUPRC anormal |
|---|---|---|---|---|---|---|---|---|
| Agregado | Modelo 2 | 68,79% (59,43% a 75,00%) | 20,06% (14,42% a 28,76%) | 97,33% (95,68% a 98,68%) | 82,06% (78,51% a 84,95%) | 84,07% (80,91% a 86,47%) | 0,922 (0,821 a 0,960) | 0,971 (0,950 a 0,984) |
| Agregado | Stacking (modelo 1) | 44,49% (25,68% a 62,59%) | 9,18% (4,00% a 16,67%) | 32,79% (27,96% a 38,26%) | 56,53% (50,00% a 62,84%) | 49,53% (41,70% a 56,23%) | 0,684 (0,456 a 0,835) | 0,648 (0,577 a 0,730) |
| Agregado | EfficientNet-B0 (modelo 1) | 44,35% (26,27% a 61,21%) | 7,20% (3,98% a 13,20%) | 35,94% (30,75% a 41,65%) | 57,53% (51,30% a 63,47%) | 50,57% (43,02% a 56,93%) | 0,678 (0,457 a 0,821) | 0,712 (0,607 a 0,805) |
| SIPaKMeD | Modelo 2 | — | — | 98,26% (96,60% a 99,57%) | 96,05% (94,03% a 97,73%) | 96,25% (94,37% a 97,86%) | — | 0,994 (0,988 a 0,998) |
| SIPaKMeD | Stacking (modelo 1) | — | — | 97,61% (94,28% a 99,74%) | 97,27% (95,15% a 98,83%) | 97,27% (94,94% a 98,85%) | — | 0,995 (0,989 a 0,999) |
| SIPaKMeD | EfficientNet-B0 (modelo 1) | — | — | 96,96% (94,27% a 99,05%) | 97,08% (95,38% a 98,45%) | 97,02% (95,17% a 98,41%) | — | 0,994 (0,986 a 0,998) |
| Herlev | Modelo 2 | 46,26% (38,46% a 54,60%) | 44,22% (35,65% a 53,15%) | 87,67% (77,92% a 96,11%) | 55,75% (49,52% a 62,18%) | 52,14% (45,00% a 58,58%) | 0,690 (0,582 a 0,795) | 0,946 (0,911 a 0,973) |
| Herlev | Stacking (modelo 1) | 73,47% (64,15% a 82,35%) | 21,09% (13,10% a 30,50%) | 67,12% (52,63% a 83,93%) | 61,06% (53,21% a 69,45%) | 62,06% (53,83% a 69,78%) | 0,735 (0,623 a 0,843) | 0,894 (0,814 a 0,959) |
| Herlev | EfficientNet-B0 (modelo 1) | 69,39% (58,90% a 79,31%) | 24,49% (14,88% a 34,56%) | 65,75% (51,47% a 81,82%) | 59,86% (51,53% a 68,14%) | 60,39% (51,80% a 68,03%) | 0,703 (0,591 a 0,826) | 0,869 (0,779 a 0,948) |
| CRIC | Modelo 2 | 74,69% (66,72% a 82,30%) | 13,73% (6,71% a 20,53%) | 97,53% (95,30% a 99,16%) | 80,91% (76,42% a 85,67%) | 82,13% (76,66% a 87,02%) | 0,964 (0,898 a 0,988) | 0,966 (0,921 a 0,986) |
| CRIC | Stacking (modelo 1) | 36,90% (4,69% a 59,22%) | 6,06% (0,24% a 14,16%) | 9,24% (6,37% a 12,17%) | 47,52% (36,86% a 55,23%) | 30,95% (16,64% a 38,80%) | 0,728 (0,248 a 0,915) | 0,444 (0,322 a 0,578) |
| CRIC | EfficientNet-B0 (modelo 1) | 37,79% (8,19% a 58,69%) | 2,67% (0,00% a 5,98%) | 13,89% (10,25% a 17,98%) | 49,10% (39,35% a 56,32%) | 33,35% (21,02% a 40,76%) | 0,703 (0,289 a 0,890) | 0,614 (0,430 a 0,756) |

Sugestão pela classe de maior probabilidade. O teste do CRIC é do mesmo domínio do treino do modelo 2 e externo para o modelo 1; a comparação entre os dois no CRIC não é entre avaliações equivalentes.


### Modelo 2: com o limiar de HSIL escolhido na validação

| Conjunto | Classificador | Sensibilidade HSIL | HSIL→NILM | Sensibilidade NILM | Sensibilidade anormal | Especificidade anormal |
|---|---|---|---|---|---|---|
| Agregado | Modelo 2 | 68,64% (59,62% a 74,69%) | 20,20% (14,43% a 28,85%) | 97,28% (95,64% a 98,61%) | 82,26% (78,08% a 86,28%) | 97,28% (95,64% a 98,61%) |
| Agregado | Stacking (modelo 1) | 36,30% (20,67% a 55,63%) | 13,42% (5,40% a 24,36%) | 32,95% (28,08% a 38,42%) | 91,90% (86,33% a 96,18%) | 32,95% (28,08% a 38,42%) |
| Agregado | EfficientNet-B0 (modelo 1) | 36,86% (22,27% a 51,81%) | 9,60% (5,40% a 16,63%) | 36,25% (31,12% a 42,03%) | 93,87% (91,27% a 96,03%) | 36,25% (31,12% a 42,03%) |
| Herlev | Modelo 2 | 47,62% (39,63% a 56,17%) | 42,86% (34,14% a 51,83%) | 86,30% (74,67% a 96,08%) | 65,67% (57,89% a 73,22%) | 86,30% (74,67% a 96,08%) |
| Herlev | Stacking (modelo 1) | 68,03% (58,46% a 77,04%) | 24,49% (16,43% a 33,60%) | 69,86% (55,41% a 86,00%) | 79,60% (72,25% a 86,04%) | 69,86% (55,41% a 86,00%) |
| Herlev | EfficientNet-B0 (modelo 1) | 64,63% (53,80% a 75,00%) | 28,57% (18,64% a 38,93%) | 65,75% (51,47% a 81,82%) | 76,12% (67,54% a 84,04%) | 65,75% (51,47% a 81,82%) |
| CRIC | Modelo 2 | 74,15% (66,29% a 81,79%) | 14,26% (6,41% a 21,67%) | 97,53% (95,47% a 99,12%) | 81,28% (74,16% a 87,27%) | 97,53% (95,47% a 99,12%) |
| CRIC | Stacking (modelo 1) | 27,99% (2,15% a 51,19%) | 10,52% (0,34% a 23,92%) | 9,31% (6,45% a 12,30%) | 92,73% (83,75% a 99,79%) | 9,31% (6,45% a 12,30%) |
| CRIC | EfficientNet-B0 (modelo 1) | 29,59% (5,13% a 46,83%) | 4,63% (0,00% a 10,44%) | 14,33% (10,57% a 18,46%) | 96,80% (92,86% a 100,00%) | 14,33% (10,57% a 18,46%) |


### Modelo 2: diferenças pareadas

| Conjunto | Comparação | Δ sensibilidade HSIL | Δ HSIL→NILM | Δ acurácia balanceada | Δ AUPRC HSIL | Δ AUPRC anormal |
|---|---|---|---|---|---|---|
| Agregado | Modelo 2 − Stacking (modelo 1) | 24,29 p.p. (4,10 p.p. a 43,07 p.p.) | 10,88 p.p. (5,49 p.p. a 17,92 p.p.) | 25,53 p.p. (18,77 p.p. a 32,24 p.p.) | 0,238 (0,100 a 0,438) | 0,323 (0,247 a 0,389) |
| Agregado | Modelo 2 − EfficientNet-B0 (modelo 1) | 24,44 p.p. (5,37 p.p. a 41,85 p.p.) | 12,85 p.p. (8,49 p.p. a 18,52 p.p.) | 24,53 p.p. (18,15 p.p. a 30,93 p.p.) | 0,244 (0,120 a 0,431) | 0,258 (0,177 a 0,348) |
| SIPaKMeD | Modelo 2 − Stacking (modelo 1) | — | — | -1,22 p.p. (-2,63 p.p. a 0,27 p.p.) | — | -0,001 (-0,004 a 0,001) |
| SIPaKMeD | Modelo 2 − EfficientNet-B0 (modelo 1) | — | — | -1,03 p.p. (-2,68 p.p. a 0,43 p.p.) | — | 0,001 (-0,003 a 0,004) |
| Herlev | Modelo 2 − Stacking (modelo 1) | -27,21 p.p. (-36,88 p.p. a -17,01 p.p.) | 23,13 p.p. (13,47 p.p. a 33,06 p.p.) | -5,31 p.p. (-12,59 p.p. a 1,63 p.p.) | -0,045 (-0,107 a 0,016) | 0,052 (0,004 a 0,111) |
| Herlev | Modelo 2 − EfficientNet-B0 (modelo 1) | -23,13 p.p. (-33,59 p.p. a -13,07 p.p.) | 19,73 p.p. (9,87 p.p. a 30,58 p.p.) | -4,11 p.p. (-11,41 p.p. a 3,03 p.p.) | -0,013 (-0,098 a 0,066) | 0,077 (0,012 a 0,151) |
| CRIC | Modelo 2 − Stacking (modelo 1) | 37,79 p.p. (16,62 p.p. a 70,07 p.p.) | 7,66 p.p. (0,87 p.p. a 14,86 p.p.) | 33,39 p.p. (25,59 p.p. a 45,17 p.p.) | 0,236 (0,057 a 0,685) | 0,522 (0,400 a 0,627) |
| CRIC | Modelo 2 − EfficientNet-B0 (modelo 1) | 36,90 p.p. (17,88 p.p. a 67,15 p.p.) | 11,05 p.p. (5,86 p.p. a 17,10 p.p.) | 31,81 p.p. (24,47 p.p. a 42,60 p.p.) | 0,261 (0,089 a 0,634) | 0,352 (0,227 a 0,502) |

Diferenças pareadas nas mesmas células, com IC 95% por bootstrap agrupado por imagem de origem.


### Modelo 2: teste de atalho de origem

| Par de bases | Modelo 2 | Stacking (modelo 1) | EfficientNet-B0 (modelo 1) |
|---|---|---|---|
| Herlev × SIPaKMeD | 0,811 (0,704 a 0,892) | 0,704 (0,570 a 0,807) | 0,771 (0,646 a 0,862) |
| Herlev × CRIC | 0,747 (0,624 a 0,842) | 0,834 (0,721 a 0,914) | 0,826 (0,713 a 0,912) |
| CRIC × SIPaKMeD | 0,565 (0,478 a 0,652) | 0,798 (0,723 a 0,864) | 0,772 (0,693 a 0,842) |

AUROC de uma regressão logística que prevê a base a partir das probabilidades do classificador, nas células LSIL e NILM da validação, com validação cruzada agrupada. Acaso: 0,500.


### Campo inteiro: dados

| Partição do SIPaKMeD | Imagens de campo | Imagens anormais | Células anotadas |
|---|---|---|---|
| Treino | 635 | 305 | 2679 |
| Validação | 131 | 60 | 552 |
| Teste | 200 | 96 | 818 |

CRIC: 400 imagens, 341 com alguma célula não NILM e 211 com alguma célula LSIL, HSIL ou SCC.


### Campo inteiro: teste do SIPaKMeD (anormal versus NILM por imagem de campo)

| Agregação | Braço | AUPRC | AUROC | Sensibilidade | Especificidade | Campos sem células | Células por campo (mediana) |
|---|---|---|---|---|---|---|---|
| Máximo | A: recorte manual | 0,991 (0,981 a 0,998) | 0,990 (0,978 a 0,998) | 95,83% (91,67% a 98,96%) | 96,15% (92,31% a 99,04%) | 0 | 3 |
| Máximo | B1: YOLO e recortes | 0,950 (0,917 a 0,976) | 0,934 (0,887 a 0,972) | 93,75% (88,54% a 97,92%) | 75,96% (67,31% a 83,65%) | 3 | 4 |
| Máximo | B2: Cellpose e recortes | 0,928 (0,891 a 0,963) | 0,937 (0,905 a 0,965) | 94,79% (90,62% a 98,96%) | 77,88% (70,19% a 85,58%) | 0 | 25 |
| Máximo | C: campo inteiro | 0,978 (0,961 a 0,992) | 0,980 (0,963 a 0,993) | 94,79% (90,62% a 98,96%) | 94,23% (89,42% a 98,08%) | — | — |
| Média | A: recorte manual | 0,989 (0,973 a 0,999) | 0,990 (0,977 a 0,999) | 91,67% (86,46% a 96,88%) | 99,04% (97,12% a 100,00%) | 0 | 3 |
| Média | B1: YOLO e recortes | 0,966 (0,940 a 0,987) | 0,946 (0,901 a 0,983) | 93,75% (88,54% a 97,92%) | 84,62% (77,88% a 90,38%) | 3 | 4 |
| Média | B2: Cellpose e recortes | 0,962 (0,941 a 0,982) | 0,964 (0,942 a 0,983) | 85,42% (78,12% a 91,67%) | 91,35% (85,58% a 96,15%) | 0 | 25 |
| Média | C: campo inteiro | 0,978 (0,961 a 0,992) | 0,980 (0,963 a 0,993) | 94,79% (90,62% a 98,96%) | 94,23% (89,42% a 98,08%) | — | — |

Sensibilidade e especificidade no limiar escolhido na validação (sensibilidade de pelo menos 90%). No braço C, a agregação não se aplica e o valor se repete.

| Agregação | Comparação | Δ AUPRC |
|---|---|---|
| Máximo | B1: YOLO e recortes − A: recorte manual | -0,041 (-0,071 a -0,016) |
| Máximo | B2: Cellpose e recortes − A: recorte manual | -0,062 (-0,099 a -0,029) |
| Máximo | C: campo inteiro − A: recorte manual | -0,012 (-0,028 a 0,000) |
| Máximo | C: campo inteiro − B1: YOLO e recortes | 0,029 (0,002 a 0,059) |
| Máximo | C: campo inteiro − B2: Cellpose e recortes | 0,050 (0,017 a 0,085) |
| Média | B1: YOLO e recortes − A: recorte manual | -0,022 (-0,050 a 0,001) |
| Média | B2: Cellpose e recortes − A: recorte manual | -0,026 (-0,050 a -0,003) |
| Média | C: campo inteiro − A: recorte manual | -0,010 (-0,028 a 0,007) |
| Média | C: campo inteiro − B1: YOLO e recortes | 0,012 (-0,011 a 0,039) |
| Média | C: campo inteiro − B2: Cellpose e recortes | 0,016 (-0,007 a 0,039) |

| Detector | Células anotadas encontradas (`IoU ≥ 0.5`) | Detecções | AUPRC por célula, recorte manual | AUPRC por célula, recorte do detector |
|---|---|---|---|---|
| YOLO | 71,76% (67,46% a 76,01%) | 1180 | 0,998 | 0,998 |
| Cellpose | 61,86% (57,27% a 66,67%) | 5915 | 0,989 | 0,988 |

AUPRC por célula nas células anotadas que o detector encontrou. AUPRC por célula em todos os recortes manuais: 0,993.


### Campo inteiro: CRIC (exploratório)

| Braço | AUROC anormal | AUPRC anormal | AUROC LSIL+ | AUPRC LSIL+ |
|---|---|---|---|---|
| A: núcleos anotados, máximo | 0,769 (0,703 a 0,835) | 0,939 (0,909 a 0,967) | 0,612 (0,556 a 0,668) | 0,594 (0,527 a 0,668) |
| A: núcleos anotados, média | 0,883 (0,844 a 0,919) | 0,978 (0,967 a 0,987) | 0,616 (0,558 a 0,671) | 0,608 (0,539 a 0,683) |
| B1: YOLO, máximo | 0,723 (0,658 a 0,783) | 0,935 (0,906 a 0,961) | 0,658 (0,603 a 0,710) | 0,642 (0,573 a 0,717) |
| B1: YOLO, média | 0,757 (0,703 a 0,808) | 0,950 (0,925 a 0,969) | 0,634 (0,581 a 0,691) | 0,642 (0,579 a 0,717) |
| B2: Cellpose, máximo | 0,740 (0,671 a 0,808) | 0,933 (0,902 a 0,962) | 0,541 (0,484 a 0,600) | 0,532 (0,468 a 0,599) |
| B2: Cellpose, média | 0,877 (0,840 a 0,911) | 0,978 (0,968 a 0,986) | 0,578 (0,521 a 0,635) | 0,559 (0,495 a 0,632) |
| C: campo inteiro | 0,524 (0,447 a 0,603) | 0,878 (0,839 a 0,917) | 0,619 (0,562 a 0,673) | 0,641 (0,573 a 0,717) |

Anormal: alguma célula não NILM no campo; prevalência 85,25%. LSIL+: alguma célula LSIL, HSIL ou SCC; prevalência 52,75%. Nenhum modelo deste experimento usou o CRIC no treino.

| Detector | Núcleos anotados cobertos | Núcleos anormais cobertos |
|---|---|---|
| YOLO | 11,83% (10,46% a 13,27%) | 13,06% (10,66% a 15,69%) |
| Cellpose | 71,32% (68,78% a 73,94%) | 64,04% (60,25% a 68,04%) |


## Engenharia

Arquitetura em camadas (núcleo de inferência, serviços, API e interface web), descrita em docs/arquitetura.md.

- Testes do backend: 168 aprovados, 0 com falha, 0 ignorados.
- Cobertura nos módulos novos: 95,41%.
- Testes de componentes do frontend: 17 aprovados.
- Testes ponta a ponta: 3 aprovados; violações sérias ou críticas de acessibilidade somadas nas páginas verificadas: 0.

Latência por imagem (ms), 200 execuções após 20 de aquecimento. Hardware: `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`.

| Dispositivo | Configuração | p50 | p95 | Máximo | Memória máxima (MB) |
|---|---|---|---|---|---|
| CPU | sem mapas | 1408,723 | 1541,542 | 1608,230 | — |
| CPU | com mapas | 5455,102 | 6933,435 | 7329,519 | — |
| GPU | sem mapas | 99,083 | 107,961 | 352,020 | 453,731 |
| GPU | com mapas | 1400,890 | 1650,570 | 1966,827 | 896,180 |

Os tempos medem o processamento do sistema; não há alegação sobre o tempo de triagem do profissional.


## Limitações

- Avaliação de células isoladas, não de lâminas; a sugestão não substitui a leitura da lâmina.
- Bases públicas pequenas; todo HSIL do desenvolvimento vem do Herlev, o que confunde classe e base de origem.
- Rótulos harmonizados para Bethesda a partir das classes nativas de SIPaKMeD e Herlev.
- Métricas de teste do stacking não são livres de seleção do meta-modelo.
- O OOF usado para treinar o meta-modelo pode ser otimista no Herlev (células irmãs em dobras diferentes); não foi possível verificar.
- A H1 foi planejada com poder limitado: o cálculo prévio mostrou poder adequado apenas para diferenças verdadeiras favoráveis ao stacking.
- Recortes do CRIC feitos a partir do ponto do núcleo, com janela fixa, diferente dos recortes das bases de treino.
- Concentração dos mapas no núcleo medida só no SIPaKMeD (máscaras do Herlev indisponíveis).
- Sem estudo com profissionais e sem validação clínica; a usabilidade se apoia em avaliação heurística e em medidas automáticas.

- Modelo 2: o teste do CRIC é do mesmo domínio do treino, e não resta base externa para esse modelo.
- Modelo 2: as células HSIL do teste do CRIC vêm de 9 imagens, e o intervalo de confiança depende desse número pequeno de grupos.
- Modelo 2: ASC-US e ASC-H ficaram fora do treino e do teste.
- Nenhuma base identifica a paciente; imagens da mesma paciente podem ter caído em partições diferentes do CRIC no modelo 2.
- Campo inteiro: tarefa binária por imagem de campo; no CRIC, com LSIL+ como rótulo, todos os braços ficaram próximos do acaso.


## Itens para a autora completar

- Avaliação heurística em reports/avaliacao_heuristica.md, com a orientação.
- Pendências de texto em reports/pendencias_texto_tcc.md.
- Confirmação do enquadramento ético da avaliação externa com a orientação (ver reports/desvios_de_protocolo.md).


---

Fontes dos números por seção (artefatos em outputs/metrics):

- Auditoria metodológica: `audit_groups.json`, `generation_reproduction.json`, `internal_ic_reproduction.json`, `validation_selection.json`
- Dados: `audit_groups.json`, `external_cric.json`, `external_design.json`
- Avaliação interna: `internal_meta_model_sensitivity.json`, `internal_sensitivity.json`, `internal_test.json`
- Avaliação externa no CRIC: `external_cric.json`, `external_h2.json`, `external_secondary.json`, `external_sensitivity.json`
- Incerteza e triagem: `external_cric.json`, `internal_test.json`, `validation_selection.json`
- Explicabilidade: `external_cric.json`, `internal_sensitivity.json`, `xai_concentration.json`, `xai_cric.json`, `xai_plates.json`, `xai_removal.json`, `xai_sanity.json`
- Análises exploratórias registradas depois da avaliação externa: `fullfield_cric.json`, `fullfield_data.json`, `fullfield_test.json`, `model2_origin_probe.json`, `model2_splits.json`, `model2_test.json`, `model2_validation_selection.json`
- Engenharia: `engineering_quality.json`, `performance_latency.json`
