# Desvios de protocolo e decisões registradas

Cada item informa data, o que mudou em relação ao pré-projeto ou ao protocolo congelado, o motivo e o impacto. Os valores numéricos citados estão nos artefatos de `outputs/metrics/` e em `reports/RESULTADOS_TCC.md`.

## Decisões tomadas antes da avaliação externa

### 1. Enquadramento ético da avaliação externa (16/11/2026)
- Registro: a autora declarou que a avaliação externa, por ser apenas validação em base pública (CRIC Cervix, licença CC BY 4.0, sem identificação de pacientes), não requer apreciação por comitê de ética.
- Não há registro de data de verificação desse enquadramento com a orientação. O texto da declaração foi gravado no campo `ethics` de `configs/protocol_cric.yaml` antes da inferência.
- Impacto: a inferência no CRIC foi executada com base nessa declaração. Recomenda-se confirmar com a orientação.
- Texto (09/12/2026): a Seção 5.10 descreve a não submissão a comitê de ética como decisão de projeto, registrada no plano de análise antes da inferência, sem citar norma. A Resolução CNS 510/2016 não é citada: o art. 1º a restringe a Ciências Humanas e Sociais, o inciso II remete à Lei de Acesso à Informação e o inciso III a informações de domínio público, e as bases são licenciadas por laboratórios universitários.

### 2. Margem de não inferioridade da H1 (16/11/2026)
- A margem de 5 p.p. de sensibilidade para HSIL foi confirmada pela autora antes do congelamento.

### 3. Geração canônica (16/11/2026)
- Os checkpoints disponíveis reproduziram as predições salvas de validação e teste da geração de 1.092 células (diferença absoluta máxima abaixo da tolerância de 1e-3 em todas as células; ver `generation_reproduction.json`). Cenário A do plano: a geração do pré-projeto é a canônica.
- Os CSV de split foram reconstruídos a partir dos nomes de arquivo das predições (validação e teste) e do complemento no disco (treino); as contagens por classe do treino coincidem com as do OOF registrado.
- Impacto: nenhum desvio em relação ao pré-projeto.

### 4. Comparador da H1 (16/11/2026)
- Pré-projeto: comparação com "o melhor modelo isolado", que no teste interno seria o ViT-B/16.
- Protocolo: comparador escolhido pela maior sensibilidade para HSIL na validação canônica, antes de qualquer análise do CRIC. O escolhido foi o ResNet50. O ViT-B/16 entra como comparação secundária.
- Motivo: escolher o comparador olhando o teste é seleção pós-hoc.
- Impacto: muda o comparador da hipótese principal em relação ao texto do pré-projeto.

### 5. Meta-modelo (16/11/2026)
- A regressão logística (C=0,01) não foi a campeã da validação cruzada registrada nos logs; os registros apontam GradientBoosting ou RandomForest conforme a execução. Não foi encontrado no histórico dos repositórios o critério que levou à escolha da regressão logística.
- Protocolo: a regressão logística é fixada como meta-modelo primário por requisito de projeto (explicação local aditiva e exata). RandomForest e GradientBoosting, com os hiperparâmetros registrados, aparecem como análise de sensibilidade.
- Impacto: as métricas de teste do stacking não são estimativa livre de seleção; isso é declarado nos resultados.

### 6. Perfil de pré-processamento (16/11/2026)
- A interface deixou de pedir a base de origem da imagem. O padrão é o perfil "Externo" (CLAHE com clipLimit 2,0, regra da IC para tudo que não é Herlev). Os perfis SIPaKMeD e Herlev ficam disponíveis apenas como reprodução de pesquisa.
- No CRIC, o perfil primário é o externo; clipLimit 1,0 é análise de sensibilidade pré-registrada.

### 7. Estatística refeita (16/11/2026)
- Bootstrap agrupado por imagem de origem, McNemar para dados agrupados (Durkalski et al., 2003) com correção de Holm, kappas com intervalo, calibração e cobertura-risco substituem a estatística da IC (bootstrap por célula e McNemar sem correção).
- Os p-valores de McNemar publicados no pré-projeto correspondem ao teste qui-quadrado com correção de continuidade, não ao teste exato; os dois são relatados.

### 8. Limiares de triagem e temperaturas (16/11/2026)
- Limiar de P(HSIL), limiar de entropia e temperaturas de calibração escolhidos na validação canônica e congelados em `configs/triage_policy.yaml` e no protocolo antes do teste interno e do CRIC.

## Eventos após o congelamento do protocolo

### 9. Commits de código após o congelamento (16 e 17/11/2026)
- Depois do commit de congelamento foram feitos commits que alteram código sem efeito sobre a inferência ou a estatística: interface web, remoção do Streamlit, troca do mapa de cores das sobreposições (jet para viridis), variável de ambiente para a raiz do repositório, métricas de explicabilidade e correções de lint (renomeação de variável e de importações).
- O arquivo de protocolo, seu hash e os hashes dos artefatos do modelo, da política de triagem e dos splits não mudaram. A avaliação externa verificou esses hashes e exigiu árvore limpa antes de rodar; o commit da execução está registrado em cada artefato `external_*.json`.
- Impacto: nenhum sobre os números; registrado por transparência.

### 10. Execução interrompida e repetida (17/11/2026)
- A primeira execução da avaliação externa foi interrompida pelo ambiente por falta de memória da máquina, depois de concluir duas das quatro variantes de inferência e antes de qualquer cálculo estatístico. A execução foi repetida por inteiro, com o mesmo protocolo. A inferência é determinística; nenhum resultado parcial foi usado para decisão.

### 11. Exclusões no CRIC
- Nenhuma célula foi excluída por falha de leitura ou de recorte (`outputs/cric/exclusions.csv`).

## Limitações declaradas no lugar de verificação

- Vazamento entre dobras do OOF (P0-2, item 4): os arquivos de OOF não têm identificador de célula e a ordem das linhas do treino original não é recuperável, então não foi possível atribuir cada linha a uma dobra. Como na geração da IC o grupo do Herlev era o próprio arquivo, células irmãs do Herlev podem ter caído em dobras diferentes; o OOF do meta-modelo pode ser otimista no Herlev. Fica como limitação.
- Concentração dos mapas no núcleo: a pasta do Herlev disponível não tem as máscaras de segmentação; a medida foi feita só no SIPaKMeD, com os contornos distribuídos junto dos recortes.
- Conteinerização e CI: Docker não está instalado na máquina de desenvolvimento e não houve push; `docker compose up` e o workflow de CI não foram executados.

## Emenda exploratória: modelo 2 (05/12/2026)

### 12. Registro e execução
- A emenda (`configs/protocol_model2.yaml`), o código de treino e os splits do modelo 2 foram commitados (d0845c7) antes do treino completo. O modelo 1, o protocolo do CRIC e seus artefatos não foram alterados.
- O `outputs/model2/run.json` do treino registrou o commit do fim da execução (6b4a8bf), não o do início (d0845c7). Entre os dois só entrou `scripts/model2_evaluate.py`; o código de treino é idêntico. O script passou a gravar o commit no início.
- Treino na RTX 3050 de 6 GB; parada antecipada na época 23, melhor época 15 pela AUPRC macro da validação.

### 13. Regra do limiar de HSIL
- O limiar foi o maior com sensibilidade para HSIL >= 0,90 na validação, como registrado. No modelo 2 a sensibilidade por argmax na validação já passava de 0,90 no CRIC (0,953), então o limiar (0,441 após temperatura) não aumentou a sensibilidade no teste em relação ao argmax. A regra não foi alterada depois de ver o teste.

## Emenda exploratória: campo inteiro e recorte automático (05 e 06/12/2026)

### 14. Registro
- A emenda (`configs/protocol_fullfield.yaml`) foi commitada (466887b) antes de qualquer treino. Dois ajustes só de formato vieram antes do primeiro treino: o nome do modelo do Cellpose (`cyto3`) e o do arquivo de pesos do YOLO (`yolo11s.pt`, a9c8a84).
- Achado registrado na emenda antes do desenho: as imagens de campo do SIPaKMeD têm só parte das células anotadas (mediana de 3 por imagem). Por isso o YOLO treina com rótulos incompletos, a precisão da detecção não é mensurável e o braço do recorte manual funciona como oráculo.
- A detecção roda em ambiente separado (`.venv-detect`, `requirements-detect.lock`), porque ultralytics e cellpose exigiriam trocar numpy e OpenCV do ambiente dos resultados. A telemetria do Ultralytics foi desligada.

### 15. Execução interrompida e repetida (06/12/2026)
- A primeira execução do treino do YOLO (época 10 de 80) e do classificador de recortes (época 18) foi interrompida com o encerramento da sessão de trabalho, antes de qualquer predição em validação ou teste. As saídas parciais foram apagadas e os dois treinos foram refeitos do início, com o mesmo protocolo e a mesma semente. Nenhum resultado parcial foi usado.
- A primeira execução do Cellpose no SIPaKMeD terminou a detecção, mas falhou ao gravar o resultado porque faltava o pyarrow em `.venv-detect`. Foi instalada a mesma versão do ambiente principal (18.1.0, compatível com numpy 1.26.4) e a detecção foi refeita do início. O Cellpose não tem treino nem escolha que dependa dos dados.

## Revisão do texto antes do envio à banca (08/12/2026)

### 16. Regra da prancha do CRIC
- Mudou depois de ver o resultado. A regra anterior tomava as seis primeiras células HSIL de cada grupo (acerto e erro do *stacking*) pela ordem do identificador, dentro da amostra de 67 células por classe de `cric_sample()`. Nessa amostra, as células HSIL vêm só das imagens 4 e 60, e por isso os acertos eram todos da imagem 4 e os erros todos da 60: a prancha mostrava a diferença entre duas imagens de coloração diferente, e não entre acerto e erro. Dois pares de recortes também se sobrepunham.
- Regra nova: a partir de todas as 1.703 células HSIL do CRIC, uma célula por imagem de origem, sorteada com a semente 20261116, e quatro imagens sorteadas com a mesma semente em cada grupo (acerto: 371 células de 24 imagens; erro: 1.332 células de 43 imagens). A prancha foi dividida em duas figuras de quatro linhas, legíveis na página.
- Impacto: nenhum em métricas. A prancha é ilustrativa. As pranchas do teste interno mantiveram as mesmas células; só mudou a formatação (nomes das redes, vírgula decimal, barra de cores).

### 17. Amostra da distância do pico no CRIC
- A medida da distância do pico do mapa ao centro da janela (`xai_cric.json`) usa a amostra de `cric_sample()`: 201 células, as 67 primeiras de cada classe pela ordem do identificador, de 13 imagens; as 67 células HSIL vêm de duas imagens. A amostra não foi recalculada. O texto passou a descrevê-la e a tratá-la como limitação.
