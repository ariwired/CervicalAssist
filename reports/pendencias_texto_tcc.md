# Pendências de texto do TCC

Itens a atualizar no pré-projeto e na monografia. O texto não foi editado nesta etapa.

## Contexto e referências

1. O número de casos novos do INCA citado corresponde ao triênio 2023–2025, não a 2026–2028. Conferir a estimativa vigente no documento citado.
2. Atualizar o contexto de rastreamento: desde 2024 o Ministério da Saúde incorporou o teste de DNA-HPV como rastreamento primário no SUS, e a citologia passou a ser o exame de triagem das mulheres HPV-positivas. O CervicalAssist deve ser apresentado como apoio a essa citologia de triagem.
3. Corrigir citações quebradas (`[? ]`): ResNet50, EfficientNet-B0, ViT-B/16, stacking, CLAHE, heurísticas de Nielsen, McNemar, Resolução CNS 510/2016, Lei 14.874/2024.
4. Rodapé: "Curso de Análise de Desenvolvimento de Sistemas" está sem o "e".
5. A Tabela 2 (cronograma) aparece com a linha "Fonte" antes da tabela.
6. Incluir as referências metodológicas usadas: TRIPOD+AI (Collins et al., 2024, BMJ 385:e078378), CLAIM 2024, Durkalski et al. (2003, Statistics in Medicine 22:2417–2428), Rezende et al. (2021, Scientific Data 8:151) e Adebayo et al. (2018) para o teste de sanidade dos mapas.
7. Conferir a ordem dos autores de Coskun, Kaplanoğlu et al. (2026, Bioengineering, DOI 10.3390/bioengineering13030289) antes de citar.

## Mudanças de escopo introduzidas pela implementação

8. API REST, interface web, persistência auditável e conteinerização deixaram de ser trabalhos futuros. Atualizar a Seção 3.6 (arquitetura) e a Seção 5.1 (trabalhos futuros).
9. A interface Streamlit descrita no pré-projeto foi substituída por uma aplicação web (React) com fila de trabalho, revisão humana registrada, relatório imprimível e trilha de auditoria. As figuras de telas do pré-projeto precisam ser substituídas.
10. A interface não pede mais a base de origem da imagem. Explicar o perfil de pré-processamento "Externo" e o motivo (a escolha da base passava ao modelo informação confundida com a classe HSIL).
11. Política de triagem com fila prioritária, inconclusiva e rotina, com limiares escolhidos na validação. Descrever na metodologia.

## Divergências metodológicas a refletir no texto

12. Comparador da H1: o pré-projeto compara com "o melhor modelo isolado" (o ViT no teste). O protocolo escolheu o comparador na validação (ResNet50). Ver `reports/desvios_de_protocolo.md`, item 4.
13. Meta-modelo: declarar que a regressão logística foi fixada pelo requisito de explicação aditiva exata e que não foi a campeã da validação cruzada; as métricas de teste do stacking não são livres de seleção.
14. Estatística: substituir a descrição do bootstrap por célula e do McNemar sem correção pela estatística agrupada (bootstrap por imagem de origem, McNemar de Durkalski, Holm). Informar que os p-valores de McNemar da Tabela da IC correspondem ao qui-quadrado com correção de continuidade.
15. Grupos: o grupo do SIPaKMeD é a imagem de agrupamento dentro da classe nativa; o do Herlev é o prefixo comum dos recortes do mesmo campo. Descrever e citar a verificação de vazamento entre partições.
16. Confundimento entre HSIL e Herlev: todo HSIL do desenvolvimento vem do Herlev. Relatar o teste de atalho de origem e sempre apresentar métricas por origem.
17. Avaliação externa: descrever a política de recorte do CRIC (janela centrada no núcleo, escolhida pela razão núcleo/recorte do treino), as análises de sensibilidade e o cálculo de poder feitos antes da inferência.
18. Ética: registrar o enquadramento declarado para a avaliação no CRIC (base pública, sem dados identificáveis) e a data de confirmação com a orientação, que ainda não está registrada.
19. Explicabilidade: os mapas da interface passaram a usar escala de cores perceptualmente uniforme; as métricas quantitativas dos mapas são exploratórias e não demonstram critério morfológico.

## Avaliação de usabilidade

20. Preencher `reports/avaliacao_heuristica.md` com a orientação e incorporar os achados ao texto. Sem estudo com profissionais, a usabilidade é sustentada pela avaliação heurística e pelas medidas automáticas de acessibilidade.
