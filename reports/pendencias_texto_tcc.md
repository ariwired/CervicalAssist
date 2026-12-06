# Pendências de texto do TCC

Situação de cada item na versão da monografia preparada para a defesa de 14/12/2026. Os itens estão separados em três grupos: bloqueantes (o texto ou a defesa ficam errados sem eles), dependentes da orientação (só a orientação pode fechar) e resolvidos.

## Bloqueantes

Nenhum item de texto está aberto neste grupo. O que ainda decide a forma da defesa é a resposta da orientação à pergunta A abaixo.

## Dependem da orientação

A. Entrega à banca: confirmar se a monografia já foi entregue e até quando pode mudar. A versão de 23/11 está guardada em `tcc/versao_2026-11-23/`. Se ela já estiver com a banca, as análises exploratórias (modelo 2 e campo inteiro) entram na apresentação como atualização posterior à entrega, e o texto novo vira a versão final pós-defesa.

18. Ética: o texto registra o enquadramento da avaliação no CRIC (base pública, sem identificação de pacientes, parágrafo único do art. 1º da Resolução CNS nº 510/2016). Falta a confirmação da orientação, com data, de que não é preciso submeter ao CEP. O mesmo vale para as bases SIPaKMeD e Herlev.

20. Avaliação heurística: `reports/avaliacao_heuristica.md` continua como roteiro, sem achados. O texto não afirma que ela foi feita e sustenta a usabilidade só nas medidas automáticas de acessibilidade. Se a orientação fizer a avaliação antes da defesa, os achados entram no texto; senão, ela fica como limitação, que já está declarada.

## Resolvidos

1. Estimativa do INCA atualizada para o triênio 2026 a 2028, com citação.
2. Rastreamento primário por teste de DNA-HPV no SUS descrito na introdução; o sistema é apresentado como apoio à citologia.
3. Citações quebradas corrigidas; a compilação não deixa referência nem citação indefinida.
4. Rodapé com "Análise e Desenvolvimento de Sistemas".
5. A monografia não tem cronograma; o item era do pré-projeto.
6. TRIPOD+AI, CLAIM 2024, Durkalski et al., Rezende et al. e Adebayo et al. estão nas referências e citados.
7. Coskun, Kaplanoğlu et al. não é citado; o item deixou de se aplicar.
8. a 11. API, interface web, persistência auditável, perfil de pré-processamento "Externo" e política de fila estão na metodologia e na arquitetura; os trabalhos futuros foram reescritos.
12. a 17. Comparador da H1 escolhido na validação, meta-modelo declarado como não livre de seleção, estatística agrupada, definição dos grupos, confundimento entre HSIL e Herlev com o teste de atalho, e recorte, sensibilidade e poder da avaliação externa estão no texto.
19. Escala de cores perceptualmente uniforme e caráter exploratório das métricas dos mapas estão no texto.

## Itens novos, resolvidos nesta versão

21. Análises exploratórias posteriores à avaliação externa (modelo 2 e campo inteiro) descritas no método, nos resultados, nas ameaças à validade, na conclusão, no resumo e no abstract, com as tabelas geradas a partir dos registros por `scripts/tcc_tabelas.py`.
22. Todos os números do texto conferidos contra os registros por `scripts/verificar_numeros_tcc.py`.
23. Faixa de aviso "protótipo de pesquisa, não destinado a uso clínico" em todas as telas, descrita na seção da interface.
