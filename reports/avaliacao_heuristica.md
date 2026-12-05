# Avaliação heurística da interface (modelo para preenchimento)

Avaliação pelas 10 heurísticas de Nielsen, feita de forma independente por cada avaliador (autora e orientação) e depois consolidada. Este documento contém só o roteiro e os campos; achados e severidades são preenchidos pelos avaliadores.

## Preparação

- Versão avaliada (commit): ______________________
- Data: ____/____/______
- Avaliador: ______________________
- Ambiente: navegador, resolução, modo claro ou escuro: ______________________
- Pesos: reais ou sintéticos: ______________________

Escala de severidade: 0 = não é problema; 1 = cosmético; 2 = menor; 3 = maior; 4 = catástrofe.

## Tarefas a percorrer

1. Triar um caso de 10 células: criar o caso, acompanhar o processamento, abrir a célula mais prioritária, ler a sugestão e a incerteza, registrar a decisão em todas as células usando o teclado.
2. Contestar uma sugestão: abrir uma célula, inspecionar os mapas com zoom e opacidade, abrir "Como o ensemble decidiu", discordar escolhendo outra classe com justificativa e conferir que a sugestão original continua registrada.
3. Gerar o relatório do caso e salvá-lo em PDF pelo navegador.
4. Consultar a página "Sobre o modelo" e a trilha de auditoria.
5. Tentar enviar arquivos inválidos (formato errado, imagem muito pequena) e observar as mensagens.

## Telas

Fila de trabalho · Novo caso · Caso · Relatório do caso · Sobre o modelo · Auditoria.

## Registro de achados

Use uma linha por achado. Um mesmo problema pode violar mais de uma heurística.

| Nº | Heurística | Tela ou tarefa | Descrição do problema | Severidade (0–4) | Recomendação |
|---|---|---|---|---|---|
| | H1 Visibilidade do estado do sistema | | | | |
| | H2 Correspondência com o mundo real | | | | |
| | H3 Controle e liberdade do usuário | | | | |
| | H4 Consistência e padrões | | | | |
| | H5 Prevenção de erros | | | | |
| | H6 Reconhecer em vez de lembrar | | | | |
| | H7 Flexibilidade e eficiência de uso | | | | |
| | H8 Estética e design minimalista | | | | |
| | H9 Ajudar a reconhecer, diagnosticar e corrigir erros | | | | |
| | H10 Ajuda e documentação | | | | |

## Pontos de atenção sugeridos para cada heurística

- H1: progresso do processamento do caso; confirmação da revisão registrada; aviso de serviço indisponível.
- H2: termos clínicos (NILM, LSIL, HSIL, "sugestão do sistema", "revisão prioritária"); ausência de jargão de aprendizado de máquina na camada principal.
- H3: cancelar a discordância; voltar do relatório ao caso; ausência de exclusão de revisão (só nova revisão).
- H4: selos de prioridade iguais na fila, no caso e no relatório; atalhos de teclado.
- H5: validação de arquivos antes do envio; discordância exige classe diferente da sugerida; perfis de pesquisa escondidos e com aviso.
- H6: legenda da escala de cores; atalhos visíveis na tela do caso.
- H7: atalhos A, D, 1, 2, 3 e setas; zoom sincronizado entre os painéis.
- H8: densidade da tela do caso; painéis recolhidos (explicação do ensemble e detalhes técnicos).
- H9: mensagens de erro de upload e de falha do mapa de um modelo.
- H10: página "Sobre o modelo"; avisos de uso no relatório.

## Consolidação (preencher após as avaliações individuais)

| Nº | Problema consolidado | Heurísticas | Severidade média | Avaliadores que encontraram | Decisão (corrigir agora, registrar como limitação) |
|---|---|---|---|---|---|
| | | | | | |

## Medidas objetivas já disponíveis

As medidas automáticas (violações do axe-core por página, ausência de rolagem horizontal em 1366 e 1024 px, navegação por teclado) vêm dos testes ponta a ponta e estão relatadas em `reports/RESULTADOS_TCC.md`. Elas complementam, mas não substituem, esta avaliação.
