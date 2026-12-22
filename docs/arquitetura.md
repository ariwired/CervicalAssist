# Arquitetura

## Componentes

```mermaid
flowchart LR
    subgraph Navegador
        UI[Interface React<br/>fila, caso, relatório, modelo, auditoria]
    end
    subgraph Backend
        API[API FastAPI]
        CS[CaseService]
        AS[AnalysisService]
        RS[ReviewService]
        TP[TriagePolicy]
        ENG[InferenceEngine]
        PRE[Preprocessor<br/>CLAHE, PadToSquare, Resize]
        MR[ModelRepository<br/>verificação de SHA-256]
        META[MetaModel<br/>regressão logística]
        XAI[Grad-CAM por modelo]
        DB[(SQLite<br/>casos, análises,<br/>revisões, auditoria)]
        FS[(Armazenamento<br/>imagens e mapas)]
    end
    UI -- HTTP /api --> API
    API --> CS --> AS
    API --> RS
    AS --> ENG --> PRE
    ENG --> MR
    ENG --> META
    ENG --> XAI
    AS --> TP
    AS --> DB
    RS --> DB
    AS --> FS
```

O núcleo de inferência (`inference/`, `models/`, `stacking/`, `vision/`, `xai/`) não conhece a API nem o banco. Os serviços (`services/`) orquestram motor, política de triagem e persistência; a API (`api/`) recebe as requisições, passa aos serviços a criação de casos e as revisões e lê o banco direto nas consultas.

## Fluxo de uma análise

1. `POST /cases` recebe as imagens e o perfil de pré-processamento. Cada arquivo é validado pelo conteúdo (decodificador, formato, dimensões entre 32 e 4096 px, até 10 MB); os inválidos voltam com o motivo e não impedem o caso.
2. O caso e as análises pendentes são gravados; as imagens são guardadas com o nome igual ao SHA-256 (opcional).
3. Em segundo plano, cada análise passa por pré-processamento, pelos três modelos-base, pelo meta-modelo, pela política de triagem e pelo Grad-CAM de cada modelo. Uma falha de mapa não interrompe a análise.
4. O resultado, as contribuições lineares do meta-modelo, os sinais de incerteza, a decisão de triagem e os metadados (versão do modelo, hashes, commit, versão da política) são persistidos. Um evento de auditoria é registrado.
5. O profissional registra concordância ou discordância em `POST /analyses/{id}/review`. A revisão nunca altera a sugestão; cada nova revisão entra no histórico.

## Modelo de dados

| Tabela | Conteúdo | Regras |
|---|---|---|
| `cases` | identificador gerado, data, perfil, número de imagens | sem dados de paciente |
| `analyses` | hash e dimensões da imagem, sugestão, P(HSIL), prioridade, regra disparada, resultado completo, versão do modelo, hashes dos artefatos, versão do código e da política | |
| `reviews` | concordância, classe sugerida, classe final, justificativa, momento | somente inserção (gatilhos impedem UPDATE e DELETE) |
| `audit_events` | tipo, entidade, resumo, momento | somente inserção |

As migrações ficam em `src/cervicalassist/persistence/migrations/` e são aplicadas no início do serviço.

## Política de triagem

Definida em `configs/triage_policy.yaml`, com limiares escolhidos no conjunto de validação e congelados antes do teste e do CRIC.

- Revisão prioritária: P(HSIL) do ensemble acima do limiar, ou algum modelo-base sugere HSIL sem unanimidade.
- Inconclusiva: os três modelos em classes diferentes, ou entropia normalizada acima do limiar.
- Rotina: demais casos.

O risco do caso é o maior P(HSIL) entre as células; a fila ordena por prioridade e depois por risco.

## Explicação

- Por modelo: Grad-CAM (manual nas CNNs; `pytorch-grad-cam` nas três últimas camadas `ln_1` do ViT), exibido com escala de cores perceptualmente uniforme e opacidade ajustável.
- No ensemble: contribuição de cada uma das nove entradas para a pontuação de cada classe, igual ao coeficiente multiplicado pela probabilidade de entrada; a soma com o termo constante é a pontuação (logit) da classe. A identidade é testada numericamente.

## Integridade

- O manifesto registra o SHA-256 dos três checkpoints e do meta-modelo; o carregamento compara antes de abrir o arquivo (o meta-modelo usa pickle) e falha se houver divergência.
- `/health` responde 503 com o motivo quando o motor não carrega; a interface mostra um aviso permanente e bloqueia novos envios.

## Decisões e alternativas descartadas

| Decisão | Alternativa descartada | Motivo |
|---|---|---|
| Regressão logística como meta-modelo | RandomForest ou GradientBoosting (campeões da validação cruzada registrada) | explicação aditiva e exata da combinação; alternativas relatadas como sensibilidade |
| Perfil "Externo" por padrão | escolher a base de origem | a escolha passava ao modelo informação confundida com HSIL |
| SQLite com Alembic | servidor de banco | uso local e de demonstração, arquivo único, migrações versionadas |
| React com TanStack Query | Streamlit | fila de trabalho, atalhos e visualizador sincronizado |
| Processamento em segundo plano com concorrência 1 | fila externa | simplicidade; uma GPU ou CPU por instância |
| Bootstrap agrupado por imagem | bootstrap por célula | células da mesma imagem não são independentes |
