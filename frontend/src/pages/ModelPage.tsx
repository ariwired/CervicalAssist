import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { ReferenceMetric } from "../api/types";
import { ErrorNote, PageHeader, Skeleton } from "../components/Layout";
import { DATASET_LABEL, MODEL_LABEL, percent, shortHash } from "../lib/format";

const DATASETS = ["test:sipakmed", "test:herlev", "test", "cric"];
const CLASSIFIERS = ["resnet50", "efficientnet", "vit", "stacking"];
const METRICS: { key: string; label: string }[] = [
  { key: "sensitivity_HSIL", label: "Sensibilidade para HSIL" },
  { key: "hsil_to_nilm_rate", label: "HSIL sugerido como NILM" },
  { key: "accuracy", label: "Acurácia" },
];

/** Valor de uma métrica com o intervalo de confiança. */
function cell(metric: ReferenceMetric | undefined): string {
  if (!metric || metric.value === null) return "—";
  const interval =
    metric.ci_low !== null && metric.ci_high !== null
      ? ` [${percent(metric.ci_low)}; ${percent(metric.ci_high)}]`
      : "";
  return `${percent(metric.value)}${interval}`;
}

/** Descrição do modelo e métricas lidas dos registros de avaliação. */
export function ModelPage() {
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, retry: false });
  if (models.isPending) return <Skeleton lines={6} />;
  if (models.isError) return <ErrorNote error={models.error} />;
  const info = models.data;
  const find = (dataset: string, classifier: string, metric: string) =>
    info.reference_metrics.find(
      (m) => m.dataset === dataset && m.classifier === classifier && m.metric === metric,
    );
  const datasets = DATASETS.filter((d) => info.reference_metrics.some((m) => m.dataset === d));

  return (
    <>
      <PageHeader title="Sobre o modelo" />
      <div className="space-y-4">
        <section className="card space-y-2 p-4 text-sm" aria-labelledby="titulo-uso">
          <h2 id="titulo-uso" className="text-base font-semibold">
            Para que serve e para que não serve
          </h2>
          <p>
            O CervicalAssist sugere uma classe (NILM, LSIL ou HSIL) para imagens de células isoladas de
            citologia cervical e ordena a fila de revisão. A decisão é sempre do profissional.
          </p>
          <p>
            No SUS, o teste de DNA-HPV passou a ser o rastreamento primário e a citologia é o exame de triagem
            das mulheres com teste positivo. O sistema foi pensado como apoio a essa citologia de triagem, não
            ao rastreamento primário.
          </p>
          <ul className="list-disc pl-5">
            <li>É um protótipo de pesquisa, sem validação clínica e sem estudo com profissionais.</li>
            <li>Analisa células isoladas; não avalia a lâmina inteira nem a adequação da amostra.</li>
            <li>
              Não reconhece categorias como ASC-US, ASC-H e carcinoma; essas células recebem uma das três
              classes.
            </li>
          </ul>
        </section>

        <section className="card p-4" aria-labelledby="titulo-desempenho">
          <h2 id="titulo-desempenho" className="mb-1 text-base font-semibold">
            Desempenho de referência
          </h2>
          <p className="mb-3 text-sm text-muted">
            Valores com intervalo de confiança de 95%, calculados por reamostragem de imagens de origem. O
            resultado agregado do teste interno mistura duas bases muito diferentes; leia sempre os resultados
            por base.
          </p>
          {datasets.length === 0 ? (
            <p className="text-sm">Métricas de referência ainda não disponíveis nesta instalação.</p>
          ) : (
            METRICS.map((metric) => (
              <div key={metric.key} className="mb-4 overflow-x-auto">
                <table className="w-full text-sm">
                  <caption className="mb-1 text-left font-medium">{metric.label}</caption>
                  <thead className="border-b border-line text-left text-xs text-muted">
                    <tr>
                      <th scope="col" className="py-1 pr-3 font-medium">
                        Conjunto
                      </th>
                      {CLASSIFIERS.map((c) => (
                        <th key={c} scope="col" className="py-1 pr-3 font-medium">
                          {MODEL_LABEL[c]}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((d) => (
                      <tr key={d} className="border-b border-line/60 last:border-0">
                        <th scope="row" className="py-1 pr-3 text-left font-normal">
                          {DATASET_LABEL[d] ?? d}
                        </th>
                        {CLASSIFIERS.map((c) => (
                          <td key={c} className="py-1 pr-3 tabular-nums">
                            {cell(find(d, c, metric.key))}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))
          )}
          {!info.external_evaluation_available && (
            <p className="text-sm text-muted">
              A avaliação em base externa ainda não está disponível nesta instalação.
            </p>
          )}
        </section>

        <section className="card space-y-2 p-4 text-sm" aria-labelledby="titulo-desconfiar">
          <h2 id="titulo-desconfiar" className="text-base font-semibold">
            Quando desconfiar da sugestão
          </h2>
          <ul className="list-disc space-y-1 pl-5">
            <li>
              Quando os modelos discordam ou a célula está marcada como inconclusiva: nesses casos o acerto do
              sistema é bem menor.
            </li>
            <li>
              Em sugestões de NILM para células com atipia evidente: parte das células HSIL é sugerida como
              NILM (ver tabela acima).
            </li>
            <li>
              Em imagens de origem diferente das bases de treino (outro método de coloração, outro
              microscópio, esfregaço convencional): o desempenho medido em base externa é o mais próximo desse
              uso.
            </li>
            <li>
              Todas as células HSIL usadas no treino vêm de uma única base; o modelo pode ter aprendido
              características dessa base junto com as da lesão.
            </li>
          </ul>
        </section>

        <section className="card space-y-2 p-4 text-sm" aria-labelledby="titulo-versao">
          <h2 id="titulo-versao" className="text-base font-semibold">
            Versão e composição
          </h2>
          <p>
            Versão <strong>{info.model_version}</strong>
            {info.canonical_generation ? ` · geração ${info.canonical_generation.name}` : ""}. Três modelos (
            {info.base_models.map((m) => m.display_name).join(", ")}) combinados por regressão logística,
            escolhida porque permite explicar exatamente quanto cada entrada contribuiu para a sugestão.
          </p>
          <p>
            Fila prioritária: P(HSIL) a partir de {percent(info.triage_policy.hsil_threshold)} ou algum modelo
            sugerindo HSIL sem unanimidade. Limiares definidos no conjunto de validação e congelados (política
            versão {info.triage_policy.version},{" "}
            <span className="font-mono">{shortHash(info.triage_policy.sha256)}</span>).
          </p>
          <h3 className="pt-2 font-semibold">Bases de dados</h3>
          <ul className="list-disc pl-5">
            <li>
              SIPaKMeD (Plissiti et al., 2018) e Herlev (Jantzen et al., 2005): desenvolvimento e teste
              interno.
            </li>
            <li>
              CRIC Cervix (Rezende et al., 2021), licença CC BY 4.0: avaliação externa, nunca usada no
              desenvolvimento.
            </li>
          </ul>
        </section>
      </div>
    </>
  );
}
