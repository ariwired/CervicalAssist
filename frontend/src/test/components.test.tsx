import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppRoutes } from "../App";
import { AgreementBadge, PriorityBadge } from "../components/Badges";
import { ContributionChart, ProbabilityBars } from "../components/Charts";
import { clampView } from "../components/MapViewer";
import {
  agreementText,
  contributionRows,
  contributionSentence,
  featureLabel,
  percent,
  shortHash,
} from "../lib/format";
import { dimensionProblem, staticProblem } from "../pages/NewCasePage";
import { strongestModel } from "../pages/ReportPage";
import { HEALTH_OK, MODELS, makeAnalysis, makeCase, mockFetch } from "./fixtures";

/** Abre a interface no caminho dado. */
function renderApp(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("formatação", () => {
  it("formata percentuais e valores ausentes", () => {
    expect(percent(0.7347)).toBe("73,5%");
    expect(percent(null)).toBe("—");
    expect(shortHash("abcdef0123456789")).toBe("abcdef012345");
  });

  it("descreve a concordância entre modelos", () => {
    expect(agreementText(3, 3)).toBe("3 de 3 modelos concordam");
    expect(agreementText(2, 3)).toBe("2 de 3 modelos concordam — revisar");
    expect(agreementText(1, 3)).toBe("Modelos discordam — revisar");
  });

  it("ordena contribuições por magnitude e gera a frase", () => {
    const result = makeAnalysis().result!;
    const rows = contributionRows(result, "HSIL");
    expect(rows[0].feature).toBe("vit_HSIL");
    expect(rows.map((r) => Math.abs(r.value))).toEqual(
      [...rows.map((r) => Math.abs(r.value))].sort((a, b) => b - a),
    );
    expect(featureLabel("efficientnet_LSIL")).toBe("P(LSIL) do EfficientNet-B0");
    expect(contributionSentence(result, "HSIL")).toBe(
      "A probabilidade de HSIL atribuída pelo ViT-B/16 foi a entrada que mais aumentou a pontuação de HSIL.",
    );
    expect(contributionSentence(result, "NILM")).toContain("reduziu");
  });
});

describe("validação de arquivos", () => {
  it("rejeita formato, tamanho e dimensões fora da faixa", () => {
    expect(staticProblem(new File(["x"], "a.txt", { type: "text/plain" }))).toContain("Formato");
    expect(staticProblem(new File([], "a.png", { type: "image/png" }))).toContain("vazio");
    expect(staticProblem(new File(["x"], "a.png", { type: "image/png" }))).toBeNull();
    expect(dimensionProblem(10, 100)).toContain("pequena");
    expect(dimensionProblem(5000, 100)).toContain("grande");
    expect(dimensionProblem(224, 224)).toBeNull();
  });
});

describe("visualizador", () => {
  it("limita zoom e deslocamento", () => {
    expect(clampView({ scale: 0.2, x: 3, y: -3 })).toEqual({ scale: 1, x: 0, y: 0 });
    expect(clampView({ scale: 100, x: 0, y: 0 }).scale).toBe(8);
    const moved = clampView({ scale: 3, x: 5, y: -0.5 });
    expect(moved.x).toBe(1);
    expect(moved.y).toBe(-0.5);
  });
});

describe("selos e gráficos", () => {
  it("mostra prioridade e concordância com texto, não só cor", () => {
    render(
      <>
        <PriorityBadge priority="prioritaria" />
        <AgreementBadge agreement={1} total={3} />
      </>,
    );
    expect(screen.getByText("Revisão prioritária")).toBeInTheDocument();
    expect(screen.getByText("Modelos discordam — revisar")).toBeInTheDocument();
  });

  it("mostra as probabilidades das três classes", () => {
    render(
      <ProbabilityBars
        probabilities={{ HSIL: 0.7, LSIL: 0.2, NILM: 0.1 }}
        order={["HSIL", "LSIL", "NILM"]}
        predicted="HSIL"
      />,
    );
    expect(screen.getByText("70,0%")).toBeInTheDocument();
    expect(screen.getByText("10,0%")).toBeInTheDocument();
  });

  it("alterna a classe explicada nas contribuições", async () => {
    const user = userEvent.setup();
    render(<ContributionChart result={makeAnalysis().result!} />);
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(10);
    expect(within(table).getAllByRole("rowheader")[0]).toHaveTextContent("P(HSIL) do ViT-B/16");
    await user.click(screen.getByRole("button", { name: "LSIL" }));
    expect(within(screen.getByRole("table")).getAllByRole("rowheader")[0]).toHaveTextContent(
      "P(LSIL) do ViT-B/16",
    );
  });

  it("escolhe para o relatório o modelo de maior peso que tem mapa", () => {
    expect(strongestModel(makeAnalysis())).toBe("resnet50");
  });
});

describe("páginas", () => {
  it("mostra estado vazio da fila e aviso quando o serviço falha", async () => {
    mockFetch({
      "/health": () =>
        new Response(JSON.stringify({ status: "indisponivel", reason: "Hash divergente no manifesto." }), {
          status: 503,
        }),
      "/cases": () => ({ items: [], total: 0 }),
    });
    renderApp("/");
    expect(await screen.findByText("Nenhum caso na fila.")).toBeInTheDocument();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Análises indisponíveis.");
    expect(alert).toHaveTextContent("Hash divergente no manifesto.");
  });

  it("mostra em todas as telas o aviso de que o protótipo não é para uso clínico", async () => {
    mockFetch({ "/health": () => HEALTH_OK, "/cases": () => ({ items: [], total: 0 }) });
    renderApp("/");
    const note = await screen.findByRole("note", { name: "Aviso de uso" });
    expect(note).toHaveTextContent("Protótipo de pesquisa, não destinado a uso clínico.");
  });

  it("lista casos com prioridade e risco", async () => {
    const summary = { ...makeCase(), analyses: undefined };
    mockFetch({ "/health": () => HEALTH_OK, "/cases": () => ({ items: [summary], total: 1 }) });
    renderApp("/");
    const link = await screen.findByRole("link", { name: "caso1" });
    const row = link.closest("tr")!;
    expect(within(row).getByText("Revisão prioritária")).toBeInTheDocument();
    expect(within(row).getByText("70,0%")).toBeInTheDocument();
    expect(within(row).getByText(/Pendente/)).toBeInTheDocument();
  });

  it("registra concordância por atalho de teclado e mantém a sugestão", async () => {
    const user = userEvent.setup();
    let reviewed = false;
    const calls = mockFetch({
      "/health": () => HEALTH_OK,
      "/cases/caso1": () =>
        makeCase([
          makeAnalysis({
            reviews: reviewed
              ? [
                  {
                    id: 1,
                    created_at: "2026-11-16T12:05:00Z",
                    agrees: true,
                    suggested_class: "HSIL",
                    final_class: "HSIL",
                    justification: null,
                  },
                ]
              : [],
          }),
        ]),
      "POST /analyses/an1/review": () => {
        reviewed = true;
        return { id: 1 };
      },
    });
    renderApp("/casos/caso1");
    expect(await screen.findByRole("heading", { name: /HSIL — lesão de alto grau/ })).toBeInTheDocument();
    expect(screen.getByText("2 de 3 modelos concordam — revisar")).toBeInTheDocument();
    expect(screen.getByText(/não demonstra que o modelo usou/)).toBeInTheDocument();
    expect(screen.getByText("Mapa indisponível para este modelo.")).toBeInTheDocument();
    await user.keyboard("a");
    await waitFor(() => expect(calls.some((c) => c.init?.method === "POST")).toBe(true));
    const post = calls.find((c) => c.init?.method === "POST")!;
    expect(JSON.parse(String(post.init!.body))).toEqual({ agrees: true });
    expect(await screen.findByText(/concorda — classe final HSIL/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /HSIL — lesão de alto grau/ })).toBeInTheDocument();
  });

  it("exige classe diferente ao discordar e envia a justificativa", async () => {
    const user = userEvent.setup();
    const calls = mockFetch({
      "/health": () => HEALTH_OK,
      "/cases/caso1": () => makeCase(),
      "POST /analyses/an1/review": () => ({ id: 2 }),
    });
    renderApp("/casos/caso1");
    await screen.findByRole("heading", { name: /HSIL — lesão de alto grau/ });
    await user.keyboard("d");
    const submit = await screen.findByRole("button", { name: "Registrar discordância" });
    expect(submit).toBeDisabled();
    expect(screen.queryByRole("radio", { name: /HSIL/ })).not.toBeInTheDocument();
    await user.keyboard("1");
    expect(screen.getByRole("radio", { name: /NILM/ })).toBeChecked();
    await user.type(screen.getByLabelText("Justificativa (opcional)"), "núcleo regular");
    await user.click(submit);
    await waitFor(() => expect(calls.some((c) => c.init?.method === "POST")).toBe(true));
    const post = calls.find((c) => c.init?.method === "POST")!;
    expect(JSON.parse(String(post.init!.body))).toEqual({
      agrees: false,
      final_class: "NILM",
      justification: "núcleo regular",
    });
  });

  it("navega entre células com as setas", async () => {
    const user = userEvent.setup();
    mockFetch({
      "/health": () => HEALTH_OK,
      "/cases/caso1": () =>
        makeCase([
          makeAnalysis(),
          makeAnalysis({ id: "an2", position: 1, predicted_class: "NILM", priority: "rotina" }),
        ]),
    });
    renderApp("/casos/caso1");
    await screen.findByRole("heading", { name: /HSIL — lesão de alto grau/ });
    await user.keyboard("{ArrowRight}");
    expect(await screen.findByRole("heading", { name: /NILM — negativo para lesão/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Célula 2, sugestão NILM" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("mostra perfil externo por padrão e avisa nos perfis de pesquisa", async () => {
    const user = userEvent.setup();
    mockFetch({ "/health": () => HEALTH_OK, "/models": () => MODELS });
    renderApp("/novo");
    expect(await screen.findByText(/É o perfil indicado para qualquer imagem nova/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Criar caso e analisar" })).toBeDisabled();
    await user.click(screen.getByText("Opções avançadas"));
    await user.click(await screen.findByRole("radio", { name: /Herlev — reprodução de pesquisa/ }));
    expect(screen.getByRole("alert")).toHaveTextContent("Não use para imagens novas");
  });

  it("mostra métricas de referência com intervalo na página do modelo", async () => {
    mockFetch({ "/health": () => HEALTH_OK, "/models": () => MODELS });
    renderApp("/modelo");
    expect(await screen.findByText("73,5% [64,4%; 82,2%]")).toBeInTheDocument();
    expect(screen.getByText(/avaliação em base externa ainda não está disponível/)).toBeInTheDocument();
    expect(screen.getByText(/sem validação clínica/)).toBeInTheDocument();
  });

  it("lista eventos de auditoria e o relatório com avisos", async () => {
    mockFetch({
      "/health": () => HEALTH_OK,
      "/audit": () => ({
        items: [
          {
            id: 1,
            created_at: "2026-11-16T12:00:00Z",
            event_type: "revisao_registrada",
            entity_type: "analise",
            entity_id: "an1",
            summary: "Profissional concorda com a sugestão HSIL; classe final HSIL",
          },
        ],
        total: 1,
        offset: 0,
        limit: 25,
      }),
      "/cases/caso1/report": () => ({
        generated_at: "2026-11-16T13:00:00Z",
        case: makeCase(),
        model_version: "ic-baseline-v1",
        code_version: "teste",
        warnings: ["Protótipo de pesquisa.", "Sem validação clínica.", "Não substitui o laudo."],
      }),
    });
    const audit = renderApp("/auditoria");
    expect(await screen.findByText("Revisão registrada", { selector: "td" })).toBeInTheDocument();
    expect(screen.getByText(/Página 1 de 1/)).toBeInTheDocument();
    audit.unmount();
    renderApp("/casos/caso1/relatorio");
    expect(await screen.findByText("Sem validação clínica.")).toBeInTheDocument();
    expect(screen.getByText("Não revisada")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Imprimir ou salvar em PDF/ })).toBeInTheDocument();
  });
});
