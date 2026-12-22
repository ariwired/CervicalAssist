import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { appendFileSync } from "node:fs";
import { deflateSync } from "node:zlib";

/** CRC-32 usado nos blocos de um PNG. */
function crc32(buffer: Buffer): number {
  let crc = 0xffffffff;
  for (const byte of buffer) {
    crc ^= byte;
    for (let k = 0; k < 8; k++) crc = crc & 1 ? (crc >>> 1) ^ 0xedb88320 : crc >>> 1;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** Bloco de um arquivo PNG. */
function chunk(type: string, data: Buffer): Buffer {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

/** PNG sintético de uma célula, definido pela semente. */
function png(seed: number, size = 96): Buffer {
  const raw = Buffer.alloc(size * (size * 3 + 1));
  let state = seed * 2654435761 + 1;
  for (let y = 0; y < size; y++) {
    raw[y * (size * 3 + 1)] = 0;
    for (let x = 0; x < size * 3; x++) {
      state = (state * 1664525 + 1013904223) >>> 0;
      const centered = Math.hypot(Math.floor(x / 3) - size / 2, y - size / 2) < size / 4;
      raw[y * (size * 3 + 1) + 1 + x] = centered ? 60 + (state >>> 27) : 190 + (state >>> 27);
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0);
  header.writeUInt32BE(size, 4);
  header.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** Falha se o axe encontrar violação séria ou crítica na tela. */
async function expectAccessible(page: Page) {
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .analyze();
  const serious = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  if (process.env.AXE_REPORT) {
    const record = {
      url: new URL(page.url()).pathname,
      theme: await page.evaluate(() => document.documentElement.dataset.theme ?? "light"),
      width: page.viewportSize()?.width ?? 0,
      serious_or_critical: serious.reduce((n, v) => n + v.nodes.length, 0),
      minor_or_moderate: results.violations
        .filter((v) => v.impact === "minor" || v.impact === "moderate")
        .reduce((n, v) => n + v.nodes.length, 0),
    };
    appendFileSync(process.env.AXE_REPORT, `${JSON.stringify(record)}\n`);
  }
  expect(
    serious.map(
      (v) => `${v.id}: ${v.nodes.map((n) => `${n.target.join(" ")} ${n.failureSummary}`).join(" | ")}`,
    ),
  ).toEqual([]);
}

/** Falha se a tela exigir rolagem horizontal. */
async function expectNoHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
}

test("fluxo completo de um caso, com acessibilidade em cada tela", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Fila de trabalho" })).toBeVisible();
  await expect(page.getByRole("table").or(page.getByText("Nenhum caso na fila."))).toBeVisible();
  await expectAccessible(page);

  await page.getByRole("link", { name: "Novo caso" }).first().click();
  await expect(page.getByRole("heading", { name: "Novo caso" })).toBeVisible();
  await page.getByLabel("Selecionar imagens das células").setInputFiles([
    { name: "celula_1.png", mimeType: "image/png", buffer: png(1) },
    { name: "celula_2.png", mimeType: "image/png", buffer: png(2) },
    { name: "celula_3.png", mimeType: "image/png", buffer: png(3) },
    { name: "pequena.png", mimeType: "image/png", buffer: png(4, 16) },
    { name: "notas.txt", mimeType: "text/plain", buffer: Buffer.from("texto") },
  ]);
  await expect(page.getByText("3 imagem(ns) válida(s), 2 rejeitada(s).")).toBeVisible();
  await expect(page.getByText("Rejeitada: Imagem muito pequena (16×16 px).")).toBeVisible();
  await expectAccessible(page);
  await page.getByRole("button", { name: "Criar caso e analisar" }).click();

  await expect(page.getByRole("heading", { name: /^Caso / })).toBeVisible();
  await expect(page.getByText("Sugestão do sistema")).toBeVisible({ timeout: 90_000 });
  await expect(page.getByText(/3 célula\(s\)/)).toBeVisible();
  await expect(page.getByRole("button", { name: /^Célula \d, sugestão/ })).toHaveCount(3, {
    timeout: 90_000,
  });
  await expect(page.getByText(/não demonstra que o modelo usou/)).toBeVisible();
  await expectAccessible(page);
  await expectNoHorizontalScroll(page);

  await page.getByRole("button", { name: "Aumentar zoom" }).click();
  await expect(page.getByText("150%")).toBeVisible();
  await page.getByRole("button", { name: "Restaurar" }).click();
  await expect(page.getByText("100%", { exact: true })).toBeVisible();
  await page.getByLabel("Opacidade do mapa").fill("80");
  await expect(page.getByText("80%", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Como o ensemble decidiu" }).click();
  await expect(page.getByRole("table", { name: /Contribuição de cada entrada/ })).toBeVisible();
  await expect(page.getByText(/foi a entrada que mais/)).toBeVisible();
  await page.getByRole("button", { name: "Detalhes técnicos" }).click();
  await expect(page.getByText("Versão do modelo")).toBeVisible();
  await expectAccessible(page);

  const suggestion = await page.locator("#titulo-sugestao").innerText();
  await page.locator("body").press("a");
  await expect(page.getByText("Revisão registrada.")).toBeVisible();
  await expect(page.getByText(/Última revisão em .* concorda/)).toBeVisible();
  await expect(page.locator("#titulo-sugestao")).toHaveText(suggestion);

  await page.locator("body").press("ArrowRight");
  await page.locator("body").press("d");
  const options = page.getByRole("radio");
  await expect(options).toHaveCount(2);
  await options.first().check({ force: true });
  await page.getByLabel("Justificativa (opcional)").fill("Revisão de teste");
  await page.getByRole("button", { name: "Registrar discordância" }).click();
  await expect(page.getByText(/Última revisão em .* discorda/)).toBeVisible();
  await expect(page.getByText(/2 de 3 revisada/)).toBeVisible();

  await page.getByRole("link", { name: "Relatório do caso" }).click();
  await expect(page.getByRole("heading", { name: /Relatório do caso/ })).toBeVisible();
  await expect(page.getByText("Sem validação clínica.", { exact: true })).toBeVisible();
  await expect(page.getByText("Revisão de teste")).toBeVisible();
  await expect(page.getByText("Não revisada")).toHaveCount(1);
  await expectAccessible(page);
  await page.emulateMedia({ media: "print" });
  await expect(page.getByRole("button", { name: /Imprimir/ })).toBeHidden();
  await page.emulateMedia({ media: "screen" });

  await page.getByRole("link", { name: "Fila de trabalho" }).click();
  await expect(page.getByRole("table")).toBeVisible();
  await expect(
    page
      .getByRole("table")
      .getByText(/Em revisão/)
      .first(),
  ).toBeVisible();
  await expectAccessible(page);
  await expectNoHorizontalScroll(page);

  await page.getByRole("link", { name: "Sobre o modelo" }).click();
  await expect(page.getByRole("heading", { name: "Sobre o modelo" })).toBeVisible();
  await expect(page.getByText("Quando desconfiar da sugestão")).toBeVisible();
  await expectAccessible(page);

  await page.getByRole("link", { name: "Auditoria" }).click();
  await expect(page.getByRole("cell", { name: "Relatório gerado" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "Revisão registrada" })).toHaveCount(2);
  await page.getByLabel("Tipo de evento").selectOption("caso_criado");
  await expect(page.getByRole("cell", { name: "Caso criado" }).first()).toBeVisible();
  await expectAccessible(page);
});

test("modo escuro e largura de 1024 px continuam acessíveis e sem rolagem horizontal", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.goto("/");
  await page.getByRole("button", { name: "Modo escuro" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expectAccessible(page);
  await expectNoHorizontalScroll(page);
  for (const name of ["Novo caso", "Sobre o modelo", "Auditoria"]) {
    await page.getByRole("link", { name }).first().click();
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expectAccessible(page);
    await expectNoHorizontalScroll(page);
  }
});

test("navegação por teclado alcança o conteúdo e os controles principais", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Ir para o conteúdo" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Fila de trabalho" })).toBeFocused();
  const outline = await page.evaluate(() => getComputedStyle(document.activeElement!).outlineStyle);
  expect(outline).not.toBe("none");
});
