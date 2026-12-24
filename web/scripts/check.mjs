// Walks the built page in the installed Chrome: node scripts/check.mjs [folder for screenshots]
// It serves dist/ with the headers from vercel.json, so the content security policy is tested too.
import assert from "node:assert/strict";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";
import { preview } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const shots = process.argv[2];
if (shots) mkdirSync(shots, { recursive: true });

const everywhere = JSON.parse(readFileSync(join(root, "vercel.json"), "utf8")).headers[0].headers;
const server = await preview({ root, preview: { port: 4517, strictPort: true, headers: Object.fromEntries(everywhere.map((h) => [h.key, h.value])) } });
const home = server.resolvedUrls.local[0];
const browser = await chromium.launch({ channel: "chrome" });

const CASES = ["S1-FAKE002592", "S1-FAKE002657", "S1-FAKE002560", "S1-FAKE002763", "S1-FAKE002468", "S1-FAKE002446"];
const STEPS = ["ask", "decide", "search", "rank", "score"];
const SIZES = [[1440, 900], [768, 1024], [390, 844]];

async function page(width, height, options = {}) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1, hasTouch: width < 500, ...options });
  const p = await context.newPage();
  p.problems = [];
  p.on("console", (m) => ["error", "warning"].includes(m.type()) && p.problems.push(m.text()));
  p.on("pageerror", (e) => p.problems.push(String(e)));
  return p;
}
const ready = (p) => p.locator(".walk").waitFor();
const at = (id, step) => `${home}?business=${id}${step === "ask" ? "" : `&step=${step}`}`;
const settle = (p) => p.waitForTimeout(320);

const tests = {
  async "every step of the six cases fits every width, with a clean console"() {
    for (const [width, height] of SIZES) {
      const p = await page(width, height);
      for (const id of CASES) {
        for (const step of STEPS) {
          await p.goto(at(id, step));
          await ready(p);
          await p.evaluate(() => document.fonts.ready.then(() => {}));
          await settle(p);
          const wide = await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
          assert.equal(wide, 0, `${id} ${step} scrolls sideways at ${width}`);
          const small = await p.evaluate(() =>
            [...document.querySelectorAll("body *")].filter((e) => e.childNodes.length && [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()) && parseFloat(getComputedStyle(e).fontSize) < 14).map((e) => e.textContent.slice(0, 30)));
          assert.deepEqual(small, [], `text under 14 px at ${width}`);
          if (shots && (id === CASES[0] || width !== 768)) await p.screenshot({ path: join(shots, `${width}-${id.slice(-4)}-${step}.png`), fullPage: true });
        }
      }
      assert.deepEqual(p.problems, []);
      await p.context().close();
    }
  },

  async "nothing overflows from 320 px, a desktop at 400% zoom, to 1920 px"() {
    for (const [width, height] of [[320, 640], [600, 900], [1001, 700], [1280, 720], [1920, 1080]]) {
      const p = await page(width, height);
      for (const step of STEPS) {
        await p.goto(at(CASES[0], step));
        await ready(p);
        await settle(p);
        const over = await p.evaluate(() => {
          const edge = document.documentElement.clientWidth + 1;
          return [...document.querySelectorAll("h1, h2, p, a, button, td, th, .listing, canvas")].filter((e) => !e.closest(".hidden") && e.getBoundingClientRect().right > edge + 6).map((e) => e.textContent.slice(0, 30));
        });
        assert.deepEqual(over, [], `${step} at ${width}`);
        if (shots && step === "ask" && [1001, 1280, 1920].includes(width)) await p.screenshot({ path: join(shots, `${width}-first-screen.png`) });
      }
      await p.context().close();
    }
  },

  async "nothing jumps while the page loads"() {
    for (const [width, height] of [[1440, 900], [390, 844]]) {
      const p = await page(width, height);
      await p.addInitScript(() => {
        window.jumps = 0;
        new PerformanceObserver((l) => l.getEntries().forEach((e) => (window.jumps += e.value))).observe({ type: "layout-shift", buffered: true });
      });
      await p.goto(home);
      await ready(p);
      await settle(p);
      const jumps = await p.evaluate(() => window.jumps);
      assert.ok(jumps < 0.05, `layout shift ${jumps.toFixed(3)} at ${width}`);
    }
  },

  async "every letter is set in Anek, Hindi ones too"() {
    const p = await page(1440, 900);
    const cdp = await p.context().newCDPSession(p);
    await cdp.send("DOM.enable");
    await cdp.send("CSS.enable");
    const seen = new Set();
    for (const step of ["ask", "score"]) {
      await p.goto(at("S1-FAKE002657", step));
      await ready(p);
      await p.evaluate(() => document.fonts.ready.then(() => {}));
      const { root: doc } = await cdp.send("DOM.getDocument", { depth: -1 });
      const { nodeIds } = await cdp.send("DOM.querySelectorAll", { nodeId: doc.nodeId, selector: "p, a, span, strong, th, td, h1, h2, h3, li, button" });
      for (const nodeId of nodeIds) for (const f of (await cdp.send("CSS.getPlatformFontsForNode", { nodeId })).fonts) seen.add(f.familyName);
    }
    assert.ok(seen.size >= 2 && [...seen].every((f) => f.startsWith("Anek")), [...seen].join(", "));
  },

  async "the first screen holds the question, the listings and the button"() {
    const wide = await page(1440, 900);
    await wide.goto(home);
    await ready(wide);
    const button = await wide.getByRole("button", { name: "Compare with the pipeline" }).boundingBox();
    assert.ok(button.y + button.height <= 900, `the button ends at ${button.y + button.height}`);
    const phone = await page(390, 844);
    await phone.goto(home);
    await ready(phone);
    const first = await phone.locator("[data-row]").first().boundingBox();
    assert.ok(first.y + first.height <= 844, `the first listing ends at ${first.y + first.height}`);
    if (shots) {
      await wide.screenshot({ path: join(shots, "1440-first-screen.png") });
      await phone.screenshot({ path: join(shots, "390-first-screen.png") });
    }
  },

  async "the whole path works from the keyboard, with a visible focus"() {
    const p = await page(1440, 900);
    await p.goto(home);
    await ready(p);
    const press = async (key, times = 1) => { for (let i = 0; i < times; i++) await p.keyboard.press(key); };
    const focused = () => p.evaluate(() => document.activeElement.textContent.trim().replace(/\s+/g, " ") || document.activeElement.type);
    const until = async (name) => {
      for (let i = 0; i < 60; i++) {
        await press("Tab");
        const outline = await p.evaluate(() => getComputedStyle(document.activeElement).outlineStyle);
        if (await p.evaluate(() => document.activeElement !== document.body)) assert.equal(outline, "solid", `no focus ring on "${await focused()}"`);
        if ((await focused()).startsWith(name)) return;
      }
      assert.fail(`Tab never reached "${name}"`);
    };
    await until("Try another business");
    await until("checkbox");
    await press("Space");
    await until("Compare with the pipeline");
    await press("Enter");
    await p.getByRole("heading", { name: "The pipeline takes three of them." }).waitFor();
    assert.equal(await focused(), "The pipeline takes three of them.");
    await until("See how it got there");
    await press("Enter");
    await p.getByRole("heading", { name: /The search finds 55/ }).waitFor();
    await until("Show 47 more");
    await press("Enter");
    await p.locator(".rows > li").nth(54).waitFor();
    await settle(p);
    await until("Next: Rank");
    await press("Enter");
    await p.getByRole("heading", { name: /The ranker keeps 25 and drops 30/ }).waitFor();
    await until("Next: Score");
    await press("Enter");
    await p.getByRole("heading", { name: /Each of the 25 pairs/ }).waitFor();
    assert.equal(await p.locator('[aria-expanded="true"]').count(), 1);
    await until("Jearla Menuiserie SARL");
    await press("Enter");
    assert.match(await p.locator('[aria-expanded="true"]').innerText(), /over 99%/);
    await until("Next: Decide");
    await press("Enter");
    await p.getByRole("heading", { name: "The pipeline takes three of them." }).waitFor();
    await until("Try another business");
    await press("Enter");
    await p.getByRole("dialog").waitFor();
    await press("Escape");
    await p.getByRole("dialog").waitFor({ state: "detached" });
    assert.equal(await focused(), "Try another business");
    assert.deepEqual(p.problems, []);
  },

  async "the bar with the business never covers the focus, forwards or backwards"() {
    for (const [width, height] of [[390, 844], [768, 1024], [320, 640]]) {
      const p = await page(width, height);
      for (const step of STEPS) {
        await p.goto(at(CASES[0], step));
        await ready(p);
        await settle(p);
        for (const key of ["Tab", "Shift+Tab"]) {
          const stops = [];
          for (let i = 0; i < 80; i++) {
            await p.keyboard.press(key);
            const stop = await p.evaluate(() => {
              const el = document.activeElement;
              if (el === document.body) return null;
              const [ring, bar, box] = [5, document.querySelector(".slip-record").getBoundingClientRect(), el.getBoundingClientRect()];
              return { name: el.textContent.trim().replace(/\s+/g, " ").slice(0, 40) || el.type, under: Math.round(Math.min(bar.bottom, box.bottom) - Math.max(bar.top, box.top - ring)) };
            });
            if (!stop) break;
            stops.push(stop);
          }
          assert.ok(stops.length > 8, `${key} found only ${stops.length} stops`);
          assert.deepEqual(stops.filter((s) => s.under > 0), [], `${key} in ${step} at ${width}`);
        }
      }
      await p.context().close();
    }
  },

  async "a guess, a reload and the back button"() {
    const p = await page(1440, 900);
    await p.goto(home);
    await ready(p);
    assert.equal(await p.getByText(/taken|chosen/).count(), 0);
    await p.getByRole("checkbox", { name: /^SARL MOUDRAI/ }).check();
    await p.getByRole("checkbox", { name: /^Jearla Menuiserie SARL/ }).check();
    await p.getByRole("button", { name: "Compare with the pipeline" }).click();
    const total = p.locator(".votes tfoot");
    await total.waitFor();
    assert.match((await total.innerText()).replace(/\s+/g, " "), /0\.45 1\.00/);
    await p.reload();
    await total.waitFor();
    assert.match((await total.innerText()).replace(/\s+/g, " "), /0\.45 1\.00/);
    await p.goBack();
    await p.getByRole("button", { name: "Compare with the pipeline" }).waitFor();
    assert.equal(await p.getByRole("checkbox", { checked: true }).count(), 2);
    await p.getByRole("checkbox", { name: "None of these" }).check();
    assert.equal(await p.getByRole("checkbox", { checked: true }).count(), 1);
  },

  async "another business by case, by search and by rival"() {
    const p = await page(390, 844);
    await p.goto(home);
    await ready(p);
    await p.getByRole("button", { name: "Try another business" }).click();
    if (shots) await p.screenshot({ path: join(shots, "390-picker.png") });
    await p.getByRole("searchbox").fill("zzzz");
    await p.getByText(/No business matches/).waitFor();
    await p.getByRole("searchbox").fill("US");
    await p.getByText("200 found. The first 30 are listed.").waitFor();
    assert.ok((await p.locator(".picker-list span").allInnerTexts()).every((line) => line.endsWith(", US")));
    if (shots) await p.screenshot({ path: join(shots, "390-picker-us.png") });
    await p.getByRole("searchbox").fill("Nendpolt Foods LLP, India");
    await p.getByRole("button", { name: /^Nendpolt Foods/ }).click();
    await p.getByText("Made-up business S1-FAKE002657").waitFor();
    assert.match(p.url(), /business=S1-FAKE002657$/);
    await p.goto(at("S1-FAKE002763", "decide"));
    await p.getByRole("link", { name: "Mestais Fromagerie SARL at 151 Rue Londfleark" }).first().click();
    await p.getByText("Made-up business S1-FAKE002460").waitFor();
    assert.match(p.url(), /step=decide/);
    assert.deepEqual(p.problems, []);
  },

  async "an unknown business opens the default one"() {
    const p = await page(1440, 900);
    await p.goto(`${home}?business=S1-FAKE999999&step=rank`);
    await p.getByText("Made-up business S1-FAKE002592").waitFor();
    assert.equal(p.url(), home);
  },

  async "a run that does not load says so and can be tried again"() {
    const p = await page(390, 844);
    await p.route("**/trace/france.json", (r) => r.abort());
    await p.goto(home);
    await p.getByRole("heading", { name: "The saved run did not load." }).waitFor();
    if (shots) await p.screenshot({ path: join(shots, "390-did-not-load.png") });
    await p.unroute("**/trace/france.json");
    await p.getByRole("button", { name: "Try again" }).click();
    await ready(p);
  },

  async "pointing at a line names its listing, and pointing at a row finds its line"() {
    const p = await page(1440, 900);
    await p.goto(home);
    await ready(p);
    const box = await p.locator("canvas").boundingBox();
    await p.mouse.move(box.x + 110, box.y + 110);
    const name = (await p.locator(".tip").innerText()).split("\n")[0];
    // That point is in the second of six columns, so the name lies between two guide words.
    const [, from, to] = (await p.locator(".guide-words span").allInnerTexts()).map((w) => w.toLowerCase());
    assert.ok(name.toLowerCase() >= from && name.toLowerCase().slice(0, 3) <= to, `${name} is not between ${from} and ${to}`);
    if (shots) await p.screenshot({ path: join(shots, "1440-pointing-at-a-line.png") });
    const before = await p.locator("canvas").screenshot();
    await p.locator("[data-row]").nth(2).hover();
    await settle(p);
    assert.notDeepEqual(await p.locator("canvas").screenshot(), before);
  },

  async "rows move only when motion is allowed"() {
    for (const [reducedMotion, expected] of [["no-preference", true], ["reduce", false]]) {
      const p = await page(1440, 900, { reducedMotion });
      await p.goto(at(CASES[0], "search"));
      await ready(p);
      const moving = await p.evaluate(async () => {
        [...document.querySelectorAll("button")].find((b) => b.textContent === "Next: Rank").click();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return document.getAnimations().length > 0;
      });
      assert.equal(moving, expected, reducedMotion);
      await p.context().close();
    }
  },

  async "without JavaScript the page still says what it is and how it scored"() {
    const p = await page(390, 844, { javaScriptEnabled: false });
    await p.goto(home);
    const text = await p.locator("body").innerText();
    for (const part of ["Every business here is made up.", "needs JavaScript", "0.981 on the public leaderboard, up from 0.930"]) assert.ok(text.includes(part), part);
  },
};

let failed = 0;
for (const [name, run] of Object.entries(tests)) {
  try {
    await run();
    console.log(`ok   ${name}`);
  } catch (e) {
    failed++;
    console.log(`FAIL ${name}\n     ${String(e.message).split("\n").slice(0, 6).join("\n     ")}`);
  }
}
await browser.close();
await server.close();
process.exit(failed ? 1 : 0);
