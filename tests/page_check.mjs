// Drives the app's page in a real browser. Run by tests/test_page_in_browser.py,
// which starts the app, passes its address, and reads the JSON this prints.
//
//   node page_check.mjs <path to the playwright module> <job as JSON>
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)(process.argv[2]);
const job = JSON.parse(process.argv[3]);
const out = { errors: [] };

const browser = await chromium.launch();
const page = await browser.newPage({ colorScheme: job.dark ? "dark" : "light",
  viewport: { width: job.width ?? 1280, height: 800 } });
page.on("pageerror", (e) => out.errors.push(String(e)));
let typed = "";
const dialogs = (out.dialogs = []);
page.on("dialog", (d) => { dialogs.push(d.message()); d.type() === "prompt" ? d.accept(typed) : d.accept(); });
const text = (id) => page.locator("#" + id).innerText();
const answered = (part) => page.waitForResponse((r) => r.url().includes(part));

// The contrast of what is actually painted, the way WCAG defines it.
const contrast = (selector) => page.evaluate((selector) => {
  const channel = (v) => ((v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const light = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
  const rgba = (c) => c.match(/[\d.]+/g).map(Number);
  const behind = (el) => {
    for (; el; el = el.parentElement) {
      const c = rgba(getComputedStyle(el).backgroundColor);
      if (c.length === 3 || c[3] > 0) return c;
    }
    return [255, 255, 255];
  };
  return [...document.querySelectorAll(selector)].filter((el) => el.offsetParent && el.innerText?.trim())
    .map((el) => {
      const [a, b] = [light(rgba(getComputedStyle(el).color)), light(behind(el))].sort((x, y) => y - x);
      return { what: el.className + ":" + el.innerText.trim().slice(0, 30), ratio: (a + 0.05) / (b + 0.05) };
    });
}, selector);

// Everything somebody can operate, and whether it has a name a screen reader can say.
const unnamed = () => page.evaluate(() =>
  [...document.querySelectorAll("input,select,textarea,button,audio")].filter((el) => el.offsetParent !== null)
    .filter((el) => !(el.labels?.length || el.getAttribute("aria-label") || el.getAttribute("aria-labelledby")
      || (el.tagName === "BUTTON" && el.innerText.trim())))
    .map((el) => el.outerHTML.slice(0, 120)));

const steps = {
  async setup() {
    out.keyBoxShown = await page.locator("#groq").isVisible();
    out.passHint = await page.locator("#pass").getAttribute("placeholder");
    const save = answered("/api/state");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await save;
    out.afterBlankSave = await text("saved");
    out.lockShown = await page.locator("#lockbtn").isVisible();
  },
  async lock() {
    const done = answered("/api/lock");
    await page.locator("#lockbtn").click();
    await done;
    await page.waitForFunction(() => document.getElementById("saved").textContent.startsWith("locked"));
  },
  async upload() {
    await page.locator("#files").setInputFiles(job.files.map((f) => (
      { name: f.name, mimeType: "text/plain", buffer: Buffer.from(f.body) })));
    await page.locator("#go").click();
    await page.waitForFunction((n) => document.querySelectorAll("#uploads li").length === n, job.files.length);
    await page.waitForFunction(() => /^(Done|Nothing new)/m.test(document.getElementById("log").textContent),
      null, { timeout: 60000 });
    await page.waitForFunction(() => !document.getElementById("go").disabled);
    out.uploads = (await text("uploads")).split("\n");
    out.log = await text("log");
  },
  async library() {
    await page.locator("#tabbtn-home").focus();
    const list = answered("/api/recordings");
    await page.keyboard.press("ArrowRight");
    await list;
    out.tab = await page.evaluate(() => [document.activeElement.id, document.activeElement.ariaSelected]);
    await page.waitForSelector("#librarylist [data-open]");
    out.count = await text("librarycount");
    out.rows = await page.locator("#librarylist button.link").count();
    out.more = await page.locator("#librarymore").isVisible();
    if (out.more) {
      const next = answered("/api/recordings");
      await page.locator("#librarymore").click();
      await next;
      await page.waitForFunction((n) => document.querySelectorAll("#librarylist button.link").length > n, out.rows);
      out.countAfter = await text("librarycount");
    }
    const filtered = answered("name=" + job.filter);
    await page.locator("#libname").fill(job.filter);
    await filtered;
    await page.waitForFunction(() => /^Showing 1 of 1 /.test(document.getElementById("librarycount").textContent));
  },
  async openByKeyboard() {
    await page.locator("#librarylist button.link").first().focus();
    const lines = answered("/api/transcript");
    await page.keyboard.press("Enter");
    await lines;
    await page.waitForSelector("#momentlines button.line");
    out.opened = await text("momenttitle");
    out.dated = await text("momentdate");
    out.focus = await page.evaluate(() => document.activeElement.id);
  },
  async correctDate() {
    await page.locator("#datebtn").click();
    await page.locator("#dateday").fill(job.day);
    const saved = answered("/api/recordings/date");
    await page.getByRole("button", { name: "Save date" }).click();
    await saved;
    await page.waitForFunction((d) => document.getElementById("momentdate").textContent.includes(d), job.day);
    out.redated = await text("momentdate");
  },
  async search() {
    await page.locator("#tabbtn-search").click();
    await page.locator("#searchq").fill(job.phrase);
    const found = answered("/api/search");
    await page.keyboard.press("Enter");
    await found;
    await page.locator("#searchout button.link").first().click();
    await page.waitForSelector("#momentlines button.line.now");
    out.landedOn = await page.locator("#momentlines button.line.now").innerText();
    out.libraryShown = await page.locator("#tab-library").isVisible();
  },
  async followups() {
    await page.locator("#tabbtn-followups").click();
    await page.waitForSelector("#fulist button.link");
    await page.locator("#fulist button.link").first().click();
    await page.waitForSelector("#momentlines button.line");
    out.fromFollowup = await text("momenttitle");
  },
  async forget() {
    typed = "no";
    const asked = page.waitForEvent("dialog");
    await page.locator("#momentforget").click();
    await asked;
    typed = "FORGET";
    const gone = page.waitForResponse((r) => r.url().endsWith("/api/forget"));
    await page.locator("#momentforget").click();
    out.forgotten = (await (await gone).json()).ok;
  },
  async retention() {
    await page.locator("#tabbtn-tools").click();
    await page.locator("#retbtn").click();
    await page.waitForSelector("#retout button");
    out.due = await text("retout");
    typed = "DELETE";
    const swept = answered("/api/retention/run");
    await page.locator("#retout button").click();
    out.swept = (await (await swept).json()).ok;
    await page.waitForFunction(() => /Nothing has expired/.test(document.getElementById("retmsg").textContent));
  },
  async backup() {
    await page.locator("#tabbtn-tools").click();
    await page.locator("#backupbtn").click();
    await page.waitForFunction(() => /^(saved|could not)/.test(document.getElementById("backupout").textContent),
      null, { timeout: 60000 });
    out.backup = await text("backupout");
  },
  async models() {
    await page.locator("#modelsbtn").click();
    await page.waitForSelector("#modelsout input[type=radio]");
    out.models = await text("modelsout");
    await page.locator(`#modelsout input[value="${job.model}"]`).check();
    out.whisper = await page.locator("#whisper").inputValue();
    const saved = answered("/api/models");
    await page.getByRole("button", { name: "Use these" }).click();
    await saved;
    await page.waitForFunction(() => document.getElementById("modelsmsg").textContent);
    out.modelsMsg = await text("modelsmsg");
  },
  async palette() {
    await page.locator("#tabbtn-home").focus();
    await page.keyboard.press("Control+k");
    await page.keyboard.press("ArrowDown");
    out.option = await page.evaluate(() => {
      const el = document.activeElement;
      return [el.id, document.getElementById(el.getAttribute("aria-activedescendant")).ariaSelected];
    });
    await page.keyboard.press("Escape");
    out.returned = await page.evaluate(() => document.activeElement.id);
  },
  async heldWords() {
    await page.locator("#tabbtn-held").click();
    await page.getByRole("button", { name: "Read what was said" }).click();
    await page.waitForSelector("#heldlist .said");
    out.said = await page.locator("#heldlist .said").innerText();
    out.unnamed = await unnamed();
    out.faint = (await contrast("#heldlist .said,#heldlist .badge,#heldlist label,#heldlist button")).filter((c) => c.ratio < 4.5);
    if (job.shots) await page.screenshot({ path: `${job.shots}/${job.dark ? "dark" : "light"}-${job.width}-held-words.png`, fullPage: true });
    // Every word inside the card, and the first of them on the screen, not under the tabs.
    out.cut = await page.evaluate(() => {
      const [said, card] = ["#heldlist .said", "#tab-held .card"].map((q) => document.querySelector(q).getBoundingClientRect());
      const top = document.elementFromPoint(said.left + 5, said.top + 5);
      return { right: said.right > card.right, first: !top?.classList.contains("said"),
               squeezed: said.width < card.width * 0.8 };
    });
    out.focused = await page.evaluate(() => document.activeElement.className);
    const box = page.getByLabel("Read all of it");
    for (const word of ["yes", "AGREED"]) {
      await box.fill(word);
      const answer = answered("/api/quarantine/act");
      await page.getByRole("button", { name: "Release", exact: true }).click();
      out[word] = (await (await answer).json()).ok;
    }
    await page.waitForFunction(() => !document.querySelector("#heldlist .said"));
  },
  async everyTab() {
    out.unnamed = [];
    out.faint = [];
    out.shown = {};
    for (const id of await page.locator("#tabs button").evaluateAll((all) => all.map((b) => b.id))) {
      await page.locator("#" + id).click();
      // Measured once the lists are in. A page of "loading..." passes anything.
      await page.waitForFunction((id) => !/(loading|measuring|checking)\.\.\./.test(
        document.getElementById(id.replace("tabbtn-", "tab-")).innerText), id);
      out.shown[id] = await page.locator("#" + id.replace("tabbtn-", "tab-")).innerText();
      out.unnamed.push(...await unnamed());
      out.faint.push(...(await contrast("button:not(:disabled),.badge,.detail,label,h2,td,th,.meta,small"))
        .filter((c) => c.ratio < 4.5).map((c) => ({ tab: id, ...c })));
      if (job.shots) await page.screenshot({ path: `${job.shots}/${job.dark ? "dark" : "light"}-${id}.png`, fullPage: true });
    }
  },
};

try {
  const ready = answered("/api/state");
  await page.goto(job.url);
  await ready;
  await page.waitForSelector("#checks .check");
  for (const step of job.steps) {
    out.at = step;
    await steps[step]();
  }
} catch (e) {
  out.failed = String(e).slice(0, 600);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out));
