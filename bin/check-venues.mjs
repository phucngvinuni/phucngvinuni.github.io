/* Keeps the venue of an unpublished paper off the site.
   A paper counts as unpublished when its abbr or note in papers.bib says preprint, review or revision.
   For those papers, no publisher or journal may appear in papers.bib, on the built pages or in the CV.
   Run: node bin/check-venues.mjs   (after "jekyll build", so that _site exists) */
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

const VENUE =
  /\b(IEEE|ACM|Elsevier|Springer|Wiley|MDPI|Transactions|Trans\.|Journal of|J\. |Proceedings|Conference|Symposium|Workshop|Letters|Magazine)\b/;
/* Published work that an unpublished paper may mention. */
const ALLOWED = ["IEEE PerCom 2026"];

const flat = (s) => s.replace(/[{}]/g, "").replace(/\s+/g, " ").trim();
const field = (entry, name) => flat(entry.match(new RegExp(`^\\s*${name}\\s*=\\s*\\{(.*)\\},?\\s*$`, "m"))?.[1] ?? "");
const papers = readFileSync("_bibliography/papers.bib", "utf8")
  .split(/^@/m)
  .slice(1)
  .map((entry) => ({
    entry,
    title: field(entry, "title"),
    open: /preprint|review|revision|submitted/i.test(field(entry, "abbr") + " " + field(entry, "note")) && !/accepted/i.test(field(entry, "note")),
  }));
const open = papers.filter((p) => p.open);
const problems = [];
const check = (text, place, paper) => {
  const rest = ALLOWED.reduce((t, a) => t.replaceAll(a, ""), text);
  const hit = rest.match(VENUE);
  if (hit) problems.push(`${place}: "${hit[0]}" next to "${paper.title.slice(0, 40)}"`);
};

for (const paper of open) {
  for (const name of ["journal", "booktitle", "publisher", "series"])
    if (field(paper.entry, name)) problems.push(`papers.bib: ${name} is set for "${paper.title.slice(0, 40)}"`);
  check(field(paper.entry, "note") + " " + field(paper.entry, "abbr"), "papers.bib", paper);
}

/* The words that follow a title, up to the next title. The one-page summary uses the short names. */
function around(text, place, short = false) {
  const plain = flat(
    text
      .replace(/<script[\s\S]*?<\/script>/g, " ")
      .replace(/<[^>]+>/g, " ")
      .replace(/&#39;|&rsquo;/g, "'")
  );
  const start = (p) => (short ? p.title.split(":")[0] : p.title.slice(0, 34));
  for (const paper of open) {
    for (let at = plain.indexOf(start(paper)); at >= 0; at = plain.indexOf(start(paper), at + 1)) {
      const next = papers
        .filter((p) => p !== paper)
        .map((p) => plain.indexOf(start(p), at))
        .filter((i) => i > at);
      check(plain.slice(at + (short ? 0 : paper.title.length), Math.min(at + 700, ...next)), place, paper);
    }
  }
}
const pages = existsSync("_site")
  ? readdirSync("_site", { recursive: true }).filter((f) => /^(publications|index|cv|research|summary)\b.*\.html$/.test(f))
  : [];
for (const page of pages) around(readFileSync(join("_site", page), "utf8"), page, page.startsWith("summary"));
for (const file of readdirSync("assets/pdf").filter((f) => /cv|one_page/i.test(f))) {
  const short = file.includes("one_page");
  try {
    around(execFileSync("pdftotext", [short ? "-raw" : "-layout", join("assets/pdf", file), "-"], { encoding: "utf8" }), file, short);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    console.log(`Skipped ${file}: pdftotext is not installed.`);
  }
}

console.log(`${open.length} unpublished papers, ${pages.length} pages checked.`);
if (problems.length) {
  console.error([...new Set(problems)].join("\n"));
  process.exit(1);
}
