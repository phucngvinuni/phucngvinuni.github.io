/* Every link, picture, script and anchor that points into this site must exist in _site.
   Run: node bin/check-links.mjs   (after "jekyll build") */
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, posix } from "node:path";

const HOME = "https://phucngvinuni.github.io";
/* Project pages that live in their own repositories. */
const ELSEWHERE = ["/TinySense/", "/FISHER/"];
const files = readdirSync("_site", { recursive: true }).filter((f) => f.endsWith(".html") || f.endsWith(".css"));
const problems = [];
const anchors = (file) => new Set([...readFileSync(file, "utf8").matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));

for (const file of files) {
  const text = readFileSync(join("_site", file), "utf8").replace(/<script>[\s\S]*?<\/script>/g, "");
  const found = file.endsWith(".css")
    ? [...text.matchAll(/url\(["']?([^"')]+)/g)].map((m) => m[1])
    : [...text.matchAll(/\b(?:href|src|poster|data-src)="([^"]*)"/g)].map((m) => m[1]);
  for (let link of found) {
    if (link.startsWith(HOME)) link = link.slice(HOME.length) || "/";
    if (/^(https?:|mailto:|data:|tel:)/.test(link) || ELSEWHERE.some((e) => link.startsWith(e))) continue;
    const [path, anchor] = link.replace(/&amp;/g, "&").split("#");
    const clean = decodeURI(path.split("?")[0]);
    let target = clean === "" ? file : clean.startsWith("/") ? clean.slice(1) : posix.normalize(posix.join(dirname(file), clean));
    let real = join("_site", target);
    if (existsSync(real) && statSync(real).isDirectory()) real = join(real, "index.html");
    if (!existsSync(real)) problems.push(`${file}: ${link} does not exist`);
    else if (anchor && real.endsWith(".html") && !anchors(real).has(anchor)) problems.push(`${file}: ${link} has no such anchor`);
  }
}
console.log(`${files.length} files checked.`);
if (problems.length) {
  console.error([...new Set(problems)].join("\n"));
  process.exit(1);
}
