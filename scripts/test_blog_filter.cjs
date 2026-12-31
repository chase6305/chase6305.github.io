#!/usr/bin/env node
// Pure filter tests plus exact production/draft inventory checks. No browser needed.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {normalize, readState, selectArticles, selectRows, unpackArticles} = require("../assets/js/blog-filter.js");
const root = path.resolve(__dirname, "..");
const publicDir = path.resolve(process.argv[2] || path.join(root, "public"));
const drafts = process.argv.includes("--include-drafts");
const text = fs.readFileSync(path.join(publicDir, "posts/index.html"), "utf8");
const match = text.match(/<script\b[^>]*\bid=(?:"blog-filter-data"|'blog-filter-data'|blog-filter-data)[^>]*>([\s\S]*?)<\/script>/);
assert(match, "Missing filter inventory");
const packed = JSON.parse(match[1]);
const articles = unpackArticles(packed);
const catalog = [{name: "C++", url: "/project/tags/c++/"}, {name: "机器人", url: "/project/tags/机器人/"}];
const rows = ids => unpackArticles({tags: catalog, articles: ids.map(tags => ({tags}))});
assert.deepEqual(rows([[1,0],[0],[]]).map(a=>a.tags), [[catalog[1],catalog[0]], [catalog[0]], []]);
for (const ids of [null, "0", [false], [-1], [2], ["0"], [1.5]]) {
  assert.throws(() => rows([ids]), TypeError);
}
for (const tags of [null, [...catalog,...catalog], [{name:"C",url:"//other/"}], [null], [{}]]) {
  assert.throws(() => unpackArticles({tags,articles:[]}), TypeError);
}
assert.deepEqual(new Set(articles.flatMap(a => a.tags.map(t => t.url))), new Set(packed.tags.map(t=>t.url)));
const review = JSON.parse(fs.readFileSync(path.join(root, "docs/blog-editorial-review.json"))).posts;
const visible = review.filter(post => drafts || !post.draft);
const route = p => "/" + p.replace(/^content\//, "").replace(/\/index\.md$|\.md$/, "").toLowerCase() + "/";
assert.equal(articles.length, visible.length);
assert.deepEqual(new Set(articles.map(a => a.url)), new Set(visible.map(a => route(a.path))));
assert.equal(articles.filter(a => a.draft).length, visible.filter(post => post.draft).length);
for (const post of visible) {
  const row = articles.find(a => a.url === route(post.path));
  assert.equal(row.summary, post.summary, "Escaped or altered summary: " + post.path);
}
assert(Buffer.byteLength(match[1]) < 100_000, "Metadata payload unexpectedly large");
const topicRecords = JSON.parse(fs.readFileSync(path.join(root, "data/blog_topics.json")));
const topics = new Set(topicRecords.map(t => t.id));
const defaults = {q: "", topic: "", material: "", sort: "newest"};
const experiments = JSON.parse(fs.readFileSync(path.join(root, "data/blog_experiments.json")))
  .flatMap(group => group.items);
const withLabs = [];
for (const article of articles) {
  const labs = experiments.filter(item => route("content/" + item.post) === article.url);
  if (labs.length) withLabs.push(article);
  const destination = labs.length > 1 ? article.url + "#article-experiments"
    : labs.length ? labs[0].standalone || article.url + "#try-" + labs[0].id : "";
  assert.equal(article.lab, destination, "Missing or wrong experiment link: " + article.url);
  assert.deepEqual(article.labs || [], labs.map(item => ({
    label: item.label, question: item.question, jump: item.standalone || "#try-" + item.id
  })));
  for (const lab of article.labs || []) {
    for (const q of [lab.label, lab.question, lab.label + " " + lab.question]) {
      const found = selectRows(articles, {...defaults, q}).find(row => row.article === article);
      assert.deepEqual(found?.labs, [lab], "Missing or ambiguous experiment: " + q);
    }
  }
  assert(article.caseTitle?.trim(), "Missing example question: " + article.url);
  assert.deepEqual([...new Set(article.files)], article.files);
  for (const name of article.files) {
    const rows = selectRows(articles, {...defaults, q: name.toUpperCase()});
    assert(rows.some(row => row.article === article && row.files.includes(name)), name);
  }
  const matches = selectArticles(articles, {...defaults, q: article.caseTitle});
  assert(matches.includes(article), "Cannot find article by example: " + article.url);
}
assert(withLabs.length);
assert.deepEqual(new Set(selectArticles(articles,readState("?material=lab",topics))), new Set(withLabs));
const allLabs = selectRows(articles, {...defaults, material:"lab"});
assert.equal(allLabs.flatMap(row => row.labs).length, withLabs.flatMap(row => row.labs).length);
const camera = selectRows(articles, {...defaults, q:"Ｌｅｎｔｏ 半个像素 checks.py", material:"python"});
assert.equal(camera.length, 1);
assert.deepEqual(camera[0].files, ["lento_checks.py"]);
assert.equal(camera[0].labs[0].jump, "#try-camera");
assert.equal(selectRows(articles, {...defaults, q:"Ｌｅｎｔｏ 半个像素 checks.py", material:"cpp"}).length, 0);
assert.equal(normalize(" ＰｙＴｈｏｎ "), "python");
assert.deepEqual(readState("?topic=unknown&sort=bad&material=bad&q=%20Python%20", topics),
                 {...defaults, q:"Python"});
const formats = {files: /.+/, zip: /\.zip$/, code: /\.(?:cpp|py)$/, python: /\.py$/, cpp: /\.cpp$/,
  data: /\.(?:json|csv|yaml|ui|urdf)$/, text: /\.txt$/};
for (const [material, match] of Object.entries(formats)) {
  const state = readState("?material=" + material, topics);
  assert.deepEqual(state, {...defaults, material});
  const wanted = articles.filter(a => a.files.some(name => match.test(name)));
  assert(wanted.length, material);
  if (material !== "files") assert(wanted.length < articles.length, material);
  assert.deepEqual(new Set(selectArticles(articles, state)), new Set(wanted));
  for (const row of selectRows(articles, state)) {
    assert.deepEqual(row.files, row.article.files.filter(name => match.test(name)));
  }
}
const mixed = [{title: "sample", tags: [], files: ["probe.py", "report.csv", "backup.py"]}];
const twin = [{...mixed[0], labs: [
  {label:"North", question:"What moved?", jump:"#try-north"},
  {label:"South", question:"Why stop?", jump:"#try-south"}
]}];
assert.deepEqual(selectRows(twin, {...defaults, q:"north stop"}), []);
assert.deepEqual(selectRows(twin, {...defaults, q:"north probe .csv"}), []);
assert.deepEqual(selectRows(twin, {...defaults, q:"north probe", material:"data"}), []);
assert.deepEqual(selectRows(twin, {...defaults, q:"sample north", material:"data"})[0].files, ["report.csv"]);
assert.deepEqual(selectRows(twin, {...defaults, q:"north probe .py"})[0].labs, [twin[0].labs[0]]);
assert.deepEqual(selectRows(twin, {...defaults, q:"probe", material:"lab"})[0].labs, twin[0].labs);
assert.deepEqual(selectRows(mixed, {...defaults, q: "probe .csv"}), []);
assert.deepEqual(selectRows(mixed, {...defaults, q: "probe", material: "data"}), []);
assert.deepEqual(selectRows(mixed, {...defaults, q: "sample ＰＲＯＢＥ .py"})[0].files, ["probe.py"]);
assert.deepEqual(selectRows(mixed, {...defaults, q: "sample"})[0].files, []);
assert.deepEqual(selectRows(mixed, {...defaults, material: "python"})[0].files, ["probe.py","backup.py"]);
const packages = selectArticles(articles, {...defaults, q:"OpenGL", material:"zip"});
assert(packages.some(article => article.url === "/posts/opengl/"));
assert(!selectArticles(articles, {...defaults, q:"OpenGL", material:"data"})
  .some(article => article.url === "/posts/opengl/"));
assert.equal(readState("?q=" + "x".repeat(200), topics).q.length, 120);
assert.equal(readState("?topic=cpp&sort=shortest", topics).sort, "shortest");
for (const topic of topicRecords) {
  const selected = selectArticles(articles, {...defaults, topic: topic.id});
  const expected = topic.posts.map(p => route("content/" + p))
    .filter(url => visible.some(p => route(p.path) === url));
  assert.deepEqual(new Set(selected.map(a => a.url)), new Set(expected), topic.id);
}
for (const q of ["Python", "ｐｙｔｈｏｎ", "C++", "A*", "Jacobian", "零位"]) {
  assert(selectArticles(articles, {...defaults, q}).length > 0, q);
}
assert.equal(selectArticles(articles, {...defaults, q: "zzxxyy987notfound"}).length, 0);
const fixture = [
  {url: "/one/", title: "Python Qt", summary: "界面", tags: [], topic: "gui", date: "2025-01-01", minutes: 3},
  {url: "/two/", title: "C++", summary: "build", caseTitle: "怎样比较 A & B？", tags: [{name: "Qt"}], topic: "cpp", date: "2024-01-01", minutes: 7}
];
assert.deepEqual(selectArticles(fixture, {...defaults, q: "Python Qt"}).map(a => a.url), ["/one/"]);
assert.deepEqual(selectArticles(fixture, {...defaults, q: "qt 比较 ＆"}).map(a => a.url), ["/two/"]);
assert.equal(selectArticles(fixture, {...defaults, q: "undefined"}).length, 0);
assert.deepEqual(selectArticles(fixture, {...defaults, q: "Qt", topic: "cpp"}).map(a => a.url), ["/two/"]);
assert.equal(selectArticles(fixture, {...defaults, q: ".*"}).length, 0, "Query must not be a regex");
for (const sort of ["newest", "oldest", "shortest"]) {
  const selected = selectArticles(articles, {...defaults, sort});
  for (let i = 1; i < selected.length; i++) {
    const a = selected[i - 1], b = selected[i];
    if (sort === "shortest") assert(a.minutes <= b.minutes);
    else assert(sort === "newest" ? a.date >= b.date : a.date <= b.date);
  }
}
assert.deepEqual(packed, JSON.parse(match[1]), "Decoding must leave the tag catalog unchanged");
assert.deepEqual(articles, unpackArticles(packed), "Filtering must not mutate source order");
console.log(JSON.stringify({articles: articles.length, drafts: articles.filter(a => a.draft).length,
  experiments: allLabs.flatMap(row => row.labs).length,
  fileReferences: articles.reduce((sum,a)=>sum+a.files.length,0),
  topics: topics.size, metadata_bytes: Buffer.byteLength(match[1]),
  tests: "case questions, normalization, literal/AND matching, sorting, immutability, URL state, exact coverage passed"}, null, 2));
