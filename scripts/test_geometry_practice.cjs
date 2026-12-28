#!/usr/bin/env node
// Fast CI check of the published file. The CDP suite tests actual offline use.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {Script} = require('node:vm');
const root = process.argv[2] || 'public';
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
const hub = read('experiments/index.html');
const file = read('downloads/geometry-practice.html');
const link = [...hub.matchAll(/<a\b[^>]*>/gi)].map(m=>m[0]).filter(a=>
  /\sdownload=["']?geometry-practice\.html["']?(?:\s|>)/.test(a));
assert.equal(link.length, 1);
assert.match(link[0], /\shref=["']?[^"'>\s]*\/downloads\/geometry-practice\.html["']?(?:\s|>)/);
assert.doesNotMatch(file, /<(?:link|iframe|object|embed)\b|<[^>]*\s(?:src|srcset)\s*=|@import\s/i);
const lessons = [...file.matchAll(/<article\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/article>/gi)];
assert.deepEqual(lessons.map(m=>m[1]), ['camera','grid','shortcut','slot']);
for (const [,id,body] of lessons) {
  assert(file.includes('href="#'+id+'"'), id);
  assert.match(body, /<details>\s*<summary>[^<]+<\/summary>\s*<p>[^<]+<\/p>/, id);
  for (const key of ['A','B']) {
    for (const attr of ['data-record','data-slot']) {
      assert.equal(body.split(attr+'="'+key+'"').length, 2, id+' '+attr+' '+key);
    }
  }
}
assert(file.includes('download="geometry-notes.txt"'));
const scripts = [...file.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)];
assert.equal(scripts.length, 3);
for (const [,source] of scripts) {
  assert(source.trim());
  new Script(source, {filename:'geometry-practice.html'});
}
console.log('Verified download, four offline exercises, answers, A/B controls and inline script syntax.');
