#!/usr/bin/env node
// Export native PDFs directly from two screen layouts. Requires Poppler.
// Match the Han text of each answer and its review link on one page. This
// does not test mathematical notation, code or the identity of each image.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');

const [base, port, output, ...options] = process.argv.slice(2);
const ids = options.filter(arg => /^\d+$/.test(arg)).map(Number);
const review = path.join(__dirname,'../docs/blog-editorial-review.json');
const posts = JSON.parse(fs.readFileSync(review)).posts.filter(post =>
  (options.includes('--drafts') || !post.draft) && (!ids.length || ids.includes(post.id)));
const report = {layouts:[], failures:[], warnings:[], exceptions:[]};
const han = text => text.normalize('NFKC').replace(/[^\p{Script=Han}]/gu, '');
const layouts = [
  {name:'letter', scripts:true, width:1440, size:100, paperWidth:8.5, paperHeight:11},
  {name:'a4', scripts:false, width:390, size:200, paperWidth:8.27, paperHeight:11.69},
];

async function exportPDF(b, file, {paperWidth, paperHeight}) {
  const {stream} = await b.cdp('Page.printToPDF',{
    paperWidth, paperHeight, printBackground:true, generateTaggedPDF:true, transferMode:'ReturnAsStream'
  });
  let fd;
  try {
    fd = fs.openSync(file,'wx');
    for (;;) {
      const part = await b.cdp('IO.read',{handle:stream, size:262144});
      fs.writeFileSync(fd, Buffer.from(part.data, part.base64Encoded ? 'base64' : 'utf8'));
      if (part.eof) break;
    }
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
    await b.cdp('IO.close',{handle:stream});
  }
}

function collect() {
  const h = document.getElementById('worked-case');
  const examples = [h.nextElementSibling,h.nextElementSibling.nextElementSibling].map(p => p.textContent);
  const visibleText = q => {
    const el = q.cloneNode(true);
    el.querySelectorAll('.katex-mathml,annotation,script').forEach(n => n.remove());
    return el.textContent;
  };
  const questions = [...document.querySelectorAll('details.blog-question')].map(visibleText);
  const references = [...document.querySelectorAll('.blog-question + p + h2 + :is(ul, ol) > li')]
    .map(visibleText);
  const task = [...document.querySelectorAll('.content p')]
    .find(p => p.textContent.trim().startsWith('动手验收'));
  const afterAnswer = task?.previousElementSibling?.matches('details.blog-question');
  const figures = [...document.querySelectorAll('figure.article-figure img')]
    .filter(im => !im.getAttribute('src')?.endsWith('.svg')).length;
  return {examples, questions, task:task?.textContent, afterAnswer, references, figures};
}

function inspect(file, state, row) {
  const run = (tool,args) => {
    const cmd = spawnSync(tool,args,{encoding:'utf8', timeout:30000, maxBuffer:16*1024*1024});
    if (cmd.error) throw cmd.error;
    if (cmd.status !== 0) throw Error(tool+' '+cmd.status+' '+cmd.stderr);
    if (cmd.stderr) report.warnings.push({name:row.name, tool, message:cmd.stderr.slice(0,240)});
    return cmd.stdout;
  };
  const pages = run('pdftotext',['-layout',file,'-']).split('\f').map(han);
  const joined = pages.join('');
  row.pages = pages.length-1;
  row.questions = state.questions.length;
  row.figures = state.figures;
  row.rasters = (run('pdfimages',['-list',file]).match(/\simage\s/g) || []).length;
  if (row.rasters<row.figures) row.issues.push('too few raster entries');
  if (!row.questions) row.issues.push('no questions');
  for (const [n,q] of state.questions.entries()) {
    const text = han(q);
    if (!text || !joined.includes(text)) row.issues.push(['question',n+1,text.slice(0,18)]);
    else if (!pages.some(page => page.includes(text))) row.issues.push(['split',n+1]);
  }
  for (const [i,example] of state.examples.entries()) {
    const text = han(example);
    if (!text || !joined.includes(text)) row.issues.push(['example',i+1,text.slice(0,18)]);
  }
  // A few articles put the task in an earlier section. Only require a
  // shared page when it actually follows the last answer in the article.
  const task = state.task && han(state.task);
  const lastAnswer = row.questions && han(state.questions.at(-1));
  row.afterAnswer = Boolean(state.afterAnswer);
  if (!task || !joined.includes(task)) row.issues.push('task');
  else if (!pages.some(page => page.includes(task))) row.issues.push('split task');
  else if (row.afterAnswer && lastAnswer &&
           !pages.some(page => page.includes(task) && page.includes(lastAnswer)))
    row.issues.push('separate task');
  // Very short and Latin-only citations need manual inspection. Treat
  // pagination as a warning when an unusually long citation could overflow.
  const references = state.references.map(han);
  row.references = references.length;
  row.manualReferences = [];
  for (const [i,text] of references.entries()) {
    if (text.length < 3) row.manualReferences.push(i+1);
    else if (!joined.includes(text)) row.issues.push(['reference',i+1,text.slice(0,18)]);
    else if (!pages.some(page => page.includes(text)))
      report.warnings.push({name:row.name, message:'split reference', index:i+1});
  }
  const pair = references.slice(-2);
  if (pair.length === 2 && pair.every(t => t.length >= 3)
      && !pages.some(page => pair.every(t => page.includes(t))))
    report.warnings.push({name:row.name, message:'last two references on separate pages'});
  if (joined.includes('展开全部答案') || joined.includes('收起全部答案')) row.issues.push('controls');
}

async function main() {
  assert(['localhost','127.0.0.1','[::1]'].includes(new URL(base).hostname));
  assert(posts.length && ids.every(id => posts.some(p=>p.id===id)), 'No matching article, check --drafts');
  fs.mkdirSync(output,{recursive:true});
  const save = () => fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(report,null,2)+'\n');
  const b = await connect(Number(port));
  report.exceptions = b.exceptions;
  try {
    for (const layout of layouts) {
      if (options.includes('--letter') && !layout.scripts || options.includes('--a4') && layout.scripts) continue;
      await b.cdp('Emulation.setScriptExecutionDisabled',{value:!layout.scripts});
      await b.viewport(layout.width);
      for (const post of posts) {
        const route = post.path.slice('content/'.length).replace(/(\/index)?\.md$/,'/').toLowerCase();
        const name = post.id+'-'+layout.name;
        const file = path.join(output,name+'.pdf');
        const row = {name, route, size:layout.size, paper:layout.name, issues:[]};
        await b.navigate(new URL(route,base).href);
        await b.evaluate("document.documentElement.style.fontSize='"+layout.size+"%';document.documentElement.getBoundingClientRect();document.fonts.ready");
        const disclosure = "[...document.querySelectorAll('.content details')].map(d=>d.open)";
        const before = await b.evaluate(disclosure);
        const state = await b.evaluate('(' + collect.toString() + ')()');
        await exportPDF(b,file,layout);
        inspect(file,state,row);
        const after = await b.evaluate(disclosure);
        if (JSON.stringify(before) !== JSON.stringify(after)) row.issues.push('restoration');
        if (row.issues.length) report.failures.push(name);
        report.layouts.push(row);
        console.log(name,row.pages+' pages',row.questions+' questions',JSON.stringify(row.issues));
        save();
        if (!row.issues.length && !report.warnings.some(w=>w.name===name) && !options.includes('--keep'))
          fs.unlinkSync(file);
      }
    }
    assert(report.layouts.length);
    assert.deepEqual(report.failures,[]);
    assert.deepEqual(report.exceptions,[]);
    console.log(report.layouts.length,'documents',report.layouts.reduce((a,t)=>a+t.pages,0),'pages',
      report.layouts.reduce((a,t)=>a+t.questions,0),'questions',report.warnings.length,'warnings');
  } finally {
    save();
    await b.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
