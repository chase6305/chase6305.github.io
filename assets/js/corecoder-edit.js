/* Replay measured CoreCoder receipts. All nine cases are in the rendered HTML. */
(() => {
  'use strict';

  function mount(card) {
    const controls = card.querySelector('[data-controls]');
    const target = controls.querySelector('[name="target"]');
    const gate = controls.querySelector('[name="gate"]');
    const cases = JSON.parse(card.dataset.records);
    const records = new Map(cases.map(row => [row.gate + '/' + row.target, row]));
    const testLabel = {passed: '通过', failed: '失败'};

    // Reveal the selectors only when every selectable pair has a complete record.
    for (const condition of gate.options) {
      for (const match of target.options) {
        const row = records.get(condition.value + '/' + match.value);
        if (!row || !Number.isInteger(row.prompts) || !Number.isInteger(row.checkpoints) ||
            !Array.isArray(row.values) || row.values.length !== 2 || !row.values.every(Number.isInteger) ||
            !row.tests || !Object.hasOwn(testLabel, row.tests.test_add) ||
            !Object.hasOwn(testLabel, row.tests.test_subtract) ||
            typeof row.old_string !== 'string' || typeof row.new_string !== 'string' ||
            typeof row.undo !== 'string' || typeof row.receipt !== 'string') return;
      }
    }

    function show(announce) {
      const row = records.get(gate.value + '/' + target.value);
      const choice = target.selectedOptions[0].dataset.choiceLabel + ' · ' + gate.selectedOptions[0].text;
      const add = testLabel[row.tests.test_add];
      const subtract = testLabel[row.tests.test_subtract];
      const fields = {
        choice, prompts: row.prompts, count: row.checkpoints, add: row.values[0],
        'add-test': add, subtract: row.values[1], 'subtract-test': subtract,
        old: row.old_string, new: row.new_string, undo: row.undo, receipt: row.receipt,
      };
      for (const [name, value] of Object.entries(fields)) {
        card.querySelector('[data-' + name + ']').textContent = value;
      }
      if (announce) {
        card.querySelector('[data-status]').textContent =
          choice + '。加法测试' + add + '，减法测试' + subtract + '，检查点 ' + row.checkpoints + ' 个。';
      }
    }

    show(false);
    controls.addEventListener('change', () => show(true));
    controls.hidden = false;
  }

  document.querySelectorAll('[data-corecoder-edit]').forEach(card => {
    try { mount(card); } catch { /* The initial record remains readable without enhancement. */ }
  });
})();
