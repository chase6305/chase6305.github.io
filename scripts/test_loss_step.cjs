const assert = require('node:assert/strict');
const {step, describe} = require('../assets/js/loss-step.js');

// Differentiate the losses with respect to prediction, independently of the UI.
const losses = {
  huber: r => Math.abs(r) <= 1 ? r*r/2 : Math.abs(r)-0.5,
  quadratic: r => r*r/2,
  pseudo: r => Math.hypot(1, r)-1,
  logcosh: r => Math.log(Math.cosh(r)),
  cauchy: r => Math.log1p(r*r)/2,
  welsch: r => -Math.expm1(-r*r)/2,
  tukey: r => (1-Math.max(0,1-r*r)**3)/6,
};
for (let y = 10; y <= 30; y += 0.5) {
  const result = step(y);
  for (const [name, loss] of Object.entries(losses)) {
    const h = 1e-5;
    const grad = (loss(y-(20+h))-loss(y-(20-h)))/(2*h);
    const tolerance = name === 'huber' && Math.abs(y-20) === 1 ? 3e-7 : 1e-9;
    assert.ok(Math.abs(result[name]+0.1*grad) < tolerance, name+' at '+y);
    assert.equal(describe(result[name]).includes('不变'), result[name] === 0);
  }
}
assert.match(describe(step(10).welsch), /减少量小于/);
assert.match(describe(step(30).welsch), /增加量小于/);
console.log('Verified 41 readings across seven losses.');
