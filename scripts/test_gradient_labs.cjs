// Compare every UI configuration with closed-form Python or a direct rollout.
const {execFileSync} = require('node:child_process');
const assert = require('node:assert/strict');
const path = require('node:path');
const lab = require('../assets/js/gradient-lab.js');
const data = JSON.parse(execFileSync('python3', ['-B', '-c', `
import json, itertools, math
from apg_check import two_steps
cases = []
for b,k,n in itertools.product((1,.5,1.4,1.9,2,2.1), (2,1,3,6,12,24), (1,2,4,16,64)):
    z = -b/(2*n)
    f = sum(z**i for i in range(k+1))
    df = -sum(i*z**(i-1) for i in range(1,k+1))/(2*n)
    e = math.exp(-b/2)
    cases.append(['damping', dict(b=b,k=k,n=n),
                  [f**n,n*f**(n-1)*df,(1-z)**(-n),-.5*(1-z)**(-n-1),e,-e/2]])
for theta,target,rate in itertools.product((-.5,-1,-.8,-.3,0,.2), (1,0,.5,1.5), (.1,.01,.5,1)):
    loss,full,cut,a,c = two_steps(theta,target,rate)
    cases.append(['policy',dict(theta=theta,target=target,rate=rate),
                  [loss,full-cut,full,cut,a,c]])
from fractions import Fraction
for x,s in itertools.product((102,95,97,98,99,100,101,103,105,107), (5,1,2,3,10)):
    def prob(c):
        return max(0,min(1, Fraction(1,2)+Fraction(100-c, 2*s)))
    h = Fraction(1,100)
    edge = (int(x+s<=100)-int(x-s<=100))*100/(2*s)
    values = [x-s,x+s,100*prob(x),edge,100*(prob(x)-prob(x-h))/h,100*(prob(x+h)-prob(x))/h]
    cases.append(['impact',dict(distance=x,radius=s),list(map(float,values))])
for mu,width in itertools.product((.3,-.5,-.3,-.1,0,.1,.2,.31,.4,.5), (.2,.1,.3,.4)):
    def ratio(u,m):
        return math.exp(-(u-m)**2/2)/math.exp(-u*u/2)
    def term(u,m):
        r = ratio(u,m)
        return min(r*u, max(1-width,min(1+width,r))*u)
    h = 1e-5
    actions = (-1,1)
    slopes = [(term(u,mu+h)-term(u,mu-h))/(2*h) for u in actions]
    def reward(m):
        return -sum((m+z-1)**2 for z in actions)/4
    path = (reward(mu+h)-reward(mu-h))/(2*h)
    cases.append(['clipping',dict(mu=mu,width=width),
                  [ratio(-1,mu),ratio(1,mu),*slopes,path,sum(slopes)/2]])
print(json.dumps(cases))
`], {cwd: path.join(__dirname,'../content/posts/robotics/dynamics/analytic-policy-gradient')}));
for (const [kind, args, expected] of data) {
  const {values, note} = lab[kind](args);
  assert.equal(values.length, expected.length);
  const tolerance = kind === 'clipping' ? 1e-8 : 1e-10;
  expected.forEach((v,i) => assert(Math.abs(values[i]-v) < tolerance * Math.max(1,Math.abs(v)),
    JSON.stringify({kind,args,i,v,actual:values[i]})));
  if (kind === 'policy') {
    assert.equal(note.includes('方向相反'), expected[2]*expected[3] < 0);
    assert.equal(note.includes('两种梯度相等'), Math.abs(expected[1]) < 1e-12);
    const [full, cut] = expected.slice(4).map(value => {
      const diff = value - expected[0];
      return Math.abs(diff)<1e-12 ? '保持' : diff<0 ? '降低' : '增大';
    });
    if (full === cut) assert(note.includes('两种更新都'+full), note);
    else assert(note.includes('完整更新'+full) && note.includes('截断更新'+cut), note);
  } else if (kind === 'impact') {
    assert.equal(note.includes('不可导'), expected[4]!==expected[5]);
  } else if (kind === 'clipping') {
    const outside = expected.slice(0,2).filter(v=>v<1-args.width || v>1+args.width).length;
    assert(note.startsWith('概率比越界比例为 ' + (outside*50) + '%。'));
    const flat = expected.slice(2,4).filter(v=>v===0).length;
    assert.equal(note.includes('两项都进入'), flat===2);
    assert.equal(note.includes('只有动作'), flat===1);
  } else if (args.n === 64) {
    assert(!note.includes('增加 N'), note);
  }
}
console.log(data.length, 'gradient lab cases passed');
