"""Read the extracted pages with desktop Firefox and a local geckodriver."""
import argparse
import json
import socket
import subprocess
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def browser(driver):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([driver, '--host', '127.0.0.1', '--port', str(port), '--log', 'warn'])
    session = ''

    def call(endpoint, data=None, method='POST'):
        conn = HTTPConnection('127.0.0.1', port, timeout=60)
        try:
            conn.request(method, session + endpoint, None if data is None else json.dumps(data),
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            value = json.load(response)['value']
            if response.status != 200:
                raise RuntimeError(endpoint, value)
            return value
        finally:
            conn.close()

    try:
        for _ in range(80):
            if process.poll() is not None:
                raise RuntimeError('geckodriver exited')
            try:
                if call('/status', method='GET')['ready']:
                    break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise TimeoutError('geckodriver did not start')
        options = {'args': ['-headless'], 'prefs': {
            'dom.ipc.processCount': 2, 'layers.acceleration.disabled': True, 'webgl.disabled': True,
            'ui.prefersReducedMotion': 1, 'browser.shell.checkDefaultBrowser': False,
        }}
        info = call('/session', {'capabilities': {'alwaysMatch': {'moz:firefoxOptions': options}}})
        session = '/session/' + info['sessionId']
        print('Firefox', info['capabilities']['browserVersion'], flush=True)
        yield call
    finally:
        try:
            if session:
                call('', method='DELETE')
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def inspect(call, path, width, zoom):
    def run(script, *args):
        return call('/execute/sync', dict(script=script,args=list(args)))

    if width < 500:
        # Firefox desktop imposes a minimum window width. A same-folder
        # frame gives us real layout at narrow widths without browser zoom.
        with NamedTemporaryFile('w', suffix='.html', dir=path.parent) as wrapper:
            wrapper.write(f'<!doctype html><iframe width="{width}" height="844" src="{path.name}"></iframe>')
            wrapper.flush()
            call('/url', {'url': Path(wrapper.name).as_uri()})
            call('/frame', {'id': 0})
    else:
        call('/window/rect', dict(width=width,height=900))
        call('/url', {'url': path.as_uri()})
    try:
        run("""document.documentElement.style.fontSize = arguments[0]+'%';
            for(const d of document.querySelectorAll('.target-gate,.primer-split,main>details'))d.open=true;
            return document.fonts.ready.then(()=>true);""",zoom)
        state = run("""return [innerWidth,document.documentElement.scrollWidth,location.pathname]""")
        assert state[0] == width and state[1]<=width+1 and state[2].endswith(path.name), (path, state)
        if path.stem == 'comparison':
            for value,left,right in [('2.5','+0.25，向右','+0.34375，向右'),('3','0，不动','−1，向左')]:
                actual = run("""document.querySelector('button[value="'+arguments[0]+'"]').click();
                  return ['path','ratio'].map(k=>document.querySelector('[data-'+k+'-average]').innerText)""",value)
                assert actual==[left,right],actual
        if path.stem == 'first-steps':
            actual = run("""const input = document.getElementById('gain');
              const values=[];
              for(const k of [0.51,1.2,0.995]){
                input.value=k;input.dispatchEvent(new Event('input',{bubbles:true}));
                const el=document.querySelector('[data-loss]');
                values.push([el.innerText,document.querySelector('[data-final]').innerText,
                             el.scrollWidth<=el.clientWidth+1]);
              }return values""")
            assert actual==[['0.259416045','2.2797',True],['0.0072','2.88',True],
                            ['0.0000000028125','2.999925',True]],actual
        if path.stem in ('analytic-policy-gradient','timing'):
            values = run("""const force=document.querySelector('.cart-force');
              force.querySelector('details').open=true;
              const net=()=>force.querySelector('[data-net]').innerText;
              const results=[net()];
              force.querySelector('[data-preset="6"]').click();
              results.push(net());
              const period=document.querySelector('.cart-period');
              const duration=period.querySelector('select');
              for(const h of ['0.4','0.5']){
                duration.value=h;
                duration.dispatchEvent(new Event('change',{bubbles:true}));
                for(const key of ['held-exact','refreshed-exact']){
                  results.push(period.querySelector('[data-'+key+']').innerText);
                }
              }
              return results;""")
            assert values==['21.75','18.229','−0.77546','+0.00057','−1.11899','+0.03657'],values
        if path.stem == 'timing':
            values=run("""const force=document.querySelector('.cart-force');
                force.querySelector('[data-preset="7"]').click();
                return ['fixed-x','offset','net'].map(key=>force.querySelector('[data-'+key+']').innerText);""")
            assert values==['3','3.061','15.689'],values
        if path.stem == 'analytic-policy-gradient':
            values = run("""const box=document.querySelector('.target-width');
              box.querySelector('[data-preset="0.5"]').click();
              const batch=box.querySelector('select');
              return [32,512].map(n=>{batch.value=n;batch.dispatchEvent(new Event('change'));
                return box.querySelector('[data-gate-untouched]').innerText});""")
            assert values==['85.64%', '8.36%'],values
        if path.stem == 'differentiable-simulation':
            value = run("""const slider=document.getElementById('compare-input');
                slider.value='6';
                slider.dispatchEvent(new Event('input',{bubbles:true}));
                const link=document.querySelector('[data-force-link]');
                return [link.getAttribute('href'),link.querySelector('[data-substeps]').innerText];""")
            assert value==['analytic-policy-gradient.html?lab=force-loop&steps=6#try-force-loop','6'],value
        assert run("return document.documentElement.scrollWidth<=innerWidth+1")
    finally:
        if width < 500:
            call('/frame', {'id': None})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--driver',default='geckodriver')
    parser.add_argument('--timing-only', action='store_true',
                        help='check timing.html in the supplied directory instead of the full book')
    args=parser.parse_args()
    names = ('index','first-steps','worksheet','comparison','analytic-policy-gradient','differentiable-simulation','reinforcement-learning')
    files = [args.directory.resolve() / (name+'.html') for name in names]
    assert len(files)==7
    if args.timing_only:
        files=[args.directory.resolve() / 'timing.html']
    with browser(args.driver) as call:
        for width,zoom in [(500,100),(1220,100),(320,100),(320,200),(390,100),(390,200)]:
            for page in files:
                inspect(call,page,width,zoom)
            print(width,zoom,len(files),'pages passed',flush=True)
