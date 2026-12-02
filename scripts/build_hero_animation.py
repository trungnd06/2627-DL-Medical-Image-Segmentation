"""Compile a decorative SVG banner into a GitHub-compatible GIF, without dataset/model access."""

import argparse
import base64
import io
import json
import shutil
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from src.datasets.common import find_project_root


DECORATION = """(() => {
  const svg = document.documentElement;
  const ns = 'http://www.w3.org/2000/svg';
  const add = (parent, tag, attributes) => {
    const element = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    parent.appendChild(element);
    return element;
  };
  svg.setAttribute('width', '1000');
  svg.setAttribute('height', '280');
  const defs = svg.querySelector('defs');
  const gradient = add(defs, 'linearGradient', {id:'scan-gradient', x1:0,y1:0,x2:0,y2:1});
  for (const [offset, opacity] of [['0',0], ['.5',.16], ['1',0]])
    add(gradient, 'stop', {offset, 'stop-color':'#78f8df', 'stop-opacity':opacity});
  const clip = add(defs, 'clipPath', {id:'scan-clip'});
  add(clip, 'rect', {x:850,y:86,width:280,height:175});
  const layer = add(svg, 'g', {'clip-path':'url(#scan-clip)'});
  const scan = add(layer, 'g', {});
  add(scan, 'rect', {x:850,y:76,width:280,height:28,fill:'url(#scan-gradient)'});
  add(scan, 'path', {d:'M850 90H1130',fill:'none',stroke:'#9cfce7','stroke-width':1,'stroke-opacity':.5});
  const trace = svg.querySelector('#polyp-outline').cloneNode(false);
  trace.setAttribute('id', 'highlight-outline');
  trace.setAttribute('fill','none');
  trace.setAttribute('stroke','#c1fff0');
  trace.setAttribute('stroke-width','2.5');
  trace.setAttribute('pathLength','1');
  trace.setAttribute('stroke-dasharray','1 1');
  layer.appendChild(trace);
  const ripple = add(layer,'circle',{cx:1010,cy:179,r:7,fill:'none',stroke:'#8cf9dc','stroke-width':1.2});
  window.updateHero = phase => {
    const visibility = Math.pow(Math.sin(Math.PI * phase), 1.5);
    scan.setAttribute('transform', `translate(0 ${phase*146})`);
    scan.setAttribute('opacity', visibility);
    trace.setAttribute('stroke-dashoffset', 1-Math.min(phase/.75,1));
    trace.setAttribute('opacity',visibility*.9);
    ripple.setAttribute('r',7+14*Math.sin(Math.PI*phase));
    ripple.setAttribute('opacity',visibility*.4);
  };
  window.updateHero(0);
})()"""


def build_hero(project_root, browser=None):
    from PIL import Image
    from websocket import create_connection

    root = Path(project_root).resolve()
    executable = str((root / browser).resolve()) if browser else next(
        (path for name in ('chrome','chromium','chromium-browser','msedge') if (path := shutil.which(name))), None)
    if not executable or not Path(executable).is_file():
        raise FileNotFoundError('Pass --browser PATH to Chrome, Chromium or Edge, or add it to PATH.')
    source = root / 'docs/assets/hero.svg'
    if not source.is_file():
        raise FileNotFoundError(source)
    profile = root / 'logs/hero-build' / uuid4().hex
    profile.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        port = listener.getsockname()[1]
    command = [executable,'--headless','--disable-gpu','--no-first-run','--disable-extensions',
               '--disable-background-networking','--disable-component-update','--disable-sync',
               '--hide-scrollbars','--remote-allow-origins=*',f'--remote-debugging-port={port}',
               f'--user-data-dir={profile}','about:blank']
    process = subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    connection = None
    try:
        opener = build_opener(ProxyHandler({}))
        for _ in range(100):
            try:
                with opener.open(f'http://127.0.0.1:{port}/json/list',timeout=1) as response:
                    targets = json.load(response)
                break
            except (URLError,TimeoutError):
                time.sleep(.1)
        else:
            raise RuntimeError('Headless browser did not start')
        target = next(item for item in targets if item['type']=='page')
        connection = create_connection(target['webSocketDebuggerUrl'],timeout=15)
        sequence = 0
        def call(method, params=None):
            nonlocal sequence
            sequence += 1
            connection.send(json.dumps({'id':sequence,'method':method,'params':params or {}}))
            while True:
                result = json.loads(connection.recv())
                if result.get('id')==sequence:
                    if 'error' in result:
                        raise RuntimeError(result['error'])
                    return result.get('result',{})
        call('Page.enable')
        call('Emulation.setDeviceMetricsOverride',{'width':1000,'height':280,'deviceScaleFactor':1,'mobile':False})
        call('Emulation.setDefaultBackgroundColorOverride',{'color':{'r':0,'g':0,'b':0,'a':0}})
        call('Page.navigate',{'url':source.as_uri()})
        for _ in range(50):
            ready = call('Runtime.evaluate',{'expression':'!!document.getElementById("polyp-outline")','returnByValue':True})
            if ready['result'].get('value'):
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Banner SVG did not load')
        call('Runtime.evaluate',{'expression':'document.fonts.ready','awaitPromise':True})
        result = call('Runtime.evaluate',{'expression':DECORATION})
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'])
        frames = []
        for index in range(24):
            call('Runtime.evaluate',{'expression':f'window.updateHero({index/23})'})
            screenshot = call('Page.captureScreenshot',{'format':'png'})
            with Image.open(io.BytesIO(base64.b64decode(screenshot['data']))) as image:
                frames.append(image.convert('RGBA').copy())
        call('Browser.close')
    finally:
        if connection is not None:
            connection.close()
        if process.poll() is None:
            process.terminate()
    palette = frames[12].convert('RGB').quantize(colors=224)
    indexed = []
    for frame in frames:
        image = frame.convert('RGB').quantize(palette=palette,dither=Image.Dither.NONE)
        transparent = frame.getchannel('A').point(lambda alpha:255 if alpha<128 else 0)
        image.paste(255,mask=transparent)
        indexed.append(image)
    destination = root / 'docs/assets/hero.gif'
    indexed[0].save(destination,save_all=True,append_images=indexed[1:],duration=200,
                    loop=0,transparency=255,background=255,disposal=1,optimize=False)
    print(f'Animated banner: {destination} ({destination.stat().st_size/1024:.1f} KiB, 4.8-second loop)')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',default='.')
    parser.add_argument('--browser',help='Path to a Chrome, Chromium or Edge executable')
    args = parser.parse_args()
    build_hero(find_project_root(args.project_root),args.browser)
