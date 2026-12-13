"""Exercise the local app with Playwright. Optional developer check, not a runtime dependency."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import time
import torch
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mini_alphazero.web.server import Handler,Laboratory
from play import bundled_models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser-config',type=Path,help='Optional JSON with executable_path and args')
    parser.add_argument('--screenshots',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,lab=Laboratory(bundled_models().values())))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    checks=[];errors=[];external=[]
    start=time.perf_counter()
    try:
        with sync_playwright() as p:
            options=json.loads(args.browser_config.read_text()) if args.browser_config else {}
            browser=p.chromium.launch(headless=True,**options)
            page=browser.new_page(viewport={'width':1440,'height':1080})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('request',lambda request:external.append(request.url) if not request.url.startswith(base) else None)
            page.goto(base)
            page.wait_for_function("document.querySelector('#status').textContent === 'Your turn.'")
            assert page.locator('#board button').count()==9
            page.locator('#board button').nth(4).click()
            page.wait_for_function("document.querySelector('#move-count').textContent === '2 moves played'")
            assert page.locator('#board button').nth(4).inner_text()=='×'
            assert page.locator('#visits').inner_text()=='64'
            checks.append('Neural game: human move, AI reply and search statistics')
            page.locator('#undo').click()
            page.wait_for_function("document.querySelector('#move-count').textContent === 'No moves yet'")
            page.locator('#hint').click()
            page.wait_for_function("document.querySelector('#status').textContent === 'Your turn.'")
            assert page.locator('#move-count').inner_text()=='No moves yet'
            assert page.locator('#mini .mini-cell').count()==9
            checks.append('Undo and non-mutating hint')
            if args.screenshots:
                args.screenshots.mkdir(parents=True,exist_ok=True)
                page.screenshot(path=str(args.screenshots/'desktop.png'),full_page=True)
            page.locator('[data-tab=results]').click()
            assert page.locator('#results-body tr').count()==7
            page.locator('[data-tab=learn]').click()
            assert page.locator('#learn article').count()==6
            page.locator('[data-tab=play]').click()
            checks.append('Learning panel and seven measured benchmark rows')
            page.locator('#human').select_option('-1')
            page.wait_for_function("document.querySelector('#move-count').textContent === '1 moves played'")
            assert 'O' in page.locator('#seat-label').inner_text()
            checks.append('Second-player opening')
            page.locator('#human').select_option('1')
            page.wait_for_function("document.querySelector('#move-count').textContent === 'No moves yet'")
            page.locator('#agent').select_option('random')
            page.wait_for_function("document.querySelector('#status').textContent === 'Your turn.'")
            for _ in range(9):
                if page.locator('#board button.legal:enabled').count()==0:break
                page.locator('#board button.legal:enabled').first.click()
                page.wait_for_function("document.querySelector('#status').textContent !== 'Thinking…'")
            assert page.locator('#hint').is_disabled()
            assert any(s in page.locator('#status').inner_text() for s in ('won','draw'))
            checks.append('Full game and terminal controls')
            for name,size in [('othello6',6),('othello8',8)]:
                page.locator('#game').select_option(name)
                page.wait_for_function(f"document.querySelectorAll('#board button').length === {size*size}")
                disabled = page.locator('#agent option[value=neural]').evaluate('(option) => option.disabled')
                assert disabled == (size == 8)
                if size == 6:
                    page.locator('#agent').select_option('neural')
                    page.wait_for_function("document.querySelector('#status').textContent === 'Your turn.'")
                assert page.locator('#board button.legal').count()==4
                page.locator('#board button.legal').first.click()
                page.wait_for_function("document.querySelector('#move-count').textContent === '2 moves played'")
                assert page.locator('#board .disc').count()==6
                if size == 6:
                    assert page.locator('#visits').inner_text() == '64'
            checks.append('Trained 6x6 Othello neural reply and visits, 8x8 flips and unavailable model control')
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            if args.screenshots:page.screenshot(path=str(args.screenshots/'mobile.png'),full_page=True)
            checks.append('390px mobile layout without horizontal overflow')
            response=page.request.post(base+'/api/new',data={'agent':'random','simulations':-1})
            assert response.status==400
            response=page.request.post(base+'/api/new',data={'agent':'random'},headers={'Origin':'https://example.org'})
            assert response.status==403
            checks.append('Invalid configuration and cross-origin write rejection')
            assert not errors,errors
            assert not external,external
            assert page.locator('#error').is_hidden()
            browser.close()
    finally:
        server.shutdown();server.server_close()
    report={'status':'passed','checks':checks,'javascript_errors':errors,'external_requests':external,
            'seconds':round(time.perf_counter()-start,2),'desktop':[1440,1080],'mobile':[390,844]}
    (ROOT/'benchmarks/browser_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
