#!/usr/bin/env python3
"""partial-load server: one page and a few JSON routes, only for this computer.

  sudo python3 server.py                                    finds the engine by itself (Linux)  -> prints the address, with its key
  python server.py --machine fake                           looks at the fake engine of engine/fake_engine.py
"""
import argparse
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import partial_load as pl

HERE = os.path.dirname(os.path.abspath(__file__))
P, KEY = None, secrets.token_urlsafe(12)     # the PartialLoad, created in main; the key of the page: this server may run as root
JOB = {'running': False, 'step': '', 'percent': 0, 'error': '', 'result': '', 'name': ''}
LOCK = threading.Lock()


def progress(step, percent=0):
    JOB.update(step=step, percent=percent)


def start(step, fn, say=lambda r: '', name=''):
    """One job at a time. The page follows it in the state."""
    with LOCK:
        if JOB['running']:
            raise pl.Problem(f'Wait for the current job to end: {JOB["step"]}.')
        JOB.update(running=True, step=step, percent=0, error='', result='', name='')

    def run():
        try:
            r = fn()
            JOB.update(result=say(r) or '', name=name or (r if isinstance(r, str) else ''))
        except (pl.Problem, OSError) as e:
            JOB['error'] = str(e)
        except Exception as e:
            JOB['error'] = f'{type(e).__name__}: {e}'
        finally:
            JOB['running'] = False
    threading.Thread(target=run, daemon=True).start()


mb = lambda b: f'{b / 2**20:,.0f} MB'


def r_state(q):
    return dict(P.state(), job=dict(JOB), time=time.time())


def r_layers(q):
    start('asking the engine', lambda: P.set_layers(q.get('layers')), lambda r: f'From {r["from"]} to {r["to"]} layers in VRAM in {r["seconds"]} s.')


def r_measure(q):
    start('measuring', P.measure, lambda r: f'{r["speed"]} tokens per second.')


def r_save(q):
    def work():
        name = P.save_recording(q.get('name'))
        P.analyze(name, q.get('sizes') or (32, 64, 128, 256), q.get('read_ms'))
        return name
    start('saving the recording', work, lambda r: f'Saved and analyzed as {r}.')


def r_analyze(q):
    name = q.get('name')
    P._recording(name)
    start('analyzing', lambda: P.analyze(name, q.get('sizes') or (32, 64, 128, 256), q.get('read_ms')) and None, name=name)


def r_create(q):
    start('reading the model', lambda: P.create_skeleton((q.get('model') or '').strip(), (q.get('folder') or '').strip(), (q.get('stay_real') or '').split(), q.get('limit_mb') or 1),
          lambda r: f'Skeleton ready in {r["folder"]}: {len(r["empty"])} empty tensors, {mb(r["disk"])} on disk.')


def r_move(pulling):
    def route(q):
        a = {'layers': q.get('layers'), 'type': q.get('type') or None, 'everything': bool(q.get('everything'))}
        start('pulling' if pulling else 'emptying', lambda: (P.pull if pulling else P.empty)(**a),
              lambda r: f'{"Pulled" if pulling else "Emptied"} {r["parts"]} part{"s" * (r["parts"] != 1)}: {mb(r["bytes"])} in {r["seconds"]} s.' if r['parts'] else f'Nothing changed: already {"full" if pulling else "empty"}.')
    return route


ROUTES = {'state': r_state, 'layers': r_layers, 'measure': r_measure, 'forget': lambda q: P.forget(q.get('id')), 'record': lambda q: P.record(bool(q.get('on'))), 'save': r_save,
          'discard': lambda q: P.discard_recording(), 'analyze': r_analyze, 'analysis': lambda q: P.analysis(q.get('name')), 'delete': lambda q: P.delete_recording(q.get('name')),
          'disk': lambda q: {'ms': P.disk_read_ms()}, 'converted': lambda q: P.converted(q.get('limit_mb') or 1), 'create': r_create, 'pull': r_move(True), 'empty': r_move(False)}


class Request(BaseHTTPRequestHandler):
    def answer(self, code, body, kind='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.wfile.write(body)

    def from_here(self):
        """Another site open in the same browser carries another name in Host."""
        return (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]').lower() in ('127.0.0.1', 'localhost')

    def do_GET(self):
        if not self.from_here() or self.path.split('?')[0] != '/':
            return self.answer(404, b'not found', 'text/plain')
        with open(os.path.join(HERE, 'page.html'), 'rb') as f:
            self.answer(200, f.read(), 'text/html; charset=utf-8')

    def do_POST(self):
        size = int(self.headers.get('Content-Length') or 0)
        if size > 1 << 20:
            self.close_connection = True
            return self.answer(413, {'error': 'request too large'})
        body = self.rfile.read(size)                     # read before any refusal: closing with unread data resets the connection
        name = self.path.removeprefix('/api/')
        if not self.from_here():
            return self.answer(403, {'error': 'Open the page as http://127.0.0.1.'})
        if not secrets.compare_digest((self.headers.get('X-Key') or '').encode(), KEY.encode()):
            return self.answer(403, {'error': 'Open the page with the address that server.py printed: it carries the key.'})
        if name not in ROUTES:
            return self.answer(404, {'error': 'unknown route'})
        try:
            q = json.loads(body or b'{}')
            self.answer(200, ROUTES[name](q if isinstance(q, dict) else {}) or {'ok': True})
        except (pl.Problem, ValueError) as e:
            self.answer(400, {'error': str(e)})
        except ConnectionError:
            pass                                         # the page was closed while waiting
        except Exception as e:
            self.answer(500, {'error': f'{type(e).__name__}: {e}'})

    def log_message(self, *a):
        pass


def main():
    global P
    p = argparse.ArgumentParser(description='partial-load: decide how much of a model is really loaded, while the engine runs')
    p.add_argument('--pid', type=int, help='process of the engine (default: found by itself)')
    p.add_argument('--url', help='address of the engine (default: the port on its command line)')
    p.add_argument('--port', type=int, default=8768, help='of this page')
    p.add_argument('--data', help='where measurements and recordings are kept (default: data, next to this file)')
    p.add_argument('--machine', help='the folder of the fake engine, in place of /proc and /sys')
    a = p.parse_args()
    if a.machine:
        pl.use_machine(a.machine)
    elif not os.path.isdir('/proc/self'):
        print('This system has no /proc: only the fake engine (--machine) and creating a skeleton work here.')
    P = pl.PartialLoad(a.pid, a.url, a.data)
    P.progress = progress
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Request)
    print(f'partial-load on http://127.0.0.1:{a.port}/#{KEY}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
