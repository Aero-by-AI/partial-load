#!/usr/bin/env python3
"""A fake engine, to try partial-load and to test it without a GPU.

    python engine/fake_engine.py make-model model.gguf
    python engine/fake_engine.py serve --machine fake --port 8193 --model model.gguf

It keeps a small model the way Gufo does: one block of memory per tensor, some tensors converted while loading, one read from the file when needed,
the last layers movable, `layers`, `status` and `trace` in a control folder. The words mean nothing, but they are computed from the weights that are
in its memory at that moment: with a part missing the answer changes, and with everything back it is the same again.

--machine DIR writes DIR/proc and DIR/drm in place of the real /proc, and keeps the "GPU" in a file there: it works on Windows too.
Without --machine (Linux only) its memory is real memory of the process, and GUFO_RESIDENCY_DIR gives the control folder.
"""
import argparse
import contextlib
import glob
import hashlib
import json
import mmap
import os
import signal
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import partial_load as pl

PAGE = 65536
NUMBER = {v[0]: k for k, v in pl.TYPES.items()}
WORDS = 'the a red blue small large river stone light rain house road seven north south music paper glass iron salt wind tree bird boat hand door night field snow sand'.split()
EXPERTS, TOP_K = 64, 8


def write_gguf(path, tensors):
    """tensors: {name: (dims, type, bytes)}"""
    text = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
    head, pos = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 1) + text('general.name') + struct.pack('<I', 8) + text('fake'), 0
    for n, (dims, kind, b) in tensors.items():
        head += text(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', NUMBER[kind], pos)
        pos += -(-len(b) // 32) * 32
    with open(path, 'wb') as f:
        f.write(head + bytes(-len(head) % 32))
        for _, _, b in tensors.values():
            f.write(b + bytes(-len(b) % 32))


def make_model(path, layers=12, seed=5):
    rng = np.random.default_rng(seed)
    t = {'token_embd.weight': ([256, 2400], 'Q4_K'), 'per_layer_token_embd.weight': ([256, 6000], 'Q4_K'), 'output_norm.weight': ([256], 'F32')}
    for c in range(layers):
        t.update({f'blk.{c}.attn_k.weight': ([256, 480], 'Q8_0'), f'blk.{c}.attn_output.weight': ([256, 960], 'Q4_K'), f'blk.{c}.attn_norm.weight': ([256], 'F32')})
        t.update({f'blk.{c}.ffn_{x}_exps.weight': ([256, 16, EXPERTS], 'Q4_K') for x in ('down', 'gate', 'up')})
    made = {}
    for n, (dims, kind) in t.items():
        _, per, size = pl.TYPES[NUMBER[kind]]
        made[n] = (dims, kind, rng.integers(1, 256, int(np.prod(dims)) // per * size, np.uint8).tobytes())
    write_gguf(path, made)
    return made


class Fake:
    def __init__(self, model, port, machine, control, movable, converts, delay):
        self.model, self.port, self.machine, self.delay, self.lock = model, port, machine, delay, threading.RLock()
        self.tensors = {}
        for part in pl.model_files(model):
            self.tensors.update(pl.read_gguf(part))
        self.layers = 1 + max(pl.split_name(n)[0] for n in self.tensors if n.startswith('blk.'))
        large = [n for n, t in self.tensors.items() if t['bytes'] >= 65536]
        self.from_file = [n for n in large if n == 'per_layer_token_embd.weight']
        # a tensor converted while loading is kept another way: its raw bytes are nowhere in memory
        self.own = {n: bytes(b ^ 255 for b in pl.on_disk(t, 0, t['bytes'])) for n, t in self.tensors.items() if n not in large or any(x in n for x in converts)}
        self.on_gpu = [n for n in large if n not in self.own and n not in self.from_file]
        self.first_movable = self.layers - movable
        self.moves = [n for n in self.on_gpu if pl.split_name(n)[0] is not None and pl.split_name(n)[0] >= self.first_movable]
        self.place, size = {}, PAGE
        for n in self.on_gpu:
            self.place[n] = size
            size += -(-self.tensors[n]['bytes'] // PAGE) * PAGE + PAGE             # the gap keeps each tensor in a block of its own
        self.target = self.applied = self.layers
        self.trace, self.records, self.error, self.passes, self.sessions = None, 0, '', 0, 0
        self.control = control
        if machine:
            for old in glob.glob(os.path.join(machine, 'proc', '[0-9]*', 'stat')):       # a fake engine that was killed there
                with contextlib.suppress(OSError):
                    os.remove(old)
            self.proc = os.path.join(machine, 'proc', str(os.getpid()))
            for d in (self.proc, os.path.join(machine, 'proc', 'self'), os.path.join(machine, 'drm', 'card0', 'device')):
                os.makedirs(d, exist_ok=True)
            with open(os.path.join(self.proc, 'mem'), 'wb') as f:
                f.truncate(size)
            self.file = open(os.path.join(self.proc, 'mem'), 'r+b')
            self.blocks = {None: mmap.mmap(self.file.fileno(), size)}
        else:
            folder = os.path.join(control or '.', 'dev', 'dri')                       # the path that names GPU memory in /proc/PID/maps
            os.makedirs(folder, exist_ok=True)
            self.file = open(os.path.join(folder, 'renderD128'), 'w+b')
            self.file.truncate(size)
            self.blocks = {n: mmap.mmap(self.file.fileno(), -(-self.tensors[n]['bytes'] // PAGE) * PAGE, offset=self.place[n]) for n in self.on_gpu if n not in self.moves}
            self.blocks.update({n: mmap.mmap(-1, self.tensors[n]['bytes']) for n in self.moves})
        for n in self.on_gpu:
            m, at = self.where(n)
            m[at:at + self.tensors[n]['bytes']] = pl.on_disk(self.tensors[n], 0, self.tensors[n]['bytes'])
        if control:
            os.makedirs(control, exist_ok=True)
            for n in ('layers', 'trace'):
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(control, n))
            self.write_status()
        if machine:
            self.describe()

    def where(self, n):
        return (self.blocks[None], self.place[n]) if self.machine else (self.blocks[n], 0)

    def layer_bytes(self, c):
        return sum(t['bytes'] for n, t in self.tensors.items() if n.startswith(f'blk.{c}.'))

    def put(self, path, text):
        with open(path + '.new', 'w', newline='\n') as f:
            f.write(text)
        pl.patient(os.replace, path + '.new', path)

    def describe(self):
        """The files of /proc and /sys that partial-load reads."""
        p, root = self.proc, os.path.join(self.machine, 'proc')
        self.put(p + '/cmdline', '\0'.join([sys.executable, 'fake_engine.py', 'serve', '--port', str(self.port), '--model', self.model, '']))
        self.put(p + '/environ', f'GUFO_RESIDENCY_DIR={self.control}\0' if self.control else '')
        self.put(root + '/stat', 'btime 0\n')
        visible = [n for n in self.on_gpu if n not in self.moves]
        self.put(p + '/maps', ''.join(f'{self.place[n]:x}-{self.place[n] + self.tensors[n]["bytes"]:x} rw-s 00000000 00:05 1 /dev/dri/renderD128\n' for n in visible))
        self.write_card()
        ticks = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
        self.put(p + '/stat', f'{os.getpid()} (gufo) S ' + '0 ' * 18 + f'{int(time.time() * ticks)} 0\n')      # last: who finds it finds everything

    def write_card(self):
        card = os.path.join(self.machine, 'drm', 'card0', 'device')
        out = sum(self.layer_bytes(c) for c in range(self.applied, self.layers))
        self.put(os.path.join(self.machine, 'proc', 'meminfo'), f'MemTotal: 262144 kB\nMemFree: 1 kB\nMemAvailable: {196608 - out // 1024} kB\n')
        self.put(card + '/mem_info_vram_total', str(256 << 20))
        self.put(card + '/mem_info_vram_used', str(sum(self.tensors[n]['bytes'] for n in self.on_gpu) + (16 << 20) - out))

    # ---- control folder

    def write_status(self):
        s = f'target {self.target}\napplied {self.applied}\nmin {self.first_movable}\nmax {self.layers}\nerror {self.error}\n'
        for c in range(self.first_movable, self.layers):
            b = self.layer_bytes(c)
            s += f'layer {c} vram {b if c < self.applied else 0} ram {0 if c < self.applied else b}\n'
        s += f'trace {"on" if self.trace else "off"}\ntrace_records {self.records}\ntrace_bytes {self.trace.tell() if self.trace else 0}\n'
        self.put(os.path.join(self.control, 'status'), s)

    def asked(self, name):
        try:
            with open(os.path.join(self.control, name)) as f:
                return int(f.read())
        except (OSError, ValueError):
            return None

    def obey(self):
        while True:
            time.sleep(.05)
            with self.lock, contextlib.suppress(OSError):
                n, t, before = self.asked('layers'), self.asked('trace'), (self.applied, bool(self.trace), self.records)
                if n is not None and self.first_movable <= n <= self.layers:
                    self.target = n
                if self.applied != self.target:
                    self.applied += 1 if self.target > self.applied else -1
                    if self.machine:
                        self.write_card()
                if t is not None and bool(t) != bool(self.trace):
                    self.start_trace() if t else self.stop_trace()
                if before != (self.applied, bool(self.trace), self.records) or n == self.target:
                    self.write_status()

    def start_trace(self):
        with contextlib.suppress(OSError):
            os.remove(os.path.join(self.control, 'labels.json'))
        a = os.path.join(self.control, 'trace.bin')
        self.trace, self.lines, self.records, self.passes = open(a, 'wb'), open(a + '.passes', 'w', newline='\n'), 0, 0
        each = [[self.tensors[f'blk.{c}.ffn_{x}_exps.weight']['bytes'] // EXPERTS for x in ('down', 'gate', 'up')] for c in range(self.layers)]
        self.trace.write(b'GUFOXTRC' + struct.pack('<I', 2) + b'S' + struct.pack('<4I', self.layers, EXPERTS, TOP_K, 3) + bytes(48 + struct.calcsize('<dIdIdII') + 4)
                         + b''.join(bytes(12) + struct.pack('<3Q', *x) for x in each) + bytes(4 + self.layers * EXPERTS * 16))

    def stop_trace(self):
        self.trace.close()
        self.lines.close()
        self.trace = None

    def write_pass(self, kind, position, rows, first, rng, order):
        """One pass through every layer. A few experts of each layer are picked much more than the others."""
        self.lines.write(f'p {self.passes} {self.sessions} {kind} {position} {rows} {int(first)}\n')
        for c in range(self.layers):
            chance = 1 / (1 + np.arange(EXPERTS)) ** (.4 + c / self.layers)
            ids = np.stack([order[c][rng.choice(EXPERTS, TOP_K, replace=False, p=chance / chance.sum())] for _ in range(rows)]).astype('<i4')
            self.trace.write(b'P' + bytes(24) + struct.pack('<2I', c, rows) + bytes(24) + ids.tobytes() + bytes(rows * TOP_K))
            self.records += rows
        self.passes += 1

    # ---- answers

    def weights(self):
        """What the answer depends on: every weight, as it is now."""
        h = hashlib.sha256()
        for n, t in self.tensors.items():
            if n in self.own:
                h.update(self.own[n])
            elif n in self.from_file:
                h.update(pl.on_disk(t, 0, t['bytes']))
            else:
                m, at = self.where(n)
                h.update(m[at:at + t['bytes']])
        return h.digest()

    def answer(self, prompt, n):
        begin = time.monotonic()
        seed = int.from_bytes(hashlib.sha256(self.weights() + prompt.encode()).digest()[:8], 'little')
        pick, use = np.random.default_rng(seed), np.random.default_rng(len(prompt))
        order = [np.random.default_rng(1000 + c).permutation(EXPERTS) for c in range(self.layers)]
        for o in order:                                                              # each question also has favourites of its own
            o[use.integers(0, EXPERTS, 6)], o[use.integers(0, EXPERTS, 6)] = o[0], o[1]
        order = [np.array(list(dict.fromkeys([*o, *range(EXPERTS)]))) for o in order]
        asked = max(1, len(prompt.split()))
        with self.lock:
            self.sessions += 1
            if self.trace:
                self.write_pass('prompt', 0, asked, True, use, order)
        words = []
        for i in range(n):
            words.append(WORDS[int(pick.integers(len(WORDS)))])
            time.sleep(self.delay)
            with self.lock:
                if self.trace:
                    self.write_pass('decode', asked + i, 1, False, use, order)
        return ' '.join(words), asked, n, n / (time.monotonic() - begin)


def serve(a):
    if not a.machine and sys.platform == 'linux':        # lets any process of the same user read this memory, which Ubuntu only allows to root
        import ctypes
        ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0)     # PR_SET_PTRACER, PR_SET_PTRACER_ANY
    fake = Fake(os.path.abspath(a.model), a.port, a.machine and os.path.abspath(a.machine), a.control and os.path.abspath(a.control), a.movable, a.converts.split(','), a.delay)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def say(self, data):
            b = json.dumps(data).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.say({'data': [{'id': 'fake'}]})

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            text, asked, n, speed = fake.answer(' '.join(m['content'] for m in q['messages']), min(int(q.get('max_tokens', 200)), 2000))
            self.say({'choices': [{'message': {'content': text}}], 'usage': {'prompt_tokens': asked, 'completion_tokens': n}, 'timings': {'predicted_per_second': speed}})

    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    if fake.control:
        threading.Thread(target=fake.obey, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *x: sys.exit(0))
    print(f'fake engine on http://127.0.0.1:{a.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if a.machine:
            with contextlib.suppress(OSError):
                os.remove(os.path.join(fake.proc, 'stat'))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    s = p.add_subparsers(dest='what', required=True)
    m = s.add_parser('make-model', help='writes a small random model')
    m.add_argument('path')
    m.add_argument('--layers', type=int, default=12)
    v = s.add_parser('serve', help='loads it and answers')
    v.add_argument('--model', required=True)
    v.add_argument('--port', type=int, default=8193)
    v.add_argument('--machine', help='folder that stands in for /proc and /sys')
    v.add_argument('--control', default=os.environ.get('GUFO_RESIDENCY_DIR'), help='control folder; default: GUFO_RESIDENCY_DIR')
    v.add_argument('--movable', type=int, default=0, help='how many of the last layers can move; needs a control folder')
    v.add_argument('--converts', default='attn_k', help='tensors it converts while loading, by part of the name')
    v.add_argument('--delay', type=float, default=.01, help='seconds per word')
    a = p.parse_args()
    if a.what == 'make-model':
        make_model(a.path, a.layers)
        print(f'{a.path}: {os.path.getsize(a.path) / 2**20:.0f} MB, {a.layers} layers')
    else:
        serve(a)


if __name__ == '__main__':
    main()
