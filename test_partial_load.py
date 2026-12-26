#!/usr/bin/env python3
"""Tests of partial-load against the fake engine. No GPU and no model needed.

    python test_partial_load.py

On Linux the main cycle runs twice: with the folder that stands in for /proc, and with the real /proc and the real memory of another process.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, 'engine')]
import expert_usage
import fake_engine
import partial_load as pl

LAYERS = 8


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def until(ready, seconds=60):
    end = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > end:
            raise AssertionError('it did not happen in time')
        time.sleep(.02)


class Base(unittest.TestCase):
    machine = True                                       # the made-up /proc; the Linux classes turn it off

    def setUp(self):
        self.p = tempfile.mkdtemp(prefix='partial-load-')
        self.addCleanup(shutil.rmtree, self.p, True)
        self.model, self.folder, self.control = self.p + '/model.gguf', self.p + '/skeleton', self.p + '/control'
        self.bytes = fake_engine.make_model(self.model, LAYERS)
        for k, v in (('PROC', pl.PROC), ('DRM', pl.DRM)):
            self.addCleanup(setattr, pl, k, v)
        if self.machine:
            pl.use_machine(self.p + '/machine')
        self.process = None

    def stop(self):
        if self.process:
            self.process.kill()
            self.process.wait()
            self.process.stdout.close()
            self.process = None

    def serve(self, model=None, movable=0, control=True, delay=.0005, folder=None):
        """Starts the fake engine and returns a PartialLoad that found it by itself."""
        self.stop()
        self.port = free_port()
        a = [sys.executable, os.path.join(HERE, 'engine', 'fake_engine.py'), 'serve', '--port', str(self.port), '--model', model or self.model, '--movable', str(movable), '--delay', str(delay)]
        env = {k: v for k, v in os.environ.items() if k != 'GUFO_RESIDENCY_DIR'}
        if self.machine:
            a += ['--machine', self.p + '/machine']
        if control:
            os.makedirs(self.control, exist_ok=True)
            env['GUFO_RESIDENCY_DIR'] = os.path.basename(self.control) if folder else self.control
        self.process = subprocess.Popen(a, env=env, cwd=folder, stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.stop)
        self.assertIn('fake engine on', self.process.stdout.readline())
        p = pl.PartialLoad(data=self.p + '/data')
        e = p.ready(30)
        self.assertEqual(e.url, f'http://127.0.0.1:{self.port}')
        self.addCleanup(e.memory.f.close)
        return p

    def refuses(self, text, fn, *a, **k):
        with self.assertRaises(pl.Problem) as c:
            fn(*a, **k)
        self.assertIn(text, str(c.exception))

    def in_memory(self, p, name):
        e = p.engine()
        return e.memory.read(e.at[name], e.tensors[name]['bytes'])

    def create(self, p=None, **k):
        return pl.create_skeleton(self.model, self.folder, k.pop('stay_real', [f'blk.{c}.attn_k.weight' for c in range(LAYERS)]), k.pop('limit_mb', .05), **k)


class Video:
    """The memory file as amdgpu serves it: a tensor in two blocks out of order, with a neighbor between them, and each 4 KB request copied in a straight line from its first byte."""
    B = 4 * 4096

    def __init__(self):
        self.ram, self.at = bytearray(b'v' * 3 * self.B), 0

    def seek(self, at):
        self.at = at

    def _pieces(self, n):
        while n:
            k, (block, inside) = min(n, 4096), divmod(self.at, self.B)
            if k < 4096:
                k = min(k, self.B - inside)
            yield 2 * self.B * block + inside, k     # a whole 4 KB does not see the end of the block
            self.at, n = self.at + k, n - k

    def read(self, n):
        return b''.join(bytes(self.ram[p:p + k]) for p, k in self._pieces(n))

    def write(self, data):
        done = 0
        for p, k in self._pieces(len(data)):
            self.ram[p:p + k] = data[done:done + k]
            done += k
        return done


class VideoMemory(unittest.TestCase):
    def test_never_reaches_the_neighbor(self):
        B, m = Video.B, pl.Memory.__new__(pl.Memory)
        m.lock = threading.Lock()
        for at, n in ((0, 2 * B), (32, 2 * B - 32), (B - 3096, 4096), (B - 5000, 9001), (B - 10, 20), (B - 1, 4097), (7, 3)):
            with self.subTest(at=at, n=n):
                m.f, data = Video(), bytes(i % 251 for i in range(n))
                m.write(at, data)
                self.assertEqual(m.f.ram[B:2 * B], b'v' * B)
                self.assertEqual(m.f.ram[:B] + m.f.ram[2 * B:], b'v' * at + data + b'v' * (2 * B - at - n))
                self.assertEqual(m.read(at, n), data)


class Files(Base):
    def test_mark_is_worth_zero(self):
        """In every quantized type that may be left empty, a block that holds the mark decodes to zeros."""
        try:
            from gguf import GGMLQuantizationType, dequantize
        except ImportError:
            self.skipTest('needs the gguf package')
        tried = []
        for name, per, size in pl.TYPES.values():
            if name in pl.CAN_BE_EMPTY:
                raw = np.frombuffer(pl.mark('blk.0.x.weight') + bytes(size * 8 - 32), np.uint8).reshape(1, -1)
                try:
                    v = dequantize(raw, GGMLQuantizationType[name if not name.endswith('_K') or name in ('Q2_K',) else name if name in GGMLQuantizationType.__members__ else name + '_M'])
                except NotImplementedError:
                    continue
                self.assertFalse(np.any(v), name)
                tried.append(name)
        self.assertGreaterEqual(len(tried), 10, tried)

    def test_create(self):
        r = self.create()
        a, b = pl.read_gguf(self.model), pl.read_gguf(self.folder + '/model.gguf')
        self.assertEqual([(n, t['pos'], t['bytes'], t['type'], t['dims']) for n, t in a.items()], [(n, t['pos'], t['bytes'], t['type'], t['dims']) for n, t in b.items()])
        self.assertEqual(os.path.getsize(self.model), os.path.getsize(self.folder + '/model.gguf'))
        self.assertEqual(len(r['empty']), 2 + 4 * LAYERS)
        for n, t in b.items():
            x = pl.on_disk(t, 0, t['bytes'])
            self.assertEqual(x, pl.mark(n) + bytes(len(x) - 32) if n in r['empty'] else self.bytes[n][2], n)
        self.assertEqual(sorted(os.listdir(self.folder)), ['model.gguf', 'model.skeleton.json'])
        if sys.platform == 'linux':
            self.assertLess(r['disk'], os.path.getsize(self.model) - sum(r['empty'].values()) + 8192 * (len(r['empty']) + 4))       # really sparse
        self.create()                                    # over a skeleton of its own: allowed

    def test_refusals(self):
        c = pl.create_skeleton
        self.refuses('not found', c, self.p + '/no.gguf', self.folder)
        self.refuses('full path', c, self.model, 'x')
        self.refuses('of the real model itself', c, self.model, self.p)
        self.refuses('Does not exist in this model: blk.99.x', c, self.model, self.folder, ['blk.99.x'])
        self.refuses('must be positive', c, self.model, self.folder, limit_mb=0)
        self.refuses('Invalid number', c, self.model, self.folder, limit_mb='x')
        self.refuses('nothing would be empty', c, self.model, self.folder, limit_mb=9999)
        with patch.object(pl.shutil, 'disk_usage', lambda x: type('U', (), {'free': 10})):
            self.refuses('Not enough disk space', c, self.model, self.folder, limit_mb=.05)
        self.assertFalse(os.path.exists(self.folder))
        self.create()
        self.refuses('is a skeleton, not the real model', c, self.folder + '/model.gguf', self.p + '/other', limit_mb=.05)
        shutil.copyfile(self.model, self.folder + '/model.gguf')                      # recorded there, but someone put the whole model in its place
        self.refuses('is not a skeleton', c, self.model, self.folder, limit_mb=.05)
        open(self.p + '/text.gguf', 'w').write('hello')
        self.refuses('is not a GGUF', c, self.p + '/text.gguf', self.folder)
        open(self.p + '/cut.gguf', 'wb').write(open(self.model, 'rb').read(600))
        self.refuses('cut short', c, self.p + '/cut.gguf', self.folder)

    def test_another_model_is_never_replaced(self):
        self.create()
        for d in ('/real', '/skeleton'):
            os.makedirs(self.p + d, exist_ok=True)
            fake_engine.write_gguf(self.p + d + '/other.gguf', self.bytes)
        self.refuses('is not a skeleton', pl.create_skeleton, self.p + '/real/other.gguf', self.folder, limit_mb=.05)
        os.remove(self.folder + '/other.gguf')
        os.link(self.p + '/real/other.gguf', self.folder + '/other.gguf')             # the same file under another name
        self.refuses('of the real model itself', pl.create_skeleton, self.p + '/real/other.gguf', self.folder, limit_mb=.05)

    def test_failure_halfway_changes_nothing(self):
        self.create()
        before, calls = {f: open(self.folder + '/' + f, 'rb').read() for f in os.listdir(self.folder)}, []

        def fail(step, percent):
            calls.append(percent)
            if percent > 40:
                raise OSError('disk error')
        with self.assertRaises(OSError):
            self.create(progress=fail)
        self.assertEqual({f: open(self.folder + '/' + f, 'rb').read() for f in os.listdir(self.folder)}, before)

    def test_split_model(self):
        names = list(self.bytes)
        for i, part in enumerate((names[:20], names[20:])):
            fake_engine.write_gguf(f'{self.p}/s-0000{i + 1}-of-00002.gguf', {n: self.bytes[n] for n in part})
        r = pl.create_skeleton(self.p + '/s-00001-of-00002.gguf', self.folder, limit_mb=.05)
        self.assertEqual((r['files'], len(r['empty'])), (['s-00001-of-00002.gguf', 's-00002-of-00002.gguf'], 2 + 5 * LAYERS))
        os.remove(self.p + '/s-00002-of-00002.gguf')
        self.refuses('found 1 of 2', pl.create_skeleton, self.p + '/s-00001-of-00002.gguf', self.p + '/x')

    def test_choose(self):
        v = ['token_embd.weight', 'blk.0.a.weight', 'blk.1.a.weight', 'blk.1.b.weight', 'blk.12.a.weight']
        for q, r in ((((1, 12), None, False), v[2:]), (('1', 'b', False), [v[3]]), ((None, 'a', False), [v[1], v[2], v[4]]), ((None, v[0], False), [v[0]]), ((None, None, True), v)):
            self.assertEqual(pl.choose(v, *q), r)
        self.refuses('Say what', pl.choose, v, None, None, False)
        self.refuses('No part', pl.choose, v, 7, None, False)
        self.refuses('Layers are numbers', pl.choose, v, ('x', 2), None, False)


class Layers(Base):
    def test_move_and_measure(self):
        p = self.serve(movable=4)
        size = sum(t['bytes'] for n, t in p.engine().tensors.items() if n.startswith('blk.7.'))
        self.assertTrue(p.measure()['same'] is None)
        r = p.set_layers(5)
        self.assertEqual((r['from'], r['to']), (8, 5))
        if self.machine:
            self.assertEqual(r['vram'], -3 * size)
        st = p.state()
        self.assertEqual([(c, a > 0, b > 0) for c, a, b in st['control']['layers']], [(4, True, False), (5, False, True), (6, False, True), (7, False, True)])
        self.assertEqual((p.measure()['same'], p.measurements()[1]['layers'], st['hidden'], st['problem']), (True, 5, 0, ''))
        self.assertEqual(p.set_layers(8)['to'], 8)
        for bad in (3, 9, '5', None):
            self.refuses('between 4 and 8', p.set_layers, bad)
        p.forget(p.measurements()[0]['id'])
        self.assertEqual([m['same'] for m in p.measurements()], [None])
        p.forget()
        self.assertEqual(p.measurements(), [])
        json.dumps(st)

    def test_no_engine_and_no_control(self):
        p = pl.PartialLoad(data=self.p + '/data')
        with patch.object(pl, 'find_engine', lambda: None):
            self.assertIsNone(p.state()['engine'])
            self.refuses('No running engine', p.measure)
        p = self.serve(control=False)
        self.assertEqual((p.state()['control'], p.state()['engine']['folder']), (None, False))
        for fn in (lambda: p.set_layers(5), p.record, p.discard_recording):
            self.refuses('does not have memory control', fn)

    def scripted(self, states, **k):
        """set_layers against a list of status answers, with a clock that runs by itself."""
        p, clock, asked = pl.PartialLoad(data=self.p + '/data'), [0.], []
        it = iter(states)
        last = [None]

        def status(_):
            last[0] = next(it, last[0])
            return last[0]
        e = type('E', (), {'control': 'c', 'alive': lambda s: k.get('alive', True)})()
        with patch.object(p, '_controlled', lambda: (e, status(0))), patch.object(pl, 'status_of', status), patch.object(pl, 'ask', lambda c, n, v: asked.append(v)), \
                patch.object(pl.time, 'monotonic', lambda: clock[0]), patch.object(pl.time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + k.get('step', s))):
            try:
                return p.set_layers(5), asked
            except pl.Problem as x:
                return str(x), asked

    def test_engine_that_refuses_dies_or_is_slow(self):
        st = lambda applied, error='', target=5: {'target': target, 'applied': applied, 'min': 4, 'max': 8, 'error': error, 'layers': []}
        text, asked = self.scripted([st(8), st(7), st(7, 'not enough memory')])
        self.assertIn('did not do it: not enough memory. It stayed with 7 layers', text)
        self.assertEqual(asked, [5, 7])                  # the request goes back: the engine does not keep trying afterwards
        text, asked = self.scripted([st(8)] * 3, alive=False)
        self.assertIn('went down', text)
        self.assertEqual(asked, [5])
        self.assertIn('did not answer in 120 s', self.scripted([st(8)])[0])
        old = 'cannot start the trace'                   # an error from before the request is not an answer to it
        self.assertEqual(self.scripted([st(8, old), st(8, old), st(7, old), st(6, old), st(5, old)])[0]['to'], 5)
        self.assertEqual(self.scripted([st(8), st(8), st(7), st(7), st(6), st(6), st(5)], step=60)[0]['to'], 5)       # 120 s per layer: slow, but it moves

    def test_status_half_written(self):
        os.makedirs(self.control)
        for text in ('', 'target 8\napp', 'target 8\napplied 8\nmin 4\nmax 8\nlayer 4 vram', 'target x\napplied 1\nmin 1\nmax 1\n'):
            with open(self.control + '/status', 'w') as f:
                f.write(text)
            self.assertIsNone(pl.status_of(self.control))


class Experts(Base):
    def ask(self, text):
        q = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': text}], 'max_tokens': 20}).encode())
        urllib.request.urlopen(q, timeout=60).close()

    def test_record_save_analyze(self):
        p = self.serve()
        self.refuses('no recording to save', p.save_recording, 'x')
        p.record()
        self.assertEqual(p.state()['control']['trace'], 'on')
        for t in ('one two three', 'four five six seven', 'eight nine'):
            self.ask(t)
        self.refuses('Give it a name', p.save_recording, ' / ')
        self.assertEqual(p.save_recording('../my use'), 'my_use')                     # saving stops the recording by itself
        self.assertEqual((p.state()['control']['trace'], pl.trace_files(self.control)), ('off', []))
        self.refuses('has not been analyzed', p.analysis, 'my_use')
        for bad, text in ((dict(sizes=['x']), 'must be numbers'), (dict(sizes=[0]), 'must be positive'), (dict(read_ms=-1), 'must be positive'), (dict(sizes=[]), 'must be positive')):
            self.refuses(text, p.analyze, 'my_use', **bad)
        a = p.analyze('my_use', (8, 16), '0.5')
        self.assertEqual((a['requests'], a['tokens']['prompt'], a['tokens']['generated'], a['layers'], a['experts'], a['top_k']), (3, 9, 60, LAYERS, 64, 8))
        self.assertEqual(a['expert_bytes'], sum(len(self.bytes[f'blk.0.ffn_{x}_exps.weight'][2]) for x in ('down', 'gate', 'up')) // 64)
        self.assertIn('read_ms_per_token', a['cache'][0]['rules']['lru'])
        # the same shares, counted here one by one
        t = expert_usage.Trace(self.p + '/data/recordings/my_use/trace.bin')
        top = total = 0
        every = np.concatenate([t.routes(i) for i in range(len(t.passes))], axis=1)
        for c in range(LAYERS):
            n = np.sort(np.bincount(every[c].ravel(), minlength=64))[::-1]
            top, total = top + n[:16].sum(), total + n.sum()
        t.data.close()
        self.assertAlmostEqual(a['concentration']['total']['16'], top / total, 4)
        self.assertGreater(a['concentration']['total']['16'], a['concentration']['uniform']['16'])
        p.record()
        self.ask('ten')
        p.record(False)
        self.assertGreater(p.state()['unsaved'], 0)
        with patch.object(pl.shutil, 'copyfile', side_effect=OSError('disk error')), self.assertRaises(OSError):
            p.save_recording('my use')
        self.assertGreater(p.state()['unsaved'], 0)      # a failed copy loses nothing
        self.assertEqual(p.save_recording('my use'), 'my_use-2')
        p.delete_recording('my_use')
        self.assertEqual([r['name'] for r in p.recordings()], ['my_use-2'])
        for bad in ('..', '', 'a/b', 'nothing'):
            self.refuses('not found', p.delete_recording, bad)
        p.record()
        p.discard_recording()
        self.assertIsNone(p.state()['unsaved'])

    def test_labelled_workload(self):
        p = self.serve()
        with open(self.p + '/prompts.json', 'w') as f:
            json.dump([{'label': x, 'prompt': f'{x} {i}', 'max_tokens': 12} for x in ('law', 'code') for i in range(4)], f)
        r = subprocess.run([sys.executable, HERE + '/expert_load.py', '--url', f'http://127.0.0.1:{self.port}', '--control', self.control, '--prompts', self.p + '/prompts.json'], capture_output=True, text=True)
        self.assertEqual((r.returncode, 'warning' in r.stdout), (0, False), r.stdout + r.stderr)
        a = p.analyze(p.save_recording('labels'), (8,))
        self.assertEqual((a['labelled'], {k: v['requests'] for k, v in a['groups'].items()}), (True, {'law': 4, 'code': 4}))
        out = subprocess.run([sys.executable, HERE + '/expert_usage.py', self.p + '/data/recordings/labels/trace.bin', '--gguf', self.model], capture_output=True, text=True)
        self.assertIn('8 requests', out.stdout, out.stderr)


class Skeleton(Base):
    def test_whole_cycle(self):
        p = self.serve()
        whole = p.measure()['text']
        self.refuses('did not load a skeleton', p.pull, everything=True)
        c = p.converted(.05)
        self.assertEqual((c['stay_real'], c['from_file']), ([f'blk.{i}.attn_k.weight' for i in range(LAYERS)], ['per_layer_token_embd.weight']))
        p.create_skeleton(self.model, self.folder, c['stay_real'], .05)

        p = self.serve(self.folder + '/model.gguf')
        s = p.state()['skeleton']
        self.assertEqual((s['full'], s['total'], s['layers'], s['converted'], s['replaced'], s['problem']), (0, 2 + 4 * LAYERS, LAYERS, 0, False, ''))
        self.assertEqual(p.state()['engine']['path'], os.path.realpath(self.model))
        m = p.measure()
        self.assertEqual((m['same'], m['full']), (False, [0, 34]))                    # same model, other text
        self.refuses('only works with the whole model', p.converted)
        self.assertEqual(p.empty(everything=True)['parts'], 0)

        self.assertEqual(p.pull(layers=(1, 2))['parts'], 8)
        for i in range(LAYERS):
            n = f'blk.{i}.ffn_down_exps.weight'
            self.assertEqual(self.in_memory(p, n), self.bytes[n][2] if i in (1, 2) else pl.mark(n) + bytes(len(self.bytes[n][2]) - 32), n)
        again = pl.PartialLoad(data=self.p + '/data')     # another run of partial-load finds the same state by itself
        again.ready()
        self.addCleanup(again.engine().memory.f.close)
        self.assertEqual(again.state()['skeleton']['types'], p.state()['skeleton']['types'])
        self.assertEqual(again.state()['skeleton']['full'], 8)

        self.assertEqual(p.pull(everything=True)['parts'], 26)
        self.assertEqual((p.state()['skeleton']['full'], p.measure()['text']), (34, whole))                    # everything back: the answer of the whole model
        t = pl.read_gguf(self.folder + '/model.gguf')['per_layer_token_embd.weight']
        self.assertEqual(pl.on_disk(t, 0, t['bytes']), self.bytes['per_layer_token_embd.weight'][2])
        self.assertEqual(p.pull(everything=True)['parts'], 0)

        self.assertEqual(p.empty(layers=5, type='attn_output')['parts'], 1)
        n = 'blk.5.attn_output.weight'
        self.assertEqual(self.in_memory(p, n), pl.mark(n) + bytes(len(self.bytes[n][2]) - 32))
        self.assertFalse(p.measure()['same'])
        p.pull(layers='5')
        self.assertTrue(p.measure()['same'])

        p = self.serve(self.folder + '/model.gguf')      # restarted: what was on the GPU is empty again, what lives in the file is still full
        s = p.state()['skeleton']
        self.assertEqual((s['full'], [x[1] for x in s['outer'] if not x[3]]), (1, [True]))
        p.empty(type='per_layer_token_embd.weight')
        self.assertEqual(pl.on_disk(t, 0, t['bytes']), pl.mark('per_layer_token_embd.weight') + bytes(t['bytes'] - 32))
        with open(self.model, 'rb') as f:
            self.assertEqual(f.read(), self.untouched)

    def setUp(self):
        super().setUp()
        with open(self.model, 'rb') as f:
            self.untouched = f.read()

    def test_without_the_list_of_converted(self):
        p = self.serve()
        whole = p.measure()['text']
        self.create(stay_real=[])
        p = self.serve(self.folder + '/model.gguf')
        self.assertEqual(p.state()['skeleton']['converted'], LAYERS)                  # the page warns
        p.pull(everything=True)
        self.assertNotEqual(p.measure()['text'], whole)

    def test_interrupted_pull(self):
        self.create()
        p, n = self.serve(self.folder + '/model.gguf'), 'token_embd.weight'
        write = pl.Memory.write

        def half(memory, at, data):
            write(memory, at, data[:len(data) // 2])
            raise OSError('went away')
        with patch.object(pl.Memory, 'write', half), self.assertRaises(OSError):
            p.pull(type=n)
        self.assertNotEqual(self.in_memory(p, n)[32:], bytes(len(self.bytes[n][2]) - 32))
        self.assertFalse(p.engine().full()[n])           # half full still counts as empty, also for the next run
        self.assertEqual(p.engine().locate(pl.gpu_maps(p.engine().pid))[n], p.engine().at[n])
        p.pull(type=n)
        self.assertEqual(self.in_memory(p, n), self.bytes[n][2])

    def test_real_model_missing_or_different(self):
        self.create()
        p = self.serve(self.folder + '/model.gguf')
        os.rename(self.model, self.model + '.away')
        self.assertIn('Could not find the real model', p.state()['skeleton']['problem'])
        self.refuses('Could not find the real model', p.pull, everything=True)
        fake_engine.make_model(self.model, LAYERS + 1)
        p.engine()._real = None
        with open(self.model, 'r+b') as f:               # same names, another size
            f.truncate(os.path.getsize(self.model) // 2)
        self.refuses('does not match the skeleton', p.pull, everything=True)
        os.replace(self.model + '.away', self.model)
        p.engine()._real = None
        self.assertEqual(p.pull(layers=0)['parts'], 4)

    def test_skeleton_created_again(self):
        self.create()
        p = self.serve(self.folder + '/model.gguf')
        self.assertFalse(p.state()['skeleton']['replaced'])
        r = pl.read_json(self.folder + '/model.skeleton.json')
        p.engine().skeleton = dict(r, created=time.time() + 60)
        self.assertTrue(p.state()['skeleton']['replaced'])
        self.refuses('Restart the engine', p.pull, everything=True)

    def test_movable_layers_cannot_be_seen(self):
        p = self.serve(movable=2)
        self.assertEqual(p.converted(.05)['stay_real'], [f'blk.{i}.attn_k.weight' for i in range(LAYERS)])     # out of sight is not converted
        self.create()
        p = self.serve(self.folder + '/model.gguf', movable=2)
        s = p.state()['skeleton']
        self.assertEqual((s['total'], s['converted']), (2 + 4 * (LAYERS - 2), 0))
        self.assertEqual([s['types']['attn_output'][i] for i in range(LAYERS)], [False] * (LAYERS - 2) + [None] * 2)
        self.refuses('No part', p.pull, layers=LAYERS - 1)


class Server(Base):
    def call(self, route, q=None, key=True, host=None, method='POST', path=None):
        h = {'Content-Type': 'application/json', **({'X-Key': self.key} if key else {}), **({'Host': host} if host else {})}
        r = urllib.request.Request(f'http://127.0.0.1:{self.page}{path or "/api/" + route}', json.dumps(q or {}).encode() if method == 'POST' else None, h, method=method)
        try:
            with urllib.request.urlopen(r, timeout=60) as x:
                body = x.read()
                return x.status, json.loads(body) if method == 'POST' else body
        except urllib.error.HTTPError as x:
            with x:
                return x.code, x.read().decode()

    def job(self, route, **q):
        code, a = self.call(route, q)
        self.assertEqual(code, 200, a)
        until(lambda: not self.call('state')[1]['job']['running'])
        return self.call('state')[1]

    def test_page_and_routes(self):
        self.serve(movable=2)
        self.page = free_port()
        a = [sys.executable, HERE + '/server.py', '--port', str(self.page), '--data', self.p + '/data']
        s = subprocess.Popen(a + (['--machine', self.p + '/machine'] if self.machine else []), stdout=subprocess.PIPE, text=True)
        self.addCleanup(s.stdout.close)
        self.addCleanup(s.wait)
        self.addCleanup(s.kill)
        line = s.stdout.readline()
        self.assertIn('partial-load on http://127.0.0.1:', line)
        self.key = line.strip().split('#')[1]
        self.assertIn(b'<title>partial-load</title>', self.call('', method='GET', path='/')[1])
        self.assertEqual(self.call('', method='GET', path='/server.py')[0], 404)
        self.assertEqual([self.call('state', key=False)[0], self.call('state', host='evil.example')[0], self.call('nothing')[0]], [403, 403, 404])
        until(lambda: not self.call('state')[1]['engine']['loading'])
        self.assertIn('From 8 to 6 layers', self.job('layers', layers=6)['job']['result'])
        self.assertIn('between 6 and 8', self.job('layers', layers=2)['job']['error'])
        self.assertIn('tokens per second', self.job('measure')['job']['result'])
        self.call('record', {'on': 1})
        self.job('measure')
        st = self.job('save', name='first', sizes=['8', '16'], read_ms='')
        self.assertEqual((st['job']['error'], st['job']['name'], st['recordings'][0]['analyzed']), ('', 'first', True))
        self.assertEqual(self.call('analysis', {'name': 'first'})[1]['requests'], 1)
        stay = self.call('converted', {'limit_mb': '0.05'})[1]['stay_real']
        st = self.job('create', model=self.model, folder=self.folder, stay_real='\n'.join(stay), limit_mb='0.05')
        self.assertIn('Skeleton ready', st['job']['result'], st['job'])
        self.serve(self.folder + '/model.gguf')
        until(lambda: (lambda e: e and e['url'].endswith(str(self.port)) and not e['loading'])(self.call('state')[1]['engine']))
        self.assertEqual(self.job('pull', layers=['0', '1'])['skeleton']['full'], 8)
        self.assertEqual(self.job('empty', everything=True)['skeleton']['full'], 0)
        self.assertEqual(self.call('pull')[0], 200)
        until(lambda: 'Say what' in self.call('state')[1]['job']['error'])


if sys.platform == 'linux':
    class RealLayers(Layers):
        """The same tests with the real /proc and the memory of a real process."""
        machine = False

        def test_paths_relative_to_the_folder_of_the_engine(self):
            p = self.serve('model.gguf', movable=2, folder=self.p)
            self.assertEqual((p.state()['engine']['path'], p.engine().control), (self.model, pl.inside(p.engine().pid, self.control)))
            self.assertEqual(p.set_layers(6)['to'], 6)

        def test_name_of_a_model_in_place_of_a_path(self):
            p = self.serve()
            with patch.object(pl, 'argument', lambda a, *n: 'some-model-q4' if '--model' in n else None):
                self.refuses('Could not find the file of the model some-model-q4', pl.model_of, p.engine().pid, [])
            with open(self.model, 'rb'):                 # an engine that has the file open is enough
                self.assertEqual(pl.model_of(os.getpid(), ['gufo', '--model', 'some-model-q4']), self.model)

    class RealSkeleton(Skeleton):
        machine = False

    class RealServer(Server):
        machine = False


if __name__ == '__main__':
    unittest.main()
