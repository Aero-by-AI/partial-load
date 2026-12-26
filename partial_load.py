#!/usr/bin/env python3
"""partial-load: decide how much of a model is really loaded, while the engine runs.

1. Layers: send the last layers from VRAM to system memory and bring them back.
2. Experts: record which experts the model picks and see how few of them do the work.
3. Skeleton: start the engine from an almost empty copy of the model and pull in only the weights you want.

    import partial_load
    p = partial_load.PartialLoad()          # finds the engine by itself, through its process (Linux, usually as root)
    p.pull(layers=(0, 7))

1 and 2 need the engine patch in engine/. 3 does not: it writes to the memory of the process through /proc/PID/mem.
"""
import contextlib
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from expert_usage import expert_bytes_from_gguf, measure_disk

HERE = os.path.dirname(os.path.abspath(__file__))
PROC, DRM = '/proc', '/sys/class/drm'            # use_machine() swaps them for the folder of the fake engine
CHUNK = 64 << 20
# GGUF type number: (name, numbers per block, bytes per block)
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20), 6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 10: ('Q2_K', 256, 84),
         11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 20: ('IQ4_NL', 32, 18), 23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1),
         25: ('I16', 1, 2), 26: ('I32', 1, 4), 27: ('I64', 1, 8), 28: ('F64', 1, 8), 30: ('BF16', 1, 2)}
CAN_BE_EMPTY = {'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_NL', 'IQ4_XS'}      # mark() is worth zero in all of these
QUESTION = 'Explain in detail how a steam engine works, from the boiler to the wheels of the locomotive.'


class Problem(Exception):
    """A refusal with a message for the person."""


def use_machine(folder):
    """Reads `folder`/proc and `folder`/drm in place of the real ones: how the fake engine is seen."""
    global PROC, DRM
    PROC, DRM = os.path.join(folder, 'proc'), os.path.join(folder, 'drm')


# ---------------------------------------------------------------- small files

def patient(fn, *a, **k):
    """Windows refuses for an instant a file that the other side has open."""
    for _ in range(200):
        try:
            return fn(*a, **k)
        except PermissionError:
            if os.name != 'nt':
                raise
            time.sleep(.005)
    return fn(*a, **k)


def read_json(path, missing=None):
    try:
        with patient(open, path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return missing


def write_json(path, data):
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    patient(os.replace, path + '.tmp', path)


def first_folder(path):
    while not os.path.isdir(path):
        path = os.path.dirname(path)
    return path


def need_space(where, size, what):
    free = shutil.disk_usage(first_folder(where)).free
    if free < size:
        raise Problem(f'Not enough disk space: {what} {size / 2**20:.0f} MB and {free / 2**20:.0f} MB are free.')


# ---------------------------------------------------------------- GGUF

def read_gguf(path):
    """{tensor name: {dims, type, file, pos, bytes}}"""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        def take(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

        def text():
            return f.read(take('Q')[0]).decode('utf-8', 'replace')

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                item, n = take('IQ')
                if item in sizes:
                    return f.seek(n * sizes[item], 1) and None
                for _ in range(n):
                    value(item)
                return None
            return f.read(sizes[kind])

        try:
            if f.read(4) != b'GGUF':
                raise Problem(f'{path} is not a GGUF file.')
            _, n_tensor, n_meta = take('IQQ')
            align, found = 32, []
            for _ in range(n_meta):
                key, kind = text(), take('I')[0]
                v = value(kind)
                if key == 'general.alignment':
                    align = struct.unpack('<I', v)[0]
            for _ in range(n_tensor):
                name = text()
                dims = list(take(f'{take("I")[0]}Q'))
                found.append((name, dims, *take('IQ')))
        except (struct.error, KeyError):
            raise Problem(f'{path}: the header is cut short or damaged.') from None
        base, total = (f.tell() + align - 1) // align * align, os.fstat(f.fileno()).st_size
    ends, tensors = sorted(t[3] for t in found) + [total - base], {}
    for name, dims, kind, offset in found:
        label, per, size = TYPES.get(kind, (str(kind), 0, 0))
        n = 1
        for d in dims:
            n *= d
        tensors[name] = {'dims': dims, 'type': label, 'file': path, 'pos': base + offset, 'bytes': n // per * size if per else min(e for e in ends if e > offset) - offset}
    return tensors


def model_files(path):
    """Every part of a split model, or the file itself."""
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', path)
    v = sorted(glob.glob(f'{glob.escape(m[1])}-*-of-{m[2]}.gguf')) if m else [path]
    if not v or not all(os.path.isfile(x) for x in v):
        raise Problem(f'File not found: {path}')
    if m and len(v) != int(m[2]):
        raise Problem(f'Parts of the model are missing: found {len(v)} of {int(m[2])}.')
    return v


def on_disk(t, pos, n):
    with open(t['file'], 'rb') as f:
        f.seek(t['pos'] + pos)
        return f.read(n)


def split_name(name):
    """(layer, type) of blk.LAYER.TYPE.weight, or (None, name)."""
    m = re.match(r'blk\.(\d+)\.(.+)$', name)
    return (int(m[1]), re.sub(r'\.weight$', '', m[2])) if m else (None, name)


# ---------------------------------------------------------------- the engine's process

def args_of(pid):
    with open(f'{PROC}/{pid}/cmdline', 'rb') as f:
        return f.read().decode('utf-8', 'replace').split('\0')


def argument(args, *names):
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args):
            return args[i + 1]
        if a.partition('=')[0] in names and '=' in a:
            return a.partition('=')[2]
    return None


def start_of(pid):
    """When the process started, in ticks since the boot, or None if it is gone: with the pid, it names one run of the engine."""
    try:
        with open(f'{PROC}/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def started_at(ticks):
    """The same instant as a clock time."""
    with open(PROC + '/stat') as f:
        boot = next(int(line.split()[1]) for line in f if line.startswith('btime'))
    return boot + int(ticks) / (os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100)


def gpu_maps(pid):
    """[(start, end)] of the GPU memory mapped in the process."""
    v = []
    with open(f'{PROC}/{pid}/maps') as f:
        for line in f:
            p = line.split(None, 5)
            if len(p) == 6 and p[1].startswith('rw') and '/dev/dri/' in p[5]:
                v.append(tuple(int(x, 16) for x in p[0].split('-')))
    return v


def find_engine():
    """The pid of the running Gufo with the most GPU memory blocks, or None."""
    best = []
    for folder in glob.glob(PROC + '/[0-9]*'):
        pid = int(os.path.basename(folder))
        with contextlib.suppress(OSError, ValueError):
            a = args_of(pid)
            if start_of(pid) and argument(a, '--model', '-m') and ('gufo' in os.path.basename(a[0]) or any(x.endswith('fake_engine.py') for x in a[1:3])):
                best.append((len(gpu_maps(pid)), pid))
    return max(best)[1] if best else None


def inside(pid, path):
    """A path as the engine sees it, also when it runs in a container."""
    p = f'{PROC}/{pid}/root{path}'
    return p if os.path.exists(p) else path


def absolute(pid, path):
    """A path given to the engine relative to the folder it was started in."""
    if not os.path.isabs(path):
        with contextlib.suppress(OSError):
            return os.path.normpath(os.path.join(os.readlink(f'{PROC}/{pid}/cwd'), path))
    return path


def mounts(pid):
    plain = lambda x: re.sub(r'\\(\d{3})', lambda m: chr(int(m[1], 8)), x)
    with open(f'{PROC}/{pid}/mountinfo') as f:
        return [(c[2], plain(c[3]), plain(c[4])) for c in (line.split() for line in f)]


def outside(pid, path):
    """The same file by its path outside the container, or '' if there is no way to know."""
    under = lambda x, p: x == p or x.startswith(p.rstrip('/') + '/')
    options = [path]
    with contextlib.suppress(OSError, ValueError, IndexError):
        device, root, point = max((m for m in mounts(pid) if under(path, m[2])), key=lambda m: len(m[2]))
        real = os.path.normpath(root.rstrip('/') + '/' + os.path.relpath(path, point))
        options += [os.path.normpath(p.rstrip('/') + '/' + os.path.relpath(real, r)) for d, r, p in mounts('self') if d == device and under(real, r)]
    for o in options:
        with contextlib.suppress(OSError):
            if os.path.samefile(o, inside(pid, path)):
                return o
    return ''


def model_of(pid, args):
    """The path of the model as the engine sees it. A name such as `qwen4-35b-a3b-q4` on the command line is looked up among the files it has open."""
    model = argument(args, '--model', '-m')
    if not model:
        raise Problem(f'Process {pid} has no --model on its command line.')
    path = absolute(pid, model)
    if os.path.isfile(inside(pid, path)):
        return path
    used = set()
    with contextlib.suppress(OSError):
        with open(f'{PROC}/{pid}/maps') as f:
            used |= {p[5] for p in (line.rstrip('\n').split(None, 5) for line in f) if len(p) == 6}
    for f in glob.glob(f'{PROC}/{pid}/fd/*'):
        with contextlib.suppress(OSError):
            used.add(os.readlink(f))
    used = sorted(p for p in used if p.endswith('.gguf') and os.path.isfile(inside(pid, p)))
    if not used:
        raise Problem(f'Could not find the file of the model {model}. Start the engine with the full path of the .gguf file.')
    return used[0]


def to_page(at, n):
    """How much fits in one request: up to the next 4 KB boundary, and from there on pieces that start on it.
    amdgpu copies 4 KB at a time straight from the address asked for, without checking whether the block of video memory ends halfway: what goes past the end lands in the neighboring tensor."""
    return min(n, -at % 4096 or CHUNK)


class Memory:
    """The memory of the engine's process, read and written through /proc/PID/mem."""

    def __init__(self, pid):
        try:
            self.f = open(f'{PROC}/{pid}/mem', 'r+b', buffering=0)
        except PermissionError:
            raise Problem('No permission to read the memory of the engine: run partial-load with sudo.') from None
        self.lock = threading.Lock()

    def read(self, at, n):
        parts = []
        with self.lock:
            self.f.seek(at)
            while n:
                b = self.f.read(to_page(at, n))
                if not b:
                    raise OSError(f'short read at {at:#x}')
                parts.append(b)
                at, n = at + len(b), n - len(b)
        return b''.join(parts)

    def write(self, at, data):
        data = memoryview(data)
        with self.lock:
            self.f.seek(at)
            while len(data):
                n = self.f.write(data[:to_page(at, len(data))])
                at, data = at + n, data[n:]


# ---------------------------------------------------------------- memory left

def vram():
    """[used, total] of the card with the most VRAM, in bytes, or None."""
    v = []
    for c in glob.glob(DRM + '/card*/device/mem_info_vram_total'):
        with contextlib.suppress(OSError, ValueError):
            with patient(open, c) as f, patient(open, c.replace('_total', '_used')) as g:
                v.append((int(f.read()), int(g.read())))
    return [max(v)[1], max(v)[0]] if v else None


def ram():
    """[available, total] in bytes, or None."""
    try:
        with open(PROC + '/meminfo') as f:
            d = dict(line.split(':', 1) for line in f if line.startswith('Mem'))
        return [int(d[k].split()[0]) << 10 for k in ('MemAvailable', 'MemTotal')]
    except (OSError, KeyError, ValueError):
        return None


# ---------------------------------------------------------------- the engine's control folder

def control_of(pid):
    """The folder in GUFO_RESIDENCY_DIR, seen from here, or None."""
    try:
        with open(f'{PROC}/{pid}/environ', 'rb') as f:
            path = next((v[len(b'GUFO_RESIDENCY_DIR='):].decode() for v in f.read().split(b'\0') if v.startswith(b'GUFO_RESIDENCY_DIR=')), '')
    except OSError:
        return None
    return inside(pid, absolute(pid, path)) if path else None


def status_of(control):
    """The engine's status file, or None if there is none or it is not complete yet."""
    d = {'layers': [], 'error': ''}
    try:
        with patient(open, os.path.join(control or '', 'status'), encoding='utf-8', errors='replace') as f:
            for line in f.read().splitlines():
                k, _, v = line.partition(' ')
                if k == 'layer':
                    c = v.split()
                    d['layers'].append([int(c[0]), int(c[2]), int(c[4])])
                elif k:
                    d[k] = int(v) if v.strip().isdigit() else v.strip()
    except (OSError, ValueError, IndexError):
        return None
    return d if all(isinstance(d.get(k), int) for k in ('target', 'applied', 'min', 'max')) else None


def ask(control, name, value):
    try:
        with patient(open, os.path.join(control, name), 'w') as f:
            f.write(f'{value}\n')
    except OSError as e:
        raise Problem(f'Could not write to the control folder of the engine: {e.strerror}.') from None


def trace_files(control):
    """trace.bin and what the engine writes next to it (trace.bin.passes)."""
    a = os.path.join(control, 'trace.bin')
    return [a, *sorted(glob.glob(glob.escape(a) + '.*'))] if os.path.exists(a) else []


# ---------------------------------------------------------------- skeleton

def mark(name):
    """The 32 bytes at the start of an empty tensor. They name it, and they are zero wherever the scale of a block can fall, so the tensor counts as zero."""
    h = hashlib.sha256(name.encode()).digest()
    return b'\0' * 4 + h[:12] + b'\0' * 12 + h[12:16]


def record_path(first_file):
    return re.sub(r'\.gguf$', '', first_file) + '.skeleton.json'


def refuse_skeleton(path, tensors):
    for n, t in tensors.items():
        if t['type'] in CAN_BE_EMPTY and on_disk(t, 0, 32) == mark(n):
            raise Problem(f'{path} is a skeleton, not the real model ({n} is empty).')


def refuse_overwrite(files, folder):
    """Only a file that is a skeleton recorded in the folder may be replaced."""
    r = read_json(record_path(os.path.join(folder, os.path.basename(files[0])))) or {}
    for a in files:
        d = os.path.join(folder, os.path.basename(a))
        if not os.path.exists(d):
            continue
        if any(os.path.samefile(d, x) for x in files):
            raise Problem('The destination folder is the one of the real model itself. Choose another.')
        t = read_gguf(d)
        ours = [n for n in r.get('empty', {}) if n in t]
        if os.path.basename(a) not in r.get('files', []) or (ours and not any(on_disk(t[n], 0, 32) == mark(n) for n in ours)):
            raise Problem(f'{d} already exists and is not a skeleton. Choose another folder.')


def create_skeleton(model, folder, stay_real=(), limit_mb=1, progress=lambda step, pct: None):
    """Copies the model leaving its quantized tensors of `limit_mb` or more empty, as holes that take no disk.

    `stay_real`: the ones to copy in full, because the engine converts them while loading (PartialLoad.converted() finds them)."""
    if not os.path.isabs(model or '') or not os.path.isabs(folder or ''):
        raise Problem('Give the full path of the model and of the destination folder.')
    limit, stay_real, folder = limit_bytes(limit_mb), set(stay_real), os.path.normpath(folder)
    files = model_files(model)
    refuse_overwrite(files, folder)
    plans, empty, names = [], {}, set()
    for a in files:
        t = read_gguf(a)
        refuse_skeleton(a, t)
        names |= set(t)
        plans.append((a, min((x['pos'] for x in t.values()), default=os.path.getsize(a)), t))
        empty.update({n: x['bytes'] for n, x in t.items() if is_large(x, limit) and n not in stay_real})
    unknown = sorted(stay_real - names)
    if unknown:
        raise Problem(f'Does not exist in this model: {unknown[0]}' + (f' (and {len(unknown) - 1} more)' if len(unknown) > 1 else ''))
    if not empty:
        raise Problem('No tensor is above that limit: nothing would be empty.')
    total = sum(start + sum(x['bytes'] for n, x in t.items() if n not in empty) for _, start, t in plans)
    need_space(folder, total + 4096 * len(empty), 'the skeleton takes')
    os.makedirs(folder, exist_ok=True)
    owner, new, done, replaced = os.stat(files[0]), [], 0, 0
    record = record_path(os.path.join(folder, os.path.basename(files[0])))
    before = read_json(record)
    try:
        for a, start, t in plans:
            part = os.path.join(folder, os.path.basename(a)) + '.part'
            new.append(part)
            with open(a, 'rb') as f, open(part, 'wb') as g:
                g.truncate(os.path.getsize(a))
                for pos, n in [(0, start)] + [(x['pos'], x['bytes']) for name, x in t.items() if name not in empty]:
                    f.seek(pos)
                    g.seek(pos)
                    while n:
                        d = f.read(min(32 << 20, n))
                        if not d:
                            raise Problem(f'{a} ended too early.')
                        g.write(d)
                        n, done = n - len(d), done + len(d)
                        progress(f'writing {os.path.basename(a)}', int(99 * done / max(1, total)))
                for n, x in t.items():
                    if n in empty:
                        g.seek(x['pos'])
                        g.write(mark(n))
            if hasattr(os, 'chown'):                     # whoever can read the real model must be able to read the skeleton
                with contextlib.suppress(OSError):
                    os.chown(part, owner.st_uid, owner.st_gid)
        disk = sum(getattr(os.stat(p), 'st_blocks', os.path.getsize(p) / 512) * 512 for p in new)
        r = {'version': 1, 'created': time.time(), 'folder': folder, 'files': [os.path.basename(a) for a in files], 'real': [os.path.realpath(a) for a in files],
             'limit': limit, 'stay_real': sorted(stay_real), 'empty': empty, 'disk': int(disk)}
        write_json(record, r)                            # before the files: a crash halfway leaves the folder recognizable
        for p in new:
            patient(os.replace, p, p[:-5])
            replaced += 1
    except BaseException:
        if not replaced:                                 # nothing changed in the folder: the record goes back to what it was
            if before:
                write_json(record, before)
            elif os.path.exists(record):
                os.remove(record)
        raise
    finally:
        for p in new:
            if os.path.exists(p):
                os.remove(p)
    return r


def limit_bytes(mb):
    try:
        v = int(float(mb) * 2**20)
    except (TypeError, ValueError):
        raise Problem(f'Invalid number: {mb}') from None
    if v < 64:
        raise Problem('The size limit must be positive.')
    return v


def is_large(t, limit):
    return t['type'] in CAN_BE_EMPTY and t['bytes'] >= limit


def punch(f, pos, n):
    """Gives the space of an emptied tensor back to the disk. Where the file system cannot, writes zeros."""
    if sys.platform == 'linux':
        call = ctypes.CDLL(None, use_errno=True).fallocate
        call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        if call(f.fileno(), 3, pos, n) == 0:             # 3 = PUNCH_HOLE | KEEP_SIZE
            return
    f.seek(pos)
    while n:
        n -= f.write(bytes(min(CHUNK, n)))


# ---------------------------------------------------------------- one run of the engine

class Engine:
    def __init__(self, pid, url=None):
        self.pid, self.started, a = pid, start_of(pid), args_of(pid)
        self.model = model_of(pid, a)
        self.url = (url or f'http://127.0.0.1:{argument(a, "--port", "-p") or 8080}').rstrip('/')
        self.control, self.memory, self.tensors, self._real = control_of(pid), Memory(pid), {}, None
        seen = inside(pid, self.model)
        for part in model_files(seen):
            self.tensors.update(read_gguf(part))
        r = read_json(record_path(seen))
        self.skeleton = r if r and os.path.basename(self.model) in r['files'] and set(r['empty']) <= set(self.tensors) else None
        self.at, self.loading, self.view, self.looked = {}, True, None, 0
        self.look()

    def alive(self):
        return start_of(self.pid) == self.started

    def answers(self):
        try:
            urllib.request.urlopen(self.url + '/v1/models', timeout=2).close()
        except urllib.error.HTTPError:
            pass
        except OSError:
            return False
        return True

    def look(self):
        """Finds the address of each tensor. An engine may answer before it has loaded everything: only two equal looks in a row close the map."""
        ready, maps = self.answers(), gpu_maps(self.pid)
        self.at = self.locate(maps)
        view = (len(self.at), len(maps))
        self.loading, self.view, self.looked = not (ready and view == self.view), view if ready else None, time.time()

    def locate(self, maps):
        """{tensor: address}. Each tensor starts a block of its own; an empty one is known by its mark, a pulled one by the bytes of the real model."""
        starts, found = {}, {}
        for a, b in maps:
            with contextlib.suppress(OSError):
                starts.setdefault(self.memory.read(a, 32), []).append((a, b))
        empty = self.skeleton['empty'] if self.skeleton else {}
        real = {}
        with contextlib.suppress(Problem):
            real = self.real() if empty else {}
        for name, t in self.tensors.items():
            if t['bytes'] < 32:
                continue
            here = [a for a, b in starts.get(mark(name), []) if b - a >= t['bytes']] if name in empty else []
            source = real.get(name) if name in empty else t
            if not here and source:
                here = [a for a, b in starts.get(on_disk(source, 0, 32), []) if b - a >= t['bytes'] and self.same(source, a)]
            if len(here) == 1:                           # two blocks with the same content: no way to tell which is which
                found[name] = here[0]
        return found

    def same(self, t, at):
        for pos in (0, t['bytes'] // 2, max(0, t['bytes'] - 4096)):
            n = min(4096, t['bytes'] - pos)
            try:
                if self.memory.read(at + pos, n) != on_disk(t, pos, n):
                    return False
            except OSError:
                return False
        return True

    def movable(self):
        return {c[0] for c in (status_of(self.control) or {'layers': []})['layers']}

    def missing(self, limit):
        """Large tensors that are not raw on the GPU: (converted while loading, read from the file when needed, of movable layers, which cannot be seen)."""
        movable = self.movable()
        gone = [n for n, t in self.tensors.items() if is_large(t, limit) and n not in self.at]
        fixed = {split_name(n)[1] for n in gone if split_name(n)[0] not in movable}       # a type also missing from the fixed layers: that is conversion
        converted = [n for n in gone if split_name(n)[0] is not None and (split_name(n)[0] not in movable or split_name(n)[1] in fixed)]
        from_file = [n for n in gone if split_name(n)[0] is None]
        return converted, from_file, sorted(set(gone) - set(converted) - set(from_file))

    # ---- skeleton

    def real(self):
        """The tensors of the real model, checked one by one against the skeleton."""
        for a in self.skeleton['real']:
            if not os.path.exists(a):
                raise Problem(f'Could not find the real model of this skeleton: {a}')
        if self._real is None:
            t = {}
            for a in self.skeleton['real']:
                p = read_gguf(a)
                refuse_skeleton(a, p)
                t.update(p)
            for n in self.skeleton['empty']:
                if n not in t or any(t[n][k] != self.tensors[n][k] for k in ('type', 'dims', 'bytes')) or t[n]['pos'] + t[n]['bytes'] > os.path.getsize(t[n]['file']):
                    raise Problem(f'The real model does not match the skeleton ({n}).')
            self._real = t
        return self._real

    def replaced(self):
        """The skeleton was created again after this engine started: the engine uses a file that is no longer in the folder."""
        return self.skeleton['created'] > started_at(self.started) + 2

    def full(self):
        """{part: is it full?} of the parts that can be pulled: the ones on the GPU and the ones outside the layers, which the engine reads from the file."""
        v = {}
        for n in self.skeleton['empty']:
            if n in self.at:
                v[n] = self.memory.read(self.at[n], 32) != mark(n)
            elif split_name(n)[0] is None:
                v[n] = on_disk(self.tensors[n], 0, 32) != mark(n)
        return v

    def file_to_write(self, name):
        """The skeleton file by a path that can be written: the one inside a container is often read-only."""
        seen = self.tensors[name]['file']
        a = os.path.join(self.skeleton['folder'], os.path.basename(seen))
        with contextlib.suppress(OSError):
            if os.path.samefile(a, seen):
                return a
        a = outside(self.pid, os.path.join(os.path.dirname(self.model), os.path.basename(seen)))
        if not a:
            raise Problem(f'The skeleton file the engine opened is no longer in {self.skeleton["folder"]}.')
        return a


# ---------------------------------------------------------------- the tool

class PartialLoad:
    def __init__(self, pid=None, url=None, data=None):
        """pid and url: only needed when the engine is not found by itself. data: where measurements and recordings are kept."""
        self.pid, self.url, self.data = pid, url, os.path.abspath(data or os.path.join(HERE, 'data'))
        self.progress, self.wait = (lambda step, pct=0: None), 120       # wait: seconds without news from the engine before giving up
        self._engine, self._lock, self.last_move = None, threading.RLock(), {}

    # ---- finding the engine

    def engine(self):
        """The Engine that is running now, or None."""
        with self._lock:
            e = self._engine
            if e is None or not e.alive():
                self._engine, pid = None, self.pid or find_engine()
                if pid is None or start_of(pid) is None:
                    return None
                e = self._engine = Engine(pid, self.url)
            elif e.loading and time.time() - e.looked > 1:
                e.look()
            return e

    def _need(self, loaded=False):
        e = self.engine()
        if e is None:
            raise Problem('No running engine was found.')
        if loaded and e.loading:
            raise Problem(f'The engine is still loading, or it does not answer at {e.url}.')
        return e

    def ready(self, seconds=120):
        """Waits until the engine has loaded, and returns it."""
        end = time.monotonic() + seconds
        while True:
            e = self.engine()
            if e and not e.loading:
                return e
            if time.monotonic() > end:
                return self._need(loaded=True)
            time.sleep(.2)

    def _controlled(self):
        e = self._need()
        st = status_of(e.control)
        if not st:
            raise Problem('The running engine does not have memory control. It needs the patch in engine/ and GUFO_RESIDENCY_DIR.')
        return e, st

    # ---- 1. layers between VRAM and RAM

    def set_layers(self, n):
        """Keeps the first `n` layers in VRAM and the others in system memory."""
        e, st = self._controlled()
        if not isinstance(n, int) or not st['min'] <= n <= st['max']:
            raise Problem(f'Choose between {st["min"]} and {st["max"]} layers.')
        before, first, old, begin = vram(), st['applied'], st['error'], time.monotonic()
        have, moved, failing = first, begin, None
        try:
            ask(e.control, 'layers', n)
            while True:
                st, now = status_of(e.control) or {}, time.monotonic()
                if st.get('applied') == n and st.get('target') == n:
                    break
                if not e.alive():
                    raise Problem('The engine went down during the change.')
                if st and st['applied'] != have:
                    have, moved, failing = st['applied'], now, None
                failing = (failing or now) if st.get('error') else None
                if failing and now - failing > (20 if st['error'] == old else 3):     # the engine tries again every 2 s: an error that stays is a refusal
                    raise Problem(f'The engine did not do it: {st["error"]}. It stayed with {have} layers in VRAM.')
                if now - moved > self.wait:
                    raise Problem(f'The engine did not answer in {self.wait} s. It stayed with {have} layers in VRAM.')
                self.progress(f'{have} layers in VRAM, going to {n}', int(100 * abs(have - first) / max(1, abs(n - first))))
                time.sleep(.05)
        except BaseException:
            if e.alive():                                # otherwise the engine would keep trying afterwards
                with contextlib.suppress(Problem):
                    ask(e.control, 'layers', have)
            raise
        seconds = round(time.monotonic() - begin, 2)
        time.sleep(.3)                                   # the counter of the card lags a little
        after = vram()
        self.last_move = {'from': first, 'to': n, 'seconds': seconds, 'vram': after[0] - before[0] if before and after else None}
        return self.last_move

    # ---- measuring

    def _file(self, *parts):
        path = os.path.join(self.data, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def measure(self):
        """Generates 200 tokens, always with the same question, and adds a row to the table."""
        e = self._need(loaded=True)
        first, sk = (status_of(e.control) or {}).get('applied'), e.skeleton
        full = e.full() if sk else {}
        self.progress('generating 200 tokens to measure', 0)
        try:
            with urllib.request.urlopen(e.url + '/v1/models', timeout=10) as r:
                model = json.load(r)['data'][0]['id']
            body = {'model': model, 'messages': [{'role': 'user', 'content': QUESTION}], 'temperature': 0, 'seed': 7, 'max_tokens': 200, 'reasoning_effort': 'none', 'cache_prompt': False}
            begin = time.monotonic()
            with urllib.request.urlopen(urllib.request.Request(e.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600) as r:
                a = json.load(r)
        except OSError as x:
            raise Problem(f'The engine did not answer the question: {x}') from None
        seconds, text = time.monotonic() - begin, a['choices'][0]['message'].get('content') or ''
        n = (a.get('usage') or {}).get('completion_tokens') or 0
        speed, last, card, free = (a.get('timings') or {}).get('predicted_per_second') or n / seconds, (status_of(e.control) or {}).get('applied'), vram(), ram()
        row = {'id': f'{time.time():.3f}', 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'model': sk['real'][0] if sk else os.path.realpath(outside(e.pid, e.model) or e.model),
               'layers': last, 'changed': first != last, 'full': [sum(full.values()), len(full)] if sk else None, 'vram': card and card[0], 'ram': free and free[0],
               'speed': round(speed, 1), 'tokens': n, 'text': text}
        with self._lock:
            write_json(self._file('measurements.json'), (read_json(self._file('measurements.json')) or []) + [row])
        return next(m for m in self.measurements() if m['id'] == row['id'])

    def measurements(self):
        """same: None on the first row of each model, which is its reference."""
        first, rows = {}, read_json(os.path.join(self.data, 'measurements.json')) or []
        for m in rows:
            m['same'] = m['text'] == first[m['model']] if m['model'] in first else None
            first.setdefault(m['model'], m['text'])
        return rows

    def forget(self, id=None):
        """Deletes one measurement, or all of them."""
        with self._lock:
            write_json(self._file('measurements.json'), [m for m in read_json(self._file('measurements.json')) or [] if id is not None and m['id'] != id])

    # ---- 2. expert use

    def record(self, on=True):
        """Starts or stops recording the experts the model picks. Starting deletes a recording that was not saved."""
        e, _ = self._controlled()
        ask(e.control, 'trace', int(on))
        end = time.monotonic() + 10
        while (status_of(e.control) or {}).get('trace') != ('on' if on else 'off'):
            if time.monotonic() > end:
                error = (status_of(e.control) or {}).get('error')
                raise Problem(f'The engine did not carry out the request: {error}.' if error else 'The engine did not answer the recording request.')
            time.sleep(.05)

    def save_recording(self, name):
        """Stops, copies the recording to the data folder and only then deletes it from the engine's folder. Returns the name it got."""
        name = re.sub(r'[^\w\-]+', '_', (name or '').strip())[:60].strip('_')
        if not name:
            raise Problem('Give it a name.')
        e, st = self._controlled()
        if st.get('trace') == 'on':
            self.record(False)
            st = status_of(e.control) or st
        sources = trace_files(e.control)
        if not sources:
            raise Problem('There is no recording to save.')
        labels = os.path.join(e.control, 'labels.json')  # what expert_load.py asked, by request
        sources += [labels] if os.path.exists(labels) else []
        need_space(self.data, sum(map(os.path.getsize, sources)), 'the recording takes')
        k, final = 2, name
        while os.path.exists(os.path.join(self.data, 'recordings', final)):
            final, k = f'{name}-{k}', k + 1
        folder = self._file('recordings', final)
        try:
            os.makedirs(folder + '.part', exist_ok=True)
            for a in sources:
                shutil.copyfile(a, os.path.join(folder + '.part', os.path.basename(a)))
                if os.path.getsize(a) != os.path.getsize(os.path.join(folder + '.part', os.path.basename(a))):
                    raise Problem('The recording changed during the copy. Try again.')
            write_json(os.path.join(folder + '.part', 'info.json'), {'model': os.path.basename(e.model), 'saved': time.strftime('%Y-%m-%d %H:%M'), 'records': st.get('trace_records')})
            patient(os.replace, folder + '.part', folder)
        except BaseException:
            shutil.rmtree(folder + '.part', ignore_errors=True)
            raise
        for a in sources:
            patient(os.remove, a)
        return final

    def discard_recording(self):
        e, st = self._controlled()
        if st.get('trace') == 'on':
            self.record(False)
        for a in [*trace_files(e.control), os.path.join(e.control, 'labels.json')]:
            if os.path.exists(a):
                patient(os.remove, a)

    def _recording(self, name):
        folder = os.path.join(self.data, 'recordings', name or '')
        if not name or not re.fullmatch(r'[\w\-]+', name) or not os.path.isdir(folder):
            raise Problem('Recording not found.')
        return folder

    def recordings(self):
        v = []
        for a in glob.glob(os.path.join(self.data, 'recordings', '*', 'trace.bin')):
            folder = os.path.dirname(a)
            if folder.endswith('.part'):
                continue
            info = read_json(os.path.join(folder, 'info.json')) or {}
            v.append({'name': os.path.basename(folder), 'bytes': os.path.getsize(a), 'saved': info.get('saved'), 'records': info.get('records'), 'model': info.get('model'),
                      'analyzed': os.path.exists(os.path.join(folder, 'analysis.json'))})
        return sorted(v, key=lambda r: r['saved'] or '', reverse=True)

    def delete_recording(self, name):
        shutil.rmtree(self._recording(name))

    def analyze(self, name, sizes=(32, 64, 128, 256), read_ms=None):
        """The analysis of expert_usage.py, in another process: it is long and must not hold the page."""
        folder = self._recording(name)
        try:
            sizes, read_ms = sorted({int(n) for n in sizes}), None if read_ms in (None, '') else float(read_ms)
        except (TypeError, ValueError):
            raise Problem('The cache sizes and the read time must be numbers.') from None
        if not sizes or sizes[0] < 1 or (read_ms is not None and not 0 <= read_ms < 1e6):
            raise Problem('The cache sizes and the read time must be positive.')
        self.progress(f'analyzing {name}', 0)
        r = subprocess.run([sys.executable, os.path.join(HERE, 'expert_usage.py'), os.path.join(folder, 'trace.bin'), '--json', '--cache', ','.join(map(str, sizes)),
                            *([] if read_ms is None else ['--read-ms', str(read_ms)])], capture_output=True, text=True)
        if r.returncode:
            raise Problem('The analysis failed: ' + (r.stderr.strip().splitlines() or ['no message'])[-1][:300])
        write_json(os.path.join(folder, 'analysis.json'), json.loads(r.stdout))
        return self.analysis(name)

    def analysis(self, name):
        a = read_json(os.path.join(self._recording(name), 'analysis.json'))
        if not a:
            raise Problem('This recording has not been analyzed yet.')
        return a

    def disk_read_ms(self):
        """Milliseconds to read one expert of the running model from its drive, past the page cache."""
        e = self._need()
        model = e.skeleton['real'][0] if e.skeleton else inside(e.pid, e.model)         # a skeleton is all holes: reading it measures no disk at all
        try:
            return round(measure_disk(model, expert_bytes_from_gguf(model)), 3)
        except (OSError, ValueError) as x:
            raise Problem(f'Could not measure the disk: {x}') from None

    # ---- 3. skeleton

    def converted(self, limit_mb=1):
        """With the whole model running: the tensors the engine converts while loading, which must stay real in a skeleton."""
        e = self._need(loaded=True)
        if e.skeleton:
            raise Problem('The running engine loaded a skeleton. This only works with the whole model.')
        if not e.at:
            raise Problem('No tensor of the model was found on the GPU.')
        stay, from_file, _ = e.missing(limit_bytes(limit_mb))
        return {'stay_real': stay, 'bytes': sum(e.tensors[n]['bytes'] for n in stay), 'from_file': from_file, 'from_file_bytes': sum(e.tensors[n]['bytes'] for n in from_file)}

    def create_skeleton(self, model, folder, stay_real=(), limit_mb=1):
        return create_skeleton(model, folder, stay_real, limit_mb, self.progress)

    def pull(self, layers=None, type=None, everything=False):
        """Brings weights of the real model into the running engine. layers: a number or (first, last). type: such as 'ffn_down_exps', or the name of a tensor outside the layers."""
        return self._move(True, layers, type, everything)

    def empty(self, layers=None, type=None, everything=False):
        """Takes the weights out again: the part counts as zero. The engine does not free the VRAM."""
        return self._move(False, layers, type, everything)

    def _move(self, pulling, layers, kind, everything):
        e = self._need(loaded=True)
        if not e.skeleton:
            raise Problem('The running engine did not load a skeleton.')
        if e.replaced():
            raise Problem('The skeleton was created again after this engine started. Restart the engine.')
        full = e.full()
        names = [n for n in choose(full, layers, kind, everything) if full[n] != pulling]
        real = e.real() if pulling and names else {}
        in_file = [n for n in names if n not in e.at]
        if pulling and in_file:
            need_space(e.file_to_write(in_file[0]), sum(e.tensors[n]['bytes'] for n in in_file), 'filling the skeleton file takes')
        total, done, begin, word = max(1, sum(e.tensors[n]['bytes'] for n in names)), 0, time.monotonic(), 'pulling' if pulling else 'emptying'
        for i, name in enumerate(names):
            for n in self._part(e, name, real.get(name)):
                done += n
                self.progress(f'{word} {name} ({i + 1} of {len(names)})', int(100 * done / total))
                if not e.alive():
                    raise Problem(f'The engine went down after {i} of {len(names)} parts.')
        return {'parts': len(names), 'bytes': done, 'seconds': round(time.monotonic() - begin, 1)}

    def _part(self, e, name, source):
        """The mark goes last when pulling and first when emptying: a part interrupted halfway still counts as empty."""
        n = e.tensors[name]['bytes']
        f = None if name in e.at else open(e.file_to_write(name), 'r+b', buffering=0)
        pos = e.at.get(name, e.tensors[name]['pos'])

        def put(at, data):
            if f is None:
                return e.memory.write(pos + at, data)
            data = memoryview(data)
            f.seek(pos + at)
            while len(data):
                data = data[f.write(data):]
        try:
            if source is None:
                put(0, mark(name))
                if f is not None:
                    punch(f, pos + 32, n - 32)
                    yield n
                else:
                    for at in range(32, n, CHUNK):
                        put(at, bytes(min(CHUNK, n - at)))
                        yield min(CHUNK, n - at)
                return
            try:
                with open(source['file'], 'rb') as g:
                    g.seek(source['pos'])
                    head, at = g.read(32), 32
                    while at < n:
                        d = g.read(min(CHUNK, n - at))
                        if not d:
                            raise Problem(f'The real model ended too early at {name}.')
                        put(at, d)
                        at += len(d)
                        yield len(d)
                put(0, head)
            except BaseException:
                if f is not None:                    # does not leave gigabytes stuck in a part that still counts as empty
                    punch(f, pos + 32, n - 32)
                raise
        finally:
            if f is not None:
                f.close()

    # ---- everything at once, for the page

    def state(self):
        d = {'engine': None, 'vram': vram(), 'ram': ram(), 'control': None, 'last_move': self.last_move, 'unsaved': None, 'stopped_alone': False, 'skeleton': None, 'hidden': 0,
             'measurements': self.measurements(), 'recordings': self.recordings(), 'problem': ''}
        try:
            e = self.engine()
            if e is None:
                return d
            d['engine'] = {'pid': e.pid, 'model': os.path.basename(e.model), 'path': e.skeleton['real'][0] if e.skeleton else outside(e.pid, e.model) or e.model, 'url': e.url,
                           'loading': e.loading, 'found': len(e.at), 'tensors': len(e.tensors), 'folder': bool(e.control)}
            d['control'] = st = status_of(e.control)
            d['hidden'] = len(e.missing(1 << 20)[2])
            if st:
                d['unsaved'] = sum(map(os.path.getsize, trace_files(e.control))) or None
                with contextlib.suppress(OSError):       # the request is still 1 and the engine stopped: size limit or write error
                    with patient(open, os.path.join(e.control, 'trace')) as f:
                        d['stopped_alone'] = st.get('trace') == 'off' and f.read().strip() == '1'
            if e.skeleton:
                d['skeleton'] = self._skeleton(e)
        except (Problem, OSError) as x:
            d['problem'] = str(x)
        return d

    def _skeleton(self, e):
        r, full, problem = e.skeleton, e.full(), ''
        try:
            e.real()
        except Problem as x:
            problem = str(x)
        types, outer, stay = {}, [], {}
        for n, on in full.items():
            layer, kind = split_name(n)
            if layer is None:
                outer.append([n, on, r['empty'][n], n in e.at])
            else:
                types.setdefault(kind, {})[layer] = on
        for n in r['stay_real']:
            layer, kind = split_name(n)
            stay.setdefault(kind, []).append(layer)
        left_out, hidden = [n for n in r['empty'] if n not in full], set(e.missing(0)[2])
        for n in left_out:                               # None: empty, and out of reach
            layer, kind = split_name(n)
            types.setdefault(kind, {})[layer] = None
        return {'total': len(full), 'full': sum(full.values()), 'bytes': [sum(r['empty'][n] for n, on in full.items() if on), sum(r['empty'][n] for n in full)],
                'layers': 1 + max((split_name(n)[0] for n in e.tensors if n.startswith('blk.')), default=-1), 'types': types, 'outer': outer, 'stay_real': stay,
                'converted': len([n for n in left_out if n not in hidden]), 'replaced': e.replaced(), 'problem': problem}


def choose(names, layers, kind, everything):
    if everything:
        return list(names)
    if layers is None and not kind:
        raise Problem('Say what to pull or empty: everything, layers or a type of tensor.')
    try:
        first, last = (None, None) if layers is None else (int(layers), int(layers)) if isinstance(layers, (int, str)) else map(int, layers)
    except (TypeError, ValueError):
        raise Problem('Layers are numbers: one, or the first and the last.') from None
    v = [n for n in names for layer, t in [split_name(n)] if (not kind or t == kind) and (first is None or (layer is not None and first <= layer <= last))]
    if not v:
        raise Problem('No part that can be pulled matches this choice.')
    return v
