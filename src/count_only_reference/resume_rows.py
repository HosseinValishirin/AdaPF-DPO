"""Keep the original ordered JSONL byte prefix and its seeded CUDA draw stream."""
import hashlib
import json
import os
from pathlib import Path


def draw_count(row, cap):
    n = row['generated_new_tokens']
    stop = row['generation_stop_reason']
    if type(n) is not int or not 0 <= n <= cap:
        raise ValueError(f'Invalid generated token count: {n}')
    if stop == 'eos' or (isinstance(stop, str) and stop.startswith('role_marker:')):
        if n < cap:
            return n + 1
    elif stop == 'max_new_tokens' and n == cap:
        return n
    elif stop == 'sentence_boundary' and 60 <= n < cap:
        return n
    raise ValueError(f'Invalid stop/count: {stop!r}/{n}')


def validate_row(cr, cfg, source, row):
    if any(row[k] != source[k] for k in ('prompt', 'chosen', 'rejected')):
        raise ValueError('Saved row disagrees with ordered frozen prompt/preference identity')
    prompt, changed = cr.clean_prompt_for_generation(source['prompt'])
    raw = row['raw_generated']
    if (row['method'] != cr.ensure_candidate_name(cfg) or row['pref_mode'] != cfg.pref_mode
            or (row['generation_prompt'], row['generation_prompt_changed']) != (prompt, changed)
            or not isinstance(raw, str) or row['generated'] != cr.clean_generated_response(raw)
            or row['cleaning_changed'] != (raw != row['generated'])):
        raise ValueError('Saved response failed generation metadata/cleaning validation')
    return draw_count(row, cfg.max_new_tokens)


def read_prefix(path, cr, cfg, inputs):
    path = Path(path)
    if not path.exists():
        return [], 0
    rows, draws = [], 0
    with path.open('rb+') as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b'\n'):
                    raise
                # An interrupted final write has no durable row. Archive its exact bytes first.
                suffix = hashlib.sha256(line).hexdigest()
                archive = path.with_name('interrupted_tail_' + suffix + '.bin')
                if not archive.exists() or archive.read_bytes() != line:
                    with archive.open('wb') as evidence:
                        evidence.write(line)
                        evidence.flush()
                        os.fsync(evidence.fileno())
                f.truncate(offset)
                f.flush()
                os.fsync(f.fileno())
                break
            draws += validate_row(cr, cfg, inputs[len(rows)], row)
            rows.append(row)
            if not line.endswith(b'\n'):
                f.seek(0, os.SEEK_END)
                f.write(b'\n')
                f.flush()
                os.fsync(f.fileno())
                break
    return rows, draws


class SamplingStream:
    """Measure the installed CUDA sampler's Philox stride and verify each new row."""
    def __init__(self, device, cfg, draws):
        import torch
        if cfg.top_k != 100 or not cfg.do_sample:
            raise ValueError('Recovery only supports the frozen top-100 sampling path')
        self.live = torch.cuda.default_generators[device.index or 0]
        probe = torch.Generator(device=device)
        probe.set_state(self.live.get_state())
        start = probe.get_offset()
        weights = torch.ones((1, cfg.top_k), device=device, dtype=torch.bfloat16)
        torch.multinomial(weights, 1, generator=probe)
        self.stride = probe.get_offset() - start
        if self.stride <= 0:
            raise RuntimeError('Could not establish CUDA sampler stride')
        # Confirm a nonuniform float32 draw also consumes this stride.
        weights = torch.arange(1, cfg.top_k + 1, device=device, dtype=torch.float32).view_as(weights)
        torch.multinomial(weights, 1, generator=probe)
        if probe.get_offset() != start + 2 * self.stride:
            raise RuntimeError('Inconsistent sampler stride')
        self.offset = start + draws * self.stride
        self.live.set_offset(self.offset)

    def verify(self, draws):
        self.offset += draws * self.stride
        if self.live.get_offset() != self.offset:
            raise RuntimeError('Observed RNG advance disagrees with frozen decoder draw count')
