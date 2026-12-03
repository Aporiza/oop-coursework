#!/usr/bin/env python3
"""Measure a reviewed C A->B pair on XiangShan RTL without calling an LLM."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from aicpu_operator_db import DATASET, ROOT, open_db, register_catalog, register_controlled_pair
from experiment_data import read_json, write_json
from experiment_runner import ExperimentRunner
from run_matmul_loop import MARCH, TOOLS, run_command, setup_runtime


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_workload(operator_id):
    path = DATASET / 'operators' / operator_id / 'workload.json'
    workload = read_json(path)
    if workload['operator_id'] != operator_id or workload['roi_symbol'] != 'operator_region':
        raise ValueError('算子/ROI 声明不匹配')
    folder = path.parent
    sources = {role: (folder / workload[f'{role}_source']).resolve() for role in ('a', 'b')}
    for role, source in sources.items():
        if not source.is_relative_to(folder.resolve()) or not source.is_file():
            raise ValueError(f'{role} 源码必须在本算子子目录内')
    source_a = sources['a'].read_text(encoding='utf-8')
    source_b = sources['b'].read_text(encoding='utf-8')
    anchor = '__attribute__((noinline))\nstatic void operator_selected(void) {'
    tail = '__attribute__((noinline))\nstatic void operator_region(void) {'
    if source_a.count(anchor) != 1 or source_b.count(anchor) != 1 or source_a.count(tail) != 1 or source_b.count(tail) != 1:
        raise ValueError('A/B 必须具有可审核的独立 operator_selected 和固定 ROI')
    before_a, after_a = source_a.split(anchor, 1)
    before_b, after_b = source_b.split(anchor, 1)
    body_a, suffix_a = after_a.split(tail, 1)
    body_b, suffix_b = after_b.split(tail, 1)
    if before_a != before_b or suffix_a != suffix_b or body_a == body_b:
        raise ValueError('A/B 只能在 operator_selected 内有一处措施差异')
    return workload, sources


def _metrics_from_wide(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f'宽表应仅包含一个测量样本：{path}')
    row = rows[0]
    metrics = {}
    for key, value in row.items():
        if not key.startswith(('exact|', 'family|')):
            continue
        if value in ('', None):
            metrics[key] = None
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'非有限计数器：{key}')
        metrics[key] = number
    if not metrics or not any(value is not None for value in metrics.values()):
        raise ValueError('没有有效的硬件计数器指标')
    return row, metrics


class ControlledPairExperimentRunner(ExperimentRunner):
    def __init__(self, args, run, work, am, role, source, workload):
        super().__init__(args, run / role, host_only=args.host_only)
        self.work = work
        self.am = am
        self.role = role
        self.source = source
        self.workload = workload
        self.host_result_path = self.trial / 'host-result.json'
        self.binary = self.app / 'build/xsai-operator-riscv64-xs.bin'

    def _stage_source(self):
        if self.source_path.exists():
            if sha(self.source_path) != sha(self.source):
                raise ValueError(f'{self.role} 的已保存源码发生变化')
        else:
            shutil.copy2(self.source, self.source_path)

    def _load_cached(self):
        trial = self.trial
        if self.result_path.is_file():
            saved = read_json(self.result_path)
            if saved.get('status') == 'measured' and saved.get('source_sha256') == sha(self.source_path):
                for name, expected in saved['evidence'].items():
                    if sha(trial / name) != expected:
                        raise ValueError(f'已测证据发生变化：{name}')
                return saved
        if self.host_only and self.host_result_path.is_file():
            saved = read_json(self.host_result_path)
            if (saved.get('status') == 'host_passed' and
                    saved.get('source_sha256') == sha(self.source_path) and
                    all((trial / name).is_file() and sha(trial / name) == digest
                        for name, digest in saved.get('evidence', {}).items())):
                return saved
        return None

    def _compile(self):
        shutil.copy2(ROOT / 'config/aicpu_app.mk', self.app / 'Makefile')
        self.env = self._toolchain_environment(self.am)
        status = run_command(['make', '-C', str(self.app), f'MARCH={MARCH}', 'CC_OPT=-O2', 'EXTRA_CFLAGS='],
                             self.work, self.env, self.trial / 'compile.log', self.args.build_timeout)
        if status:
            raise RuntimeError(f'{self.role} RISC-V 编译失败；详见 {self.trial / "compile.log"}')

    def _check_host(self):
        trial = self.trial
        host_binary = trial / 'host-check'
        host_status = run_command(['gcc', '-std=gnu11', '-O2', '-Wall', '-Wextra', '-Werror',
                                   '-DHOST_TEST', str(self.source_path), '-o', str(host_binary), '-lm'],
                                  self.work, self.env, trial / 'host-compile.log', self.args.build_timeout)
        if host_status:
            raise RuntimeError(f'{self.role} 主机编译失败；详见 {trial / "host-compile.log"}')
        host_status = run_command([str(host_binary)], self.work, self.env, trial / 'host.log', 30)
        self.expected = self.workload['correctness']['expected_message']
        if host_status or self.expected not in (trial / 'host.log').read_text(encoding='utf-8'):
            raise RuntimeError(f'{self.role} 主机正确性失败；详见 {trial / "host.log"}')

    def _host_result(self):
        trial = self.trial
        evidence_files = (trial / 'compile.log', trial / 'host-compile.log',
                          trial / 'host.log', self.source_path, self.binary)
        return {'status': 'host_passed', 'compile_ok': True, 'correct': True,
                'source_sha256': sha(self.source_path),
                'binary_sha256': sha(self.binary),
                'evidence': {str(path.relative_to(trial)): sha(path) for path in evidence_files}}

    def _collect_rtl(self):
        args, trial, app = self.args, self.trial, self.app
        work, env = self.work, self.env
        role, workload, expected = self.role, self.workload, self.expected
        staged_source = self.source_path
        env.update(VARIANT=f'{args.operator_id}_{role}', SAMPLE_ID=role,
                   STRATEGY_FAMILY=workload['direction_id'],
                   RUN_ID=f'{args.run_id}__{role}', RUN_TAG=args.run_id,
                   OUTPUT_PREFIX=str(trial / 'measurement'), DATASET_PREFIX=str(trial / 'dataset'),
                   REPLACE_DATASET_RUN='1', COMPILER_PROFILE_ID='0',
                   COMPILER_PROFILE='llvm-o2-fixed', ISA_MODE='scalar', MARCH=MARCH,
                   OPT_LEVEL='O2', VECTORIZER='disabled-by-isa', EXTRA_CFLAGS='',
                   ACTUAL_ISA='scalar', VECTOR_INSTRUCTION_COUNT='0',
                   ROI_WARMUP_GUARD_INSTRUCTIONS='32', MAX_INSTR='2000000',
                   EMU_TIMEOUT_SECONDS=str(args.emu_timeout), PYTHONUNBUFFERED='1')
        sandbox = work / 'emu'
        binary = app / 'build/xsai-operator-riscv64-xs.bin'
        cache = getattr(args, 'binary_cache', None)
        cache_key = self.cache_key = (args.operator_id, sha(binary))
        reused = None
        if cache is not None and cache_key in cache:
            original_path = Path(cache[cache_key])
            original = read_json(original_path)
            if (original.get('status') != 'measured' or original.get('correct') is not True or
                    original.get('compile_ok') is not True or original.get('binary_sha256') != sha(binary) or
                    not original.get('evidence') or not all(
                        (original_path.parent / name).is_file() and sha(original_path.parent / name) == digest
                        for name, digest in original['evidence'].items())):
                raise ValueError('相同机器码缓存证据不完整，拒绝复用')
            for artifact in original_path.parent.glob('measurement*'):
                if artifact.is_file():
                    shutil.copy2(artifact, trial / artifact.name)
            # Regenerate provenance with the original audited dataset builder. Do not
            # claim the previous source hash belongs to this newly compiled source.
            command = ['python3', str(sandbox / 'tools/build_perf_dataset.py'),
                       str(trial / 'measurement-ratios.json'), '--source', str(staged_source),
                       '--binary', str(binary), '--operator', workload['roi_symbol'],
                       '--variant', env['VARIANT'], '--sample-id', role,
                       '--strategy-family', workload['direction_id'], '--compiler-profile-id', '0',
                       '--compiler-profile', 'llvm-o2-fixed', '--isa-mode', 'scalar', '--march', MARCH,
                       '--opt-level', 'O2', '--vectorizer', 'disabled-by-isa', '--extra-cflags=',
                       '--actual-isa', 'scalar', '--vector-instruction-count', '0',
                       '--run-id', env['RUN_ID'], '--timestamp', env['RUN_TAG'],
                       '--dataset-prefix', str(trial / 'dataset'), '--replace']
            profile_status = run_command(command, sandbox, env, trial / 'profile.log', args.build_timeout)
            reused = {'kind': 'identical_full_binary', 'result_path': str(original_path),
                      'result_sha256': sha(original_path), 'binary_sha256': sha(binary)}
        else:
            profile_status = run_command(['bash', str(sandbox / 'tools/run_operator_perf.sh'),
                                          str(app), workload['roi_symbol']], sandbox, env,
                                         trial / 'profile.log', args.emu_timeout * 4 + 180)
        if profile_status:
            raise RuntimeError(f'{role} RTL 采集失败；详见 {trial / "profile.log"}')
        full = trial / 'measurement-full.log'
        text = full.read_text(encoding='utf-8', errors='replace')
        if expected not in text or 'HIT GOOD TRAP' not in text or 'verification failed' in text:
            raise ValueError(f'{role} RTL 正确性证据缺失')
        row, metrics = _metrics_from_wide(trial / 'dataset-wide.csv')
        roi = read_json(trial / 'measurement.json')['metadata']
        binary = app / 'build/xsai-operator-riscv64-xs.bin'
        if (not binary.is_file() or roi['symbol'] != workload['roi_symbol'] or
                roi.get('warmup_guard_instructions') != 32 or
                row['source_sha256'] != sha(staged_source) or row['binary_sha256'] != sha(binary) or
                float(row['roi_cycles']) != roi['roi_cycles'] or
                float(row['roi_instructions']) != roi['roi_instructions']):
            raise ValueError(f'{role} ROI、源码或机器码证据不一致')
        evidence_files = (full, trial / 'measurement.json', trial / 'dataset-wide.csv',
                          trial / 'dataset-features.csv', staged_source, binary)
        result = {'status': 'measured', 'compile_ok': True, 'correct': True,
                  'cycles': roi['roi_cycles'], 'instructions': roi['roi_instructions'],
                  'metrics': metrics, 'source_sha256': sha(staged_source),
                  'binary_sha256': sha(binary),
                  'evidence': {str(path.relative_to(trial)): sha(path) for path in evidence_files}}
        if reused is not None:
            result['measurement_reuse'] = reused
        return result

    def _save_result(self, result):
        if result['status'] == 'host_passed':
            write_json(self.host_result_path, result)
            return
        super()._save_result(result)
        cache = getattr(self.args, 'binary_cache', None)
        if cache is not None:
            cache[self.cache_key] = str(self.result_path)


def _measure(args, run, work, am, role, source, workload):
    return ControlledPairExperimentRunner(args, run, work, am, role, source, workload).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operator-id', default='vector_addition_custom')
    parser.add_argument('--run-id', default='aicpu-pair-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--host-only', action='store_true')
    parser.add_argument('--emu-timeout', type=int, default=900)
    parser.add_argument('--build-timeout', type=int, default=300)
    home = Path.home() / 'xsai-work'
    for name, default in [('emu_root', 'xsai-emu'), ('am_root', 'nexus-am'), ('llvm_root', 'llvm')]:
        parser.add_argument('--' + name.replace('_', '-'), type=Path, default=home / default)
    args = parser.parse_args()
    if (not re.fullmatch(r'[A-Za-z0-9_-]+', args.operator_id) or
            not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) or
            args.emu_timeout < 1 or args.build_timeout < 1):
        parser.error('算子/运行编号只可含字母数字下划线短横线；超时须为正')
    workload, sources = load_workload(args.operator_id)
    required = [args.emu_root / 'bin/emu', args.emu_root / 'config/XiangShan.ini',
                args.am_root / 'Makefile.app', args.llvm_root / 'bin/clang', ROOT / 'config/aicpu_app.mk']
    required += [args.emu_root / 'tools' / name for name in TOOLS]
    if missing := [str(path) for path in required if not path.is_file()]:
        parser.error('缺少工具：' + ', '.join(missing))
    if args.preflight:
        print(f'只读预检通过：{args.operator_id}，A/B 源码已审查为仅 operator_selected 差异；不编译、不运行 emu。')
        return
    run = ROOT / 'runs/aicpu_pairs' / args.operator_id / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    manifest_path = run / 'manifest.json'
    source_hashes = {role: sha(source) for role, source in sources.items()}
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if previous['source_hashes'] != source_hashes or previous['operator_id'] != args.operator_id:
            raise ValueError('同名运行的输入已变化；拒绝混用')
        if previous['status'] == 'complete':
            print(f'该受控配对已经完成：{manifest_path}')
            return
    else:
        previous = None
    manifest = previous or {
        'record_type': 'controlled_aicpu_pair', 'status': 'running',
        'operator_id': args.operator_id, 'run_id': args.run_id,
        'workload_id': workload['workload_id'],
        'workload': {key: workload[key] for key in ('shape', 'dtype', 'repeat', 'correctness', 'roi_symbol')},
        'direction_id': workload['direction_id'], 'action_id': workload['action_id'],
        'action_parameters': workload['action_parameters'],
        'single_action_review': workload['single_action_review'],
        'source_hashes': source_hashes,
        'toolchain': {'compiler_profile': 'llvm-o2-fixed', 'isa_mode': 'scalar',
                      'march': MARCH, 'optimization': 'O2'}, 'results': {},
    }
    write_json(manifest_path, manifest)
    runtime_args = SimpleNamespace(emu_root=args.emu_root, am_root=args.am_root)
    try:
        work, am = setup_runtime(runtime_args, run)
        for role in ('a', 'b'):
            result = _measure(args, run, work, am, role, sources[role], workload)
            if args.host_only:
                print(f'{role}: RISC-V 编译与主机正确性通过。')
                continue
            path = run / role / 'result.json'
            manifest['results'][role] = {
                'source_path': sources[role].relative_to(ROOT).as_posix(),
                'source_sha256': source_hashes[role],
                'result_path': path.relative_to(ROOT).as_posix(),
                'result_sha256': sha(path),
            }
            write_json(manifest_path, manifest)
            print(f'{role}: RTL 正确，ROI={result["cycles"]} cycles，指标 {len(result["metrics"])} 项。', flush=True)
        if args.host_only:
            manifest['status'] = 'host_passed'
        else:
            manifest['status'] = 'complete'
            write_json(manifest_path, manifest)
            with open_db() as db:
                register_catalog(db)
                register_controlled_pair(db, manifest_path)
            before = read_json(run / 'a/result.json')['cycles']
            after = read_json(run / 'b/result.json')['cycles']
            print(f'A→B 实测收益 {1 - after / before:.2%}；已导入算子数据库。')
        write_json(manifest_path, manifest)
    except (Exception, KeyboardInterrupt):
        manifest['status'] = 'interrupted'
        write_json(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
