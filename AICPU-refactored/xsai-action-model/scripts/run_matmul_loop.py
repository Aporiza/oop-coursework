#!/usr/bin/env python3
"""固定收益森林驱动的 MatMul 单参数 LLM 迭代；所有新测量均在独立目录执行。"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

from experiment_data import features, read_json, relative, validate_record, validate_samples, write_json
from experiment_runner import ExperimentRunner
from run_matmul_training import AUDITED_SOURCE_SHA256, SPECS, TOPK_VERSION, csv_rows, number, sha

ROOT = Path(__file__).resolve().parents[1]
MACROS = dict(zip([s[0] for s in SPECS], [
    'BLOCK_SIZE', 'BLOCK_SIZE', 'BLOCK_SIZE', 'UNROLL_K', 'UNROLL_J',
    'TRANSPOSE_UNROLL', 'STRIP_I', 'STRIP_J', 'STRIP_K', 'TRANSPOSE_STRIP_N', 'PANEL_STRIP_N']))
SLOT = '/* XSAI_ACTION_PARAMETER */'
MARCH = 'rv64gc_zba_zbb_zbc_zbs_zbkb_zbkc_zbkx_zknd_zkne_zknh_zkr_zksed_zksh_zkt'
TOOLS = ('run_operator_perf.sh', 'operator_perf.py', 'build_perf_ratios.py', 'build_perf_dataset.py')


def family_spec(variant):
    for family, ids, values, action, order in SPECS:
        if variant in ids:
            return {'family': family, 'ids': ids, 'values': values, 'action': action,
                    'order': order, 'parameter': values[ids.index(variant)], 'macro': MACROS[family]}
    raise ValueError('起点不属于森林已训练的 11 个单参数模板，不能自动外推')


def insert_slot(source, spec):
    """只在已审计源码的活动模板、条件宏定义之后插入一个参数覆盖槽。"""
    first, last = spec['ids'][0], spec['ids'][-1]
    marker = ('#elif (MATMUL_VARIANT >= 6 && MATMUL_VARIANT <= 8) || MATMUL_VARIANT == 10'
              if first == 6 else f'#elif MATMUL_VARIANT >= {first} && MATMUL_VARIANT <= {last}')
    start = source.index(marker)
    offset = source.index('__attribute__((noinline))\nstatic void matmul_selected(void)', start)
    function = source.index('static void matmul_selected(void)', offset)
    end = source.index('\n}\n', function) + 3
    if spec['macro'] not in source[function:end]:
        raise ValueError('模板的参数宏与已审核定义不匹配')
    slot = f'#undef {spec["macro"]}\n{parameter_line(spec, spec["parameter"])}\n\n'
    return source[:offset] + slot + source[offset:], source[function:end]


def parameter_line(spec, value):
    return f'#define {spec["macro"]} {value} {SLOT}'


def apply_edit(source, reply, spec, current, target):
    """LLM 只能返回精确的一行替换，禁止触碰校验、ROI 或其他优化。"""
    if isinstance(reply, str):
        text = reply.strip()
        if text.startswith('```') and text.endswith('```'):
            text = '\n'.join(text.splitlines()[1:-1])
        reply = json.loads(text)
    expected = {'old': parameter_line(spec, current), 'new': parameter_line(spec, target)}
    if reply != expected or target not in spec['values'] or target == current:
        raise ValueError('LLM 未严格执行选定的单参数替换；本轮拒绝，不自动修复')
    if source.count(expected['old']) != 1 or source.count(SLOT) != 1:
        raise ValueError('源码编辑槽不唯一')
    return source.replace(expected['old'], expected['new'], 1)


def candidate_scores(bundle, state, spec, attempted):
    if bundle['metadata']['topk_version'] != TOPK_VERSION or bundle['metadata']['operator_id'] != 'matmul':
        raise ValueError('不是当前 MatMul/Top-14 模型')
    if sorted(state['metrics']) != bundle['metric_keys'] or bundle['gain'] is None:
        raise ValueError('模型指标 schema 不一致或未训练收益模型')
    if spec['action'] not in bundle['metadata']['actions']:
        raise ValueError('模型未训练该动作')
    options = []
    for target in spec['values']:
        if target == state['static']['current_parameter'] or target in attempted:
            continue
        sample = {'action_id': spec['action'], 'action_parameters': {'target_value': target}, 'state_before': state}
        row = features(sample)
        if bundle['metadata'].get('without_metrics'):
            row = {k: v for k, v in row.items() if not k.startswith(('metrics.', 'dynamic.'))}
        if set(row) != set(bundle['feature_keys']):
            raise ValueError('当前状态特征与训练模型不同，禁止静默补入未训练特征')
        gain = float(bundle['gain'].predict([row])[0])
        if not math.isfinite(gain):
            raise ValueError('森林产生非有限预测')
        options.append({'target': target, 'predicted_gain': gain})
    return sorted(options, key=lambda x: (-x['predicted_gain'], x['target']))


def run_command(command, cwd, env, log, timeout):
    """整组结束子进程，避免中断后遗留 emu；输出直接写入日志。"""
    with Path(log).open('w', encoding='utf-8') as handle:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise


def setup_runtime(args, run):
    work = run / 'work'
    work.mkdir(exist_ok=True)
    am = work / 'nexus-am'
    if not (work / 'runtime-ready.json').is_file():
        # copytree 可在中断后继续；不在原 AM 目录触发 make。
        shutil.copytree(args.am_root, am, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        sandbox = work / 'emu'
        for directory in ('bin', 'tools', 'config', 'build', 'results'):
            (sandbox / directory).mkdir(parents=True, exist_ok=True)
        executable = sandbox / 'bin/emu'
        if not executable.exists():
            executable.symlink_to(args.emu_root / 'bin/emu')
        for name in TOOLS:
            shutil.copy2(args.emu_root / 'tools' / name, sandbox / 'tools' / name)
        shutil.copy2(args.emu_root / 'config/XiangShan.ini', sandbox / 'config/XiangShan.ini')
        write_json(work / 'runtime-ready.json', {'source_emu': str(args.emu_root), 'source_am': str(args.am_root)})
    sandbox = work / 'emu'
    for name in TOOLS:
        if sha(sandbox / 'tools' / name) != sha(args.emu_root / 'tools' / name):
            raise ValueError('本次采集脚本副本已变化，拒绝混用')
    if sha(sandbox / 'config/XiangShan.ini') != sha(args.emu_root / 'config/XiangShan.ini'):
        raise ValueError('本次 DRAMSim 配置副本已变化')
    return work, am


def measurement_from_files(trial, metric_keys, expected_name, variant):
    prefix = trial / 'measurement'
    full = Path(str(prefix) + '-full.log')
    text = full.read_text(encoding='utf-8', errors='replace')
    expected = f'matmul verification passed, variant={expected_name}, id={variant}, N=16, repeat=3, checksum=247'
    if expected not in text or 'HIT GOOD TRAP' not in text or 'verification failed' in text or 'matmul mismatch' in text:
        raise ValueError('目标硬件正确性检查未通过，不得接受候选')
    row, = csv_rows(trial / 'dataset-wide.csv')
    roi_path = Path(str(prefix) + '.json')
    roi = read_json(roi_path)['metadata']
    binary = trial / 'app/build/xsai-matmul-riscv64-xs.bin'
    source = trial / 'app/main.c'
    if row['binary_sha256'] != sha(binary) or row['source_sha256'] != sha(source):
        raise ValueError('测量数据的源码/二进制哈希不一致')
    if roi['symbol'] != 'operator_region' or roi.get('warmup_guard_instructions') != 32:
        raise ValueError('测量 ROI 或预热边界与训练配置不一致')
    for key in ('roi_cycles', 'roi_instructions'):
        if number(row[key]) is None or number(row[key]) <= 0 or number(row[key]) != roi[key]:
            raise ValueError('测量周期/指令不合法或与 ROI 日志不一致')
    if any(k not in row for k in metric_keys):
        raise ValueError('新测量缺少 Top-14 列；不可使用旧版本计数器替代')
    metrics = {key: number(row[key]) for key in metric_keys}
    if not any(v is not None for v in metrics.values()):
        raise ValueError('新测量 Top-14 全部缺失')
    return {'compile_ok': True, 'correct': True, 'cycles': roi['roi_cycles'],
            'instructions': roi['roi_instructions'], 'metrics': metrics,
            'source_sha256': sha(source), 'binary_sha256': sha(binary),
            'operator_code_sha256': row.get('operator_code_sha256') or None,
            'evidence': {str(p.relative_to(trial)): sha(p) for p in (
                full, roi_path, trial / 'dataset-wide.csv', source, binary)}}


def robust_host_source(source, seed):
    old_a = '(i * 7 + j * 3 + 1)'
    old_b = '(i * 5 + j * 11 + 2)'
    if source.count(old_a) != 1 or source.count(old_b) != 1:
        raise ValueError('初始化数据源码结构与审核模板不一致')
    return source.replace(old_a, f'(i * 7 + j * 3 + {1 + seed * 13})', 1).replace(
        old_b, f'(i * 5 + j * 11 + {2 + seed * 7})', 1)


class MatmulExperimentRunner(ExperimentRunner):
    def __init__(self, args, run, trial, source, spec, expected_name, metric_keys,
                 build_only, host_sanitize, robust_host_tests):
        super().__init__(args, trial, host_only=build_only)
        self.run_dir = run
        self.source = source
        self.spec = spec
        self.expected_name = expected_name
        self.metric_keys = metric_keys
        self.host_sanitize = host_sanitize
        self.robust_host_tests = robust_host_tests

    def _stage_source(self):
        if (self.source_path.exists() and
                self.source_path.read_text(encoding='utf-8') != self.source):
            raise ValueError('已有轮次源码不同，拒绝覆盖')
        self.source_path.write_text(self.source, encoding='utf-8')

    def _load_cached(self):
        if not self.result_path.is_file():
            return None
        saved = read_json(self.result_path)
        if saved.get('source_sha256') != sha(self.source_path):
            raise ValueError('缓存结果源码哈希不同')
        if saved.get('status') == 'measured':
            audited = measurement_from_files(
                self.trial, self.metric_keys, self.expected_name, self.args.variant)
            if any(sha(self.trial / path) != digest for path, digest in saved['evidence'].items()):
                raise ValueError('已保存的测量证据被修改')
            return saved | audited
        if saved.get('status') in ('compile_failed', 'host_compile_failed', 'host_timeout', 'incorrect'):
            return saved
        return None

    def _compile(self):
        args = self.args
        self.work, am = setup_runtime(args, self.run_dir)
        shutil.copy2(args.matmul_root / 'Makefile', self.app / 'Makefile')
        self.env = self._toolchain_environment(am)
        print(f'  编译 RISC-V 镜像：{self.trial.name}', flush=True)
        status = run_command(['make', '-C', str(self.app), f'IMPL={args.variant}', f'MARCH={MARCH}',
                              'CC_OPT=-O2', 'EXTRA_CFLAGS='],
                             self.work, self.env, self.trial / 'compile.log', args.build_timeout)
        self.result = {'source_sha256': sha(self.source_path), 'compile_ok': status == 0, 'correct': None}
        if status:
            return self.result | {'status': 'compile_failed', 'returncode': status}
        return None

    def _check_host(self):
        args, trial = self.args, self.trial
        host_flags = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'] if self.host_sanitize else []
        for seed in range(self.robust_host_tests + 1 if self.host_sanitize else 1):
            host_source = self.source_path
            if seed:
                host_source = trial / f'host-input-seed-{seed}.c'
                host_source.write_text(robust_host_source(self.source, seed), encoding='utf-8')
            host_binary = trial / f'host-check-seed-{seed}'
            host_compile_log = trial / f'host-compile-seed-{seed}.log'
            host_status = run_command(['gcc', '-std=gnu11', '-O2', *host_flags, '-DHOST_TEST',
                                       f'-DMATMUL_VARIANT={args.variant}', str(host_source), '-o', str(host_binary)],
                                      self.work, self.env, host_compile_log, args.build_timeout)
            if host_status:
                return self.result | {'status': 'host_compile_failed', 'compile_ok': False, 'host_seed': seed}
            host_log_path = trial / f'host-seed-{seed}.log'
            host_status = run_command([str(host_binary)], self.work, self.env, host_log_path,
                                      getattr(args, 'host_timeout', 30))
            host_log = host_log_path.read_text(encoding='utf-8', errors='replace')
            expected = (f'matmul verification passed, variant={self.expected_name}, id={args.variant}, '
                        'N=16, repeat=3, checksum=')
            if host_status or expected not in host_log:
                return self.result | {'status': 'incorrect', 'correct': False, 'host_seed': seed}
        return None

    def _host_result(self):
        return self.result | {'status': 'build_only', 'note': '仅主机正确性已通过，未运行 emu'}

    def _collect_rtl(self):
        args, trial = self.args, self.trial
        print(f'  emu 正确性 + ROI 计数器采集（每次 emu 超时 {args.emu_timeout}s）', flush=True)
        self.env.update(VARIANT=self.expected_name, VARIANT_ID=str(args.variant), STRATEGY_FAMILY=self.spec['family'],
                        SAMPLE_ID=trial.name, RUN_ID=f'{args.run_id}__{trial.name}', RUN_TAG=args.run_id,
                        OUTPUT_PREFIX=str(trial / 'measurement'), DATASET_PREFIX=str(trial / 'dataset'),
                        REPLACE_DATASET_RUN='1', COMPILER_PROFILE_ID='0', COMPILER_PROFILE='llvm-o2-fixed',
                        ISA_MODE='scalar', MARCH=MARCH, OPT_LEVEL='O2', VECTORIZER='disabled-by-isa',
                        EXTRA_CFLAGS='', ACTUAL_ISA='scalar', VECTOR_INSTRUCTION_COUNT='0',
                        ROI_WARMUP_GUARD_INSTRUCTIONS='32', MAX_INSTR='2000000',
                        EMU_TIMEOUT_SECONDS=str(args.emu_timeout), PYTHONUNBUFFERED='1')
        sandbox = self.work / 'emu'
        status = run_command(['bash', str(sandbox / 'tools/run_operator_perf.sh'), str(self.app), 'operator_region'],
                             sandbox, self.env, trial / 'profile.log', args.emu_timeout * 4 + 180)
        if status:
            raise RuntimeError(f'测量退出码 {status}；见 {trial / "profile.log"}。不把采集故障标成策略失败。')
        measured = measurement_from_files(trial, self.metric_keys, self.expected_name, args.variant)
        return self.result | measured | {'status': 'measured'}


def measure(args, run, trial, source, spec, expected_name, metric_keys, build_only=False,
            host_sanitize=False, robust_host_tests=1):
    runner = MatmulExperimentRunner(args, run, trial, source, spec, expected_name, metric_keys,
                                    build_only, host_sanitize, robust_host_tests)
    return runner.run()


def llm_edit(args, prompt, trial):
    reply_path = trial / 'llm.json'
    if reply_path.is_file():
        return read_json(reply_path)['text']
    from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError
    client = OpenAI(api_key=os.environ['OPENAI_API_KEY'], base_url=args.base_url,
                    timeout=args.api_timeout, max_retries=0)
    write_json(trial / 'prompt.json', prompt)
    for attempt in range(args.api_attempts):
        try:
            if args.api_mode == 'responses':
                response = client.responses.create(model=args.model_id, input=prompt,
                                                   max_output_tokens=args.max_output_tokens)
                if response.status != 'completed':
                    raise ValueError('Responses 返回未完成结果，请检查 --max-output-tokens 或中转站接口后续跑')
                text = response.output_text
            else:
                response = client.chat.completions.create(model=args.model_id, messages=prompt,
                    **{args.chat_token_param: args.max_output_tokens})
                if response.choices[0].finish_reason == 'length':
                    raise ValueError('LLM 输出被截断，请提高 --max-output-tokens 后重试本轮')
                text = response.choices[0].message.content
            if not text:
                raise ValueError('LLM 返回空文本')
            usage = response.usage.model_dump() if response.usage else None
            write_json(reply_path, {'text': text, 'usage': usage, 'requested_model': args.model_id,
                                    'returned_model': response.model, 'response_id': response.id})
            return text
        except (APIConnectionError, APITimeoutError, APIStatusError) as error:
            code = getattr(error, 'status_code', None)
            retryable = code is None or code in (408, 409, 429) or code >= 500
            # 不持久化 exception body，以免中转站把认证信息回显进错误。
            write_json(trial / 'api_error.json', {'type': type(error).__name__, 'status_code': code,
                                                'attempt': attempt + 1, 'retryable': retryable})
            if not retryable or attempt + 1 == args.api_attempts:
                raise RuntimeError(f'API 请求失败（{type(error).__name__}, HTTP {code}）；结果已保留，可 --resume') from None
            print(f'  API 暂不可用，重试 {attempt + 2}/{args.api_attempts}', flush=True)
            time.sleep(min(2 ** (attempt + 1), 10))
    raise AssertionError('unreachable')


def make_prompt(source, context, state, spec, target):
    current = state['static']['current_parameter']
    edit = {'old': parameter_line(spec, current), 'new': parameter_line(spec, target)}
    return [
        {'role': 'system', 'content': '你是受约束的 C 内核参数编辑器。只实施给定的一个参数调整。只输出 old/new 两字段 JSON，'
         '逐字使用指定替换行，不输出完整源码、Markdown 或额外解释。不得修改算法、输入、校验逻辑、ROI、循环顺序或其他参数。'},
        {'role': 'user', 'content': json.dumps({'action_id': spec['action'], 'target_value': target,
         'state_before': state, 'kernel_context': context, 'required_edit': edit,
         'source_sha256': hashlib.sha256(source.encode()).hexdigest()}, ensure_ascii=False)}]


def register_run(run, manifest):
    """在线数据独立存档，只在算子入口登记运行；不自动混入历史配对训练集。"""
    path = ROOT / 'operators/matmul.json'
    record = read_json(path)
    validate_record(record)
    entries = record.setdefault('online_runs', [])
    entry = {'run_id': manifest['run_id'], 'status': manifest['status'],
             'manifest': relative(run / 'manifest.json', path.parent),
             'action_outcomes': relative(run / 'action_outcomes.jsonl', path.parent),
             'record_type': 'llm_parameter_trial', 'training_auto_imported': False}
    entries[:] = [e for e in entries if e['run_id'] != entry['run_id']] + [entry]
    validate_record(record)
    write_json(path, record)


def checkpoint(run, manifest):
    write_json(run / 'manifest.json', manifest)
    actions = [r['sample'] for r in manifest['rounds'] if 'sample' in r]
    validate_samples(actions)
    text = ''.join(json.dumps(s, ensure_ascii=False, allow_nan=False) + '\n' for s in actions)
    temporary = run / 'action_outcomes.jsonl.tmp'
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(run / 'action_outcomes.jsonl')
    write_json(run / 'best.json', manifest.get('current'))
    report(run, manifest)


def report(run, manifest):
    current, baseline = manifest.get('current'), manifest.get('baseline')
    lines = ['# MatMul 森林 + LLM 单参数迭代', '', f'运行状态：{manifest["status"]}', '',
             '森林固定，不接 Bandit，不在线重训。只调整已训练模板中的一个已有参数。', '',
             '本次仍是同类小工作负载的工程闭环试跑，不是独立泛化评估，也不是新优化大类发现。', '']
    if baseline and current:
        lines += [f'初始 ROI 周期：{baseline["cycles"]}；最佳周期：{current["cycles"]}；'
                  f'相对本次重新测量起点加速：{baseline["cycles"] / current["cycles"]:.4f}×。', '']
    usages = [read_json(p).get('usage') for p in sorted(run.glob('round-*/llm.json'))]
    known_usages = [u for u in usages if u and isinstance(u.get('total_tokens'), int)]
    lines += [f'已保存 LLM 响应 {len(usages)} 次；其中 {len(known_usages)} 次返回了 total_tokens，'
              f'已知合计 {sum(u["total_tokens"] for u in known_usages)} tokens（不估算中转站费用）。', '']
    lines += ['| 轮次 | 参数变化 | 预测周期收益 | 测量周期 | 接受 | 状态 |', '|---|---|---:|---:|---|---|']
    for row in manifest['rounds']:
        lines.append(f'| {row["round"]} | {row["before_parameter"]} → {row["target"]} | '
                     f'{row["predicted_gain"]:.2%} | {row.get("cycles_after", "—")} | '
                     f'{"是" if row["accepted"] else "否"} | {row["status"]} |')
    lines += ['', f'停止原因：{manifest.get("stop_reason", "尚未结束")}。', '',
              '每轮 prompt.json/llm.json 保存请求、模型返回及 token usage；compile.log、host.log、profile.log、'
              'measurement* 和 dataset* 保存编译、正确性与真实 RTL 证据。API 重试或中断存在服务端已计费但本地未收到的可能。', '',
              'action_outcomes.jsonl 仅包含真实完成的动作结果；采集故障不作为错误策略标签。'
              '新数据不会自动拼入历史配对集，后续训练需按整个运行谱系分组。', '',
              'work/ 中的 AM、采集脚本和配置为运行副本；emu 二进制只读引用原件。原 emu 目录不产生本次新文件。']
    (run / '分析.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def prepare(args):
    import joblib
    if args.model is None:
        choices = sorted((ROOT / 'models/forest/matmul').glob(f'*-{args.model_kind}/forest.joblib'),
                         key=lambda p: (p.stat().st_mtime_ns, str(p)))
        if not choices:
            raise ValueError('没有已训练森林，请先运行 run_matmul_training.sh')
        args.model = choices[-1]
    args.model = args.model.resolve()
    bundle = joblib.load(args.model)
    training = next((p for p in sorted((ROOT / 'data/processed').glob('*.jsonl'))
                     if sha(p) == bundle['metadata']['input_sha256']), None)
    if training is None:
        raise ValueError('找不到与模型输入哈希匹配的训练集，不能验证起点/模板范围')
    samples = [json.loads(s) for s in training.read_text(encoding='utf-8').splitlines() if s.strip()]
    spec = family_spec(args.variant)
    seed = next((s for s in samples if s['base_version_id'].startswith(f'v{args.variant}_')), None)
    if seed is None or seed['state_before']['static']['template_family'] != spec['family']:
        raise ValueError('起点不在该森林训练范围内')
    source_path = args.matmul_root / 'main.c'
    if sha(source_path) != AUDITED_SOURCE_SHA256:
        raise ValueError('必须使用正式 129 版本历史源码，不可使用本地扩展的 309 版本')
    source, context = insert_slot(source_path.read_text(encoding='utf-8'), spec)
    candidate_scores(bundle, seed['state_before'], spec, set())
    for name in TOOLS:
        if not (args.emu_root / 'tools' / name).is_file():
            raise ValueError(f'缺少 emu 采集工具 {name}')
    for binary in (args.emu_root / 'bin/emu', args.llvm_root / 'bin/clang'):
        if not os.access(binary, os.X_OK):
            raise ValueError(f'工具不可执行：{binary}')
    if not (args.am_root / 'Makefile.app').is_file() or not (args.emu_root / 'config/XiangShan.ini').is_file():
        raise ValueError('缺少 AM 或 DRAMSim 配置')
    if any(shutil.which(x) is None for x in ('make', 'gcc', 'bash', 'timeout', 'python3')):
        raise ValueError('需要 make、gcc、bash、timeout、python3')
    name = next(r['name'] for r in csv_rows(args.matmul_root / 'variants.csv') if int(r['id']) == args.variant)
    inputs = {'model': sha(args.model), 'source': sha(source_path), 'training': sha(training),
              'makefile': sha(args.matmul_root / 'Makefile'), 'emu': sha(args.emu_root / 'bin/emu'),
              'config': sha(args.emu_root / 'config/XiangShan.ini'), 'script': sha(Path(__file__)),
              'compiler': sha(args.llvm_root / 'bin/clang'),
              'am_library': sha(args.am_root / 'am/build/am-riscv64-xs.a'),
              'klib_library': sha(args.am_root / 'libs/klib/build/klib-riscv64-xs.a')}
    inputs.update({f'tool:{n}': sha(args.emu_root / 'tools' / n) for n in TOOLS})
    return bundle, seed, spec, source, context, name, inputs


def require_api(args):
    if not args.model_id or not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('请设置 MODEL_ID 和 OPENAI_API_KEY；预检查、仅编译、仅测量起点不需要 API')
    try:
        import openai  # noqa: F401
    except ImportError:
        raise ValueError('缺少 openai，请用 .venv/bin/python -m pip install -r requirements-llm.txt') from None


def execute(args):
    if sys.platform != 'linux':
        raise ValueError('请在 WSL/Linux 中运行 bash scripts/run_matmul_loop.sh')
    run = ROOT / 'runs/online/matmul' / args.run_id
    if args.resume:
        saved = read_json(run / 'manifest.json')
        # 模型/起点/API 模式等锁定，恢复时只从当前环境重新读密钥。
        operational = {'max_output_tokens', 'api_timeout', 'api_attempts', 'emu_timeout', 'build_timeout'}
        explicit = {t.split('=')[0][2:].replace('-', '_') for t in sys.argv[1:] if t.startswith('--')}
        for key, value in saved['configuration'].items():
            if key in operational and key in explicit:
                continue
            setattr(args, key, Path(value) if key in ('model', 'emu_root', 'matmul_root', 'am_root', 'llvm_root') else value)
    elif run.exists():
        raise ValueError('run-id 已存在；使用 --resume --run-id 原编号，或换一个新编号')
    bundle, seed, spec, source, context, name, inputs = prepare(args)
    print(f'森林：{args.model}\n起点：v{args.variant} {spec["family"]}，参数 {spec["parameter"]}；最多 {args.rounds} 轮', flush=True)
    if args.preflight:
        options = candidate_scores(bundle, seed['state_before'], spec, set())
        print('预检查通过；未请求 API、未编译、未运行 emu。以下预测使用历史起点特征，仅供检查：', flush=True)
        print(json.dumps(options, ensure_ascii=False, indent=2))
        return
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                     if k not in ('run_id', 'resume', 'preflight')}
    if args.resume:
        manifest = saved
        if manifest['inputs'] != inputs:
            raise ValueError('源码、固定模型、采集工具或本脚本已变化，不能混入同一次运行')
        if manifest['status'] == 'complete':
            register_run(run, manifest)
            print(f'该运行已完成：{run / "分析.md"}')
            return
        manifest['configuration'] = configuration
    else:
        import sklearn, numpy, joblib
        manifest = {'run_id': args.run_id, 'status': 'running', 'configuration': configuration,
                    'inputs': inputs, 'record_type': 'llm_parameter_trial', 'rounds': [],
                    'attempted': [spec['parameter']],
                    'versions': {'python': sys.version, 'sklearn': sklearn.__version__,
                                 'numpy': numpy.__version__, 'joblib': joblib.__version__}}
    if not args.build_only and not getattr(args, 'baseline_only', False):
        require_api(args)
    run.mkdir(parents=True, exist_ok=True)
    manifest['status'] = 'running'
    checkpoint(run, manifest)
    try:
        if not manifest.get('baseline'):
            print('[起点] 重新编译并测量本次初始实现', flush=True)
            baseline = measure(args, run, run / 'baseline', source, spec, name, bundle['metric_keys'], args.build_only)
            if args.build_only:
                if baseline['status'] != 'build_only':
                    raise RuntimeError('编译或主机正确性检查失败，请查看 baseline/ 下日志')
                manifest.update(status='build_only', stop_reason='完成编译和主机正确性检查；未调用 API/emu')
                checkpoint(run, manifest)
                print(f'编译及主机验证通过：{run / "baseline"}；未调用 API/emu', flush=True)
                return
            if baseline['status'] != 'measured':
                raise RuntimeError('本次起点未通过正确性/测量，不能开始迭代')
            manifest['baseline'] = baseline
            manifest['current'] = {'version_id': f'online-{args.run_id}-baseline', 'parameter': spec['parameter'],
                                   'source': str(run / 'baseline/app/main.c'), **baseline}
            checkpoint(run, manifest)
        if getattr(args, 'baseline_only', False):
            manifest.update(status='complete', stop_reason='仅完成独立起点 RTL 测量；未调用 API，未执行优化轮次')
            checkpoint(run, manifest)
            register_run(run, manifest)
            print(f'起点真实测量通过：{run / "分析.md"}；未调用 API', flush=True)
            return
        for index in range(len(manifest['rounds']) + 1, args.rounds + 1):
            current = manifest['current']
            state = copy.deepcopy(seed['state_before'])
            state['metrics'] = current['metrics']
            state['static']['current_parameter'] = current['parameter']
            # 旧森林未训练 history/dynamic，不临时添加新输入键。
            options = candidate_scores(bundle, state, spec, set(manifest['attempted']))
            if not options or options[0]['predicted_gain'] <= 0:
                manifest['stop_reason'] = '没有未尝试且预测正收益的动作，森林选择保持不变'
                break
            trial = run / f'round-{index:02d}'
            trial.mkdir(exist_ok=True)
            proposal = {'state_before': state, 'base_version_id': current['version_id'],
                        'candidates': options, 'selected': options[0]}
            if (trial / 'proposal.json').is_file() and read_json(trial / 'proposal.json') != proposal:
                raise ValueError('恢复时的动作建议与已保存建议不同')
            write_json(trial / 'proposal.json', proposal)
            target = options[0]['target']
            print(f'[轮 {index}/{args.rounds}] {spec["action"]}: {current["parameter"]} → {target}，'
                  f'预测周期收益 {options[0]["predicted_gain"]:.2%}', flush=True)
            source = Path(current['source']).read_text(encoding='utf-8')
            reply = llm_edit(args, make_prompt(source, context, state, spec, target), trial)
            row = {'round': index, 'before_parameter': current['parameter'], 'target': target,
                   'predicted_gain': options[0]['predicted_gain'], 'accepted': False}
            try:
                candidate = apply_edit(source, reply, spec, current['parameter'], target)
            except (ValueError, TypeError) as error:
                row.update(status='llm_edit_rejected', error=str(error))
            else:
                outcome = measure(args, run, trial, candidate, spec, name, bundle['metric_keys'])
                row['status'] = outcome['status']
                if outcome['status'] == 'measured':
                    gain = 1 - outcome['cycles'] / current['cycles']
                    row.update(cycles_after=outcome['cycles'], measured_gain=gain, accepted=gain > args.min_gain)
                sample = {'operator_id': 'matmul', 'sample_id': f'online-{args.run_id}-r{index}',
                    'record_type': 'llm_parameter_trial', 'group_id': f'online-{args.run_id}',
                    'base_version_id': current['version_id'], 'result_version_id': f'online-{args.run_id}-r{index}',
                    'topk_version': TOPK_VERSION, 'action_id': spec['action'],
                    'action_parameters': {'target_value': target}, 'state_before': state,
                    'outcome': {'compile_ok': outcome['compile_ok'], 'correct': outcome['correct'],
                                'cycles_before': current['cycles'], 'cycles_after': outcome.get('cycles')},
                    'provenance': {'run_manifest': str(run / 'manifest.json'), 'trial': str(trial),
                                   'model_sha256': inputs['model'], 'model_id': args.model_id,
                                   'base_source_sha256': current['source_sha256'],
                                   'result_source_sha256': outcome['source_sha256']}}
                validate_samples([sample])
                row['sample'] = sample
                if row['accepted']:
                    manifest['current'] = {'version_id': f'online-{args.run_id}-r{index}', 'parameter': target,
                                           'source': str(trial / 'app/main.c'), **outcome}
            manifest['attempted'].append(target)
            manifest['rounds'].append(row)
            checkpoint(run, manifest)
            print(f'  {row["status"]}，{"接受新实现" if row["accepted"] else "保留上一版"}', flush=True)
        manifest.update(status='complete')
        manifest.setdefault('stop_reason', '已达到最大轮数预算')
        checkpoint(run, manifest)
        register_run(run, manifest)
        print(f'完成。中文报告：{run / "分析.md"}\n最佳实现：{manifest["current"]["source"]}', flush=True)
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                        last_error_type=type(error).__name__)
        checkpoint(run, manifest)
        register_run(run, manifest)
        print(f'进度已保存。继续命令：bash scripts/run_matmul_loop.sh --run-id {args.run_id} --resume', flush=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    home_work = Path.home() / 'xsai-work'
    p.add_argument('--run-id', default='matmul-loop-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    p.add_argument('--model', type=Path, help='固定 forest.joblib；默认本地最新的指定种类模型')
    p.add_argument('--model-kind', choices=['top14', 'static'], default='top14')
    p.add_argument('--variant', type=int, default=69, help='起始历史模板编号，默认 stripmine_i，参数 2')
    p.add_argument('--rounds', type=int, default=5, help='最多调用 LLM 的轮数，可提前保持不变')
    p.add_argument('--min-gain', type=float, default=.005, help='实际周期降低超过此比例才接受，默认 0.5%%')
    p.add_argument('--emu-root', type=Path, default=home_work / 'xsai-emu')
    p.add_argument('--matmul-root', type=Path, default=home_work / 'xsai-matmul')
    p.add_argument('--am-root', type=Path, default=home_work / 'nexus-am')
    p.add_argument('--llvm-root', type=Path, default=home_work / 'llvm')
    p.add_argument('--model-id', default=os.environ.get('MODEL_ID', 'gpt-5.6-sol'),
                   help='LLM 模型 ID；默认固定为 gpt-5.6-sol，可通过 MODEL_ID 明确覆盖')
    p.add_argument('--base-url', default=os.environ.get('MODEL_API_URL', os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')))
    p.add_argument('--api-mode', choices=['chat', 'responses'], default='chat')
    p.add_argument('--chat-token-param', choices=['max_tokens', 'max_completion_tokens'], default='max_tokens')
    p.add_argument('--max-output-tokens', type=int, default=2048)
    p.add_argument('--api-timeout', type=int, default=120)
    p.add_argument('--api-attempts', type=int, default=3)
    p.add_argument('--emu-timeout', type=int, default=900)
    p.add_argument('--build-timeout', type=int, default=300)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--build-only', action='store_true')
    p.add_argument('--baseline-only', action='store_true', help='只重新测量初始实现，运行 emu 但不请求 API')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if (not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) or args.rounds < 1 or
        not math.isfinite(args.min_gain) or not 0 <= args.min_gain < 1 or
        any(getattr(args, k) < 1 for k in ('api_timeout', 'api_attempts', 'emu_timeout', 'build_timeout', 'max_output_tokens'))):
        p.error('运行编号不能含路径；轮数/超时/重试/token 上限为正；0 <= min-gain < 1')
    if sum((args.preflight, args.build_only, args.baseline_only)) > 1:
        p.error('preflight、build-only 与 baseline-only 不能同时使用')
    if sys.platform != 'linux':
        p.error('请在 WSL/Linux 中运行 bash scripts/run_matmul_loop.sh')
    for key in ('emu_root', 'matmul_root', 'am_root', 'llvm_root'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    # 同一工程只启动一个在线循环，避免恢复/台账并发写入。
    import fcntl
    lock = ROOT / 'runs/online/.loop.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('已有在线迭代进程在运行，请勿重复启动')
        try:
            execute(args)
        except (ValueError, OSError, RuntimeError) as error:
            raise SystemExit(str(error)) from None


if __name__ == '__main__':
    main()
