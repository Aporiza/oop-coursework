#!/usr/bin/env python3
"""LLM 分层提出 MatMul 单动作，隔离验证并采集真实香山 RTL 样本。"""
import argparse
import copy
import itertools
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from experiment_data import read_json, validate_samples, write_json
from run_matmul_loop import (ROOT, TOOLS, family_spec, llm_edit, measure,
                             sha, csv_rows)
from run_matmul_training import AUDITED_SOURCE_SHA256, TOPK_VERSION

CATALOG_PATH = ROOT / 'config/matmul-strategy-catalog.json'
RECORD_PATH = ROOT / 'operators/matmul.json'


def load_catalog(path=CATALOG_PATH):
    catalog = read_json(path)
    actions = {}
    for direction in catalog['directions']:
        for item in direction['actions']:
            action = dict(item, direction_id=direction['id'], direction_name=direction['name_zh'],
                          direction_hypothesis=direction['hypothesis'])
            if action['id'] in actions:
                raise ValueError(f"重复 action_id: {action['id']}")
            actions[action['id']] = action
    return catalog, actions


def metric_context(record, metrics):
    topk = record['global_topk']
    version = next(v for v in topk['versions'] if v['version'] == topk['active_version'])
    rows = []
    for item in version['metrics']:
        key = item['feature_id']
        rows.append({'rank': int(item['rank']), 'feature_id': key, 'value': metrics.get(key),
                     'unit': item.get('unit'), 'kind': item.get('kind'),
                     'meaning': item.get('formula') or item.get('event_name') or item.get('name'),
                     'semantic_confidence': item.get('semantic_confidence')})
    if len(rows) != 14 or any(row['feature_id'] not in metrics for row in rows):
        raise ValueError('活动 Top-K 必须正好 14 项，并且每项都需来自本轮真实测量')
    return rows


def _action_key(action_id, params):
    return json.dumps([action_id, params], ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def candidate_hierarchy(catalog, actions, attempted):
    hierarchy = []
    for direction in catalog['directions']:
        options = []
        for ref in direction['actions']:
            action = actions[ref['id']]
            keys = list(action['parameter_options'])
            value_lists = [action['parameter_options'][key] for key in keys]
            combinations = (dict(zip(keys, values)) for values in itertools.product(*value_lists)) if keys else iter([{}])
            for params in combinations:
                if _action_key(action['id'], params) in attempted:
                    continue
                options.append({'action_id': action['id'], 'name_zh': action['name_zh'],
                    'measure': action['measure'], 'action_parameters': params})
        if options:
            hierarchy.append({'id': direction['id'], 'name_zh': direction['name_zh'],
                'hypothesis': direction['hypothesis'], 'actions': options})
    return hierarchy


def prompt_for(state, evidence, catalog, actions, attempted, history, round_index):
    hierarchy = candidate_hierarchy(catalog, actions, attempted)
    if not hierarchy:
        return None
    prior = [{key: row.get(key) for key in ('round', 'direction_id', 'action_id',
              'action_parameters', 'status', 'measured_gain', 'accepted')}
             for row in history if row.get('action_id')]
    payload = {'round': round_index, 'state_before': state, 'topk_evidence': evidence,
               'candidate_hierarchy': hierarchy, 'previous_trials': prior,
               'contract': '你要从某个大方向中挑一个具体措施，再挑该措施的一组白名单参数；每轮只能做一个动作。'
                   'Top-K 是观测证据，不是因果证明；不得把相关性说成已确认的硬件瓶颈。'
                   '候选代码会在独立副本中编译、做正确性检查并由香山 RTL emu 测量，ROI 包含动作本身的额外计算。'}
    return [
        {'role': 'system', 'content': '你是香山 RISC-V CPU 上的 C 矩阵乘法优化研究员。根据当前白盒指标和历史实测，先选择最值得验证的优化大方向，再选一个未尝试的具体措施及其一组允许参数。'
         '本轮候选清单以外的组合不可提出。只输出 JSON：direction_id, action_id, action_parameters, hypothesis。不得返回 C 代码；代码由受限白名单代码生成器构造。'},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]


def parse_proposal(reply, catalog, actions, attempted):
    text = reply.strip()
    if text.startswith('\x60\x60\x60') and text.endswith('\x60\x60\x60'):
        text = '\n'.join(text.splitlines()[1:-1])
    proposal = json.loads(text)
    if set(proposal) != {'direction_id', 'action_id', 'action_parameters', 'hypothesis'}:
        raise ValueError('LLM JSON 字段不匹配')
    action = actions.get(proposal['action_id'])
    if not action or proposal['direction_id'] != action['direction_id']:
        raise ValueError('LLM 选择了未知动作，或方向和动作不匹配')
    if not any(d['id'] == proposal['direction_id'] for d in catalog['directions']):
        raise ValueError('LLM 选择了未知优化方向')
    params, options = proposal['action_parameters'], action['parameter_options']
    if not isinstance(params, dict) or set(params) != set(options):
        raise ValueError('动作参数键不符合目录定义')
    for key, allowed in options.items():
        if type(params[key]) is not type(allowed[0]) or params[key] not in allowed:
            raise ValueError(f'{key} 不在动作白名单 {allowed!r}')
    if _action_key(action['id'], params) in attempted:
        raise ValueError('LLM 重复提出本运行中已尝试的动作参数组合')
    if not isinstance(proposal['hypothesis'], str) or not proposal['hypothesis'].strip():
        raise ValueError('LLM 必须给出可检验的优化假设')
    return proposal


def generate_body(action, params):
    kind = action['codegen']
    if kind == 'loop_reordering':
        order = params['loop_order']
        index = {char: name for char, name in zip(order, ('x', 'y', 'z'))}
        i, j, k = index['i'], index['j'], index['k']
        return ('  zero_output();\n'
                f'  for (int {order[0]} = 0; {order[0]} < N; {order[0]}++) {{\n'
                f'    for (int {order[1]} = 0; {order[1]} < N; {order[1]}++) {{\n'
                f'      for (int {order[2]} = 0; {order[2]} < N; {order[2]}++) {{\n'
                f'        matrix_c[{i}][{j}] += matrix_a[{i}][{k}] * matrix_b[{k}][{j}];\n'
                '      }\n    }\n  }')
    if kind == 'loop_blocking':
        tile = params['tile_size']
        return (f'  zero_output();\n  for (int ii = 0; ii < N; ii += {tile}) {{\n'
                f'    for (int jj = 0; jj < N; jj += {tile}) {{\n'
                f'      for (int kk = 0; kk < N; kk += {tile}) {{\n'
                f'        for (int i = ii; i < ii + {tile} && i < N; i++) {{\n'
                f'          for (int j = jj; j < jj + {tile} && j < N; j++) {{\n'
                '            int sum = matrix_c[i][j];\n'
                f'            for (int k = kk; k < kk + {tile} && k < N; k++) {{\n'
                '              sum += matrix_a[i][k] * matrix_b[k][j];\n'
                '            }\n            matrix_c[i][j] = sum;\n'
                '          }\n        }\n      }\n    }\n  }')
    if kind == 'local_b_transpose':
        return ('  int local_b[N][N];\n'
                '  for (int k = 0; k < N; k++) {\n'
                '    for (int j = 0; j < N; j++) local_b[j][k] = matrix_b[k][j];\n'
                '  }\n'
                '  for (int i = 0; i < N; i++) {\n'
                '    for (int j = 0; j < N; j++) {\n'
                '      int sum = 0;\n'
                '      for (int k = 0; k < N; k++) sum += matrix_a[i][k] * local_b[j][k];\n'
                '      matrix_c[i][j] = sum;\n'
                '    }\n  }')
    if kind == 'register_microtile':
        width = params['micro_n']
        return (f'  for (int i = 0; i < N; i++) {{\n'
                f'    for (int j = 0; j < N; j += {width}) {{\n'
                f'      int acc[{width}] = {{0}};\n'
                '      for (int k = 0; k < N; k++) {\n'
                '        int a = matrix_a[i][k];\n'
                f'        for (int q = 0; q < {width}; q++) acc[q] += a * matrix_b[k][j + q];\n'
                '      }\n'
                f'      for (int q = 0; q < {width}; q++) matrix_c[i][j + q] = acc[q];\n'
                '    }\n  }')
    if kind == 'k_unrolling':
        width = params['unroll_factor']
        terms = '\n'.join(f'          sum += matrix_a[i][k + {q}] * matrix_b[k + {q}][j];' for q in range(width))
        return ('  for (int i = 0; i < N; i++) {\n'
                '    for (int j = 0; j < N; j++) {\n'
                '      int sum = 0;\n'
                f'      for (int k = 0; k < N; k += {width}) {{\n{terms}\n'
                '      }\n      matrix_c[i][j] = sum;\n'
                '    }\n  }')
    if kind == 'j_unrolling':
        width = params['unroll_factor']
        terms = '\n'.join(f'            matrix_c[i][j + {q}] += a * matrix_b[k][j + {q}];' for q in range(width))
        return ('  zero_output();\n'
                '  for (int i = 0; i < N; i++) {\n'
                '    for (int k = 0; k < N; k++) {\n'
                '      int a = matrix_a[i][k];\n'
                f'      for (int j = 0; j < N; j += {width}) {{\n{terms}\n'
                '      }\n    }\n  }')
    raise ValueError(f'未审核的代码生成器: {kind}')


def replace_active_body(source, variant, body):
    spec = family_spec(variant)
    marker = ('#elif (MATMUL_VARIANT >= 6 && MATMUL_VARIANT <= 8) || MATMUL_VARIANT == 10'
              if spec['ids'][0] == 6 else f'#elif MATMUL_VARIANT >= {spec["ids"][0]} && MATMUL_VARIANT <= {spec["ids"][-1]}')
    start = source.index(marker)
    signature = 'static void matmul_selected(void) {'
    function = source.index(signature, start)
    opening, depth, end = function + len(signature) - 1, 0, None
    for pos in range(opening, len(source)):
        if source[pos] == '{': depth += 1
        elif source[pos] == '}':
            depth -= 1
            if depth == 0:
                end = pos
                break
    if end is None:
        raise ValueError('活动函数括号不平衡')
    return source[:opening + 1] + '\n' + body + '\n' + source[end:]


def make_state(metrics, variant, round_number, previous_action=None, previous_direction=None):
    base = family_spec(variant)
    return {'metrics': metrics,
            'static': {'M': 16, 'N': 16, 'K': 16, 'dtype': 'int32', 'repeat': 3,
                       'template_family': 'hierarchical_llm_generated', 'base_template_family': base['family'],
                       'loop_order': base['order'], 'initial_variant': variant,
                       'global_topk_version': TOPK_VERSION},
            'history': {'round': round_number - 1, 'previous_action': previous_action or 'none',
                        'previous_direction': previous_direction or 'none'}, 'dynamic': {}}


def required_environment(args):
    import sklearn, numpy, joblib
    catalog, actions = load_catalog()
    record = read_json(RECORD_PATH)
    topk = next(v for v in record['global_topk']['versions']
                if v['version'] == record['global_topk']['active_version'])
    metric_keys = [m['feature_id'] for m in topk['metrics']]
    if topk['version'] != TOPK_VERSION or len(metric_keys) != 14 or len(set(metric_keys)) != 14:
        raise ValueError('活动 Top-K 不是审核通过的单版本 Top-14')
    source_path = args.matmul_root / 'main.c'
    if sha(source_path) != AUDITED_SOURCE_SHA256:
        raise ValueError('起始源码 SHA-256 不匹配已审核的 129 版本副本')
    required = [args.matmul_root / 'Makefile', args.matmul_root / 'variants.csv',
                args.emu_root / 'bin/emu', args.emu_root / 'config/XiangShan.ini',
                args.am_root / 'Makefile.app', args.llvm_root / 'bin/clang']
    required += [args.emu_root / 'tools' / name for name in TOOLS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError('环境文件缺失：' + ', '.join(missing))
    spec = family_spec(args.variant)
    name = next(r['name'] for r in csv_rows(args.matmul_root / 'variants.csv')
                if int(r['id']) == args.variant)
    source = source_path.read_text(encoding='utf-8')
    inputs = {'source_sha256': sha(source_path), 'catalog_sha256': sha(CATALOG_PATH),
        'topk_record_sha256': sha(RECORD_PATH), 'script_sha256': sha(Path(__file__)),
        'measurement_script_sha256': sha(ROOT / 'scripts/run_matmul_loop.py'),
        'training_contract_sha256': sha(ROOT / 'scripts/experiment_data.py'),
        'topk_contract_sha256': sha(ROOT / 'scripts/run_matmul_training.py'),
        'makefile_sha256': sha(args.matmul_root / 'Makefile'),
        'emu_sha256': sha(args.emu_root / 'bin/emu'),
        'emu_config_sha256': sha(args.emu_root / 'config/XiangShan.ini'),
        'compiler_sha256': sha(args.llvm_root / 'bin/clang')}
    inputs.update({f'tool:{tool}': sha(args.emu_root / 'tools' / tool) for tool in TOOLS})
    versions = {'python': sys.version, 'sklearn': sklearn.__version__,
                'numpy': numpy.__version__, 'joblib': joblib.__version__}
    return catalog, actions, record, metric_keys, source, spec, name, inputs, versions


def _report_strategy(run, manifest):
    baseline, current = manifest.get('baseline'), manifest.get('current')
    lines = ['# MatMul 分层 LLM 优化探索', '',
        f'运行状态：{manifest["status"]}；模型：{manifest["model_id"]}；工作负载：N=16 int32；Top-K：{TOPK_VERSION}。',
        'LLM 每轮选择大方向、具体措施和白名单参数；代码生成器创建实现，经编译、正确性检查后用香山 RTL emu 测量。',
        'Top-K 只是观测证据，不是已证实的因果瓶颈；额外转置等成本必须落在相同 ROI 中。', '']
    if baseline and current:
        lines.append(f'起点周期：{baseline["cycles"]}；当前接受版本周期：{current["cycles"]}；'
                     f'相对起点加速比：{baseline["cycles"] / current["cycles"]:.4f}×。')
    lines += ['', '|轮|优化大方向|具体措施|参数|测量状态|周期收益|接纳|',
              '|---:|---|---|---|---|---:|---|']
    for row in manifest.get('rounds', []):
        gain = f'{row["measured_gain"]:.2%}' if 'measured_gain' in row else '—'
        lines.append(f'|{row["round"]}|{row.get("direction_name", row.get("direction_id", "—"))}|'
            f'{row.get("action_name", row.get("action_id", "—"))}|'
            f'{json.dumps(row.get("action_parameters", {}), ensure_ascii=False)}|{row["status"]}|{gain}|'
            f'{"是" if row.get("accepted") else "否"}|')
    usages = [read_json(p).get('usage', {}).get('total_tokens')
              for p in sorted(run.glob('round-*/llm.json'))]
    known = [n for n in usages if isinstance(n, int)]
    lines += ['', f'有效动作样本：{sum("sample" in row for row in manifest.get("rounds", []))}；'
        f'LLM 响应数：{len(usages)}；已知 token 合计：{sum(known)}。',
        f'停止原因：{manifest.get("stop_reason", "运行尚未结束")}。',
        'API/emu 基础设施错误不标为策略失败。每个 run 是一条独立谱系，森林评估必须按 run_id 整组留出。',
        '测量器 result.json 保留原始结果；策略摘要单独写到 round-summary.json。', '']
    (run / '分析.md').write_text('\n'.join(lines), encoding='utf-8')


def _checkpoint_strategy(run, manifest):
    samples = [row['sample'] for row in manifest.get('rounds', []) if 'sample' in row]
    validate_samples(samples)
    temp = run / 'action_outcomes.jsonl.tmp'
    temp.write_text(''.join(json.dumps(s, ensure_ascii=False, allow_nan=False) + '\n'
                              for s in samples), encoding='utf-8')
    temp.replace(run / 'action_outcomes.jsonl')
    write_json(run / 'manifest.json', manifest)
    if manifest.get('current'):
        write_json(run / 'best.json', {k: v for k, v in manifest['current'].items() if k != 'source_relpath'})
        source_path = run / manifest['current']['source_relpath']
        write_json(run / 'best-source.json', {'source': source_path.read_text(encoding='utf-8'),
            'source_sha256': sha(source_path)})
    _report_strategy(run, manifest)


def _make_strategy_sample(run, args, index, current, state, action, proposal, outcome, accepted):
    result_id = f'{args.run_id}-r{index}'
    sample = {'operator_id': 'matmul', 'sample_id': result_id, 'group_id': args.run_id,
        'base_version_id': current['version_id'], 'result_version_id': result_id, 'topk_version': TOPK_VERSION,
        'direction_id': action['direction_id'], 'action_id': action['id'],
        'action_parameters': proposal['action_parameters'], 'state_before': copy.deepcopy(state),
        'outcome': {'compile_ok': bool(outcome.get('compile_ok', False)), 'correct': outcome.get('correct'),
            'cycles_before': current['cycles'],
            'cycles_after': outcome.get('cycles') if outcome.get('status') == 'measured' else None},
        'provenance': {'record_type': 'hierarchical_llm_codegen_trial', 'run_id': args.run_id,
            'round': index, 'direction_name': action['direction_name'], 'action_name': action['name_zh'],
            'direction_hypothesis': action['direction_hypothesis'], 'hypothesis': proposal['hypothesis'],
            'trial': str(run / f'round-{index:02d}'), 'model_id': args.model_id,
            'accepted_as_next_state': accepted, 'source_sha256': outcome.get('source_sha256'),
            'binary_sha256': outcome.get('binary_sha256'), 'measurement_evidence': outcome.get('evidence')}}
    validate_samples([sample])
    return sample


def execute(args):
    run = ROOT / 'runs/online/matmul-strategy' / args.run_id
    if args.resume:
        manifest_path = run / 'manifest.json'
        if not manifest_path.is_file():
            raise ValueError(f'找不到可续跑清单：{manifest_path}')
        saved = read_json(manifest_path)
        if saved.get('record_type') != 'hierarchical_llm_codegen_trials' or saved.get('run_id') != args.run_id:
            raise ValueError('运行清单类型或 run-id 不匹配')
        explicit = getattr(args, '_explicit', set())
        mutable = {'rounds', 'min_gain', 'emu_timeout', 'build_timeout',
                   'api_timeout', 'api_attempts', 'max_output_tokens'}
        for key, value in saved['configuration'].items():
            if key in mutable and key in explicit:
                continue
            if hasattr(args, key):
                setattr(args, key, Path(value) if key in {'emu_root', 'matmul_root', 'am_root', 'llvm_root'} else value)
        args._saved_manifest = saved
        if args.rounds < len(saved.get('rounds', [])):
            raise ValueError('--rounds 不能小于已经完成的轮数')
    elif run.exists() and not args.preflight:
        raise ValueError(f'运行目录已存在；用 --resume 续跑或改用新 run-id：{run}')

    catalog, actions, record, metric_keys, initial_source, spec, expected_name, inputs, versions = required_environment(args)
    if args.preflight:
        try:
            import openai  # noqa: F401
            sdk = '已安装'
        except ImportError:
            sdk = '未安装（正式运行前安装 requirements-llm.txt）'
        key = '已设置' if os.environ.get('OPENAI_API_KEY') else '未设置（正式运行前需要）'
        print(f'预检通过：{len(catalog["directions"])} 个方向、{len(actions)} 项具体措施、'
              f'{sum(len(d["actions"]) for d in catalog["directions"])} 个动作类别、Top-14 {len(metric_keys)} 项。')
        print(f'模型：{args.model_id}；SDK：{sdk}；API Key：{key}。')
        print('只读检查完成：没有创建运行目录、请求 API、编译或启动 emu。')
        return

    if args.resume:
        manifest = args._saved_manifest
        if manifest.get('status') == 'complete':
            print(f'该运行已完成：{run / "分析.md"}')
            return
        if manifest.get('inputs') != inputs:
            raise ValueError('源码、策略目录、Top-K、工具或编译器已变化；请用新 run-id')
    else:
        if run.exists():
            raise ValueError(f'运行目录已存在；用 --resume 续跑或改用新 run-id：{run}')
    from run_matmul_loop import require_api
    require_api(args)

    if not args.resume:
        import sklearn, numpy, joblib
        configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                         if k not in {'run_id', 'resume', 'preflight', '_explicit'}}
        manifest = {'run_id': args.run_id, 'status': 'running', 'record_type': 'hierarchical_llm_codegen_trials',
            'model_id': args.model_id, 'topk_version': TOPK_VERSION, 'variant': args.variant,
            'rounds_requested': args.rounds, 'directions': [d['id'] for d in catalog['directions']],
            'configuration': configuration, 'inputs': inputs, 'rounds': [], 'attempted': [],
            'versions': versions | {'python': sys.version, 'sklearn': sklearn.__version__,
                                    'numpy': numpy.__version__, 'joblib': joblib.__version__}}
        run.mkdir(parents=True, exist_ok=False)
        _checkpoint_strategy(run, manifest)

    try:
        if not manifest.get('baseline'):
            baseline = measure(args, run, run / 'baseline', initial_source, spec, expected_name, metric_keys)
            if baseline.get('status') != 'measured':
                raise RuntimeError(f'起点测量失败：{baseline.get("status")}')
            manifest['baseline'] = baseline
            manifest['current'] = {'version_id': f'{args.run_id}-baseline', 'cycles': baseline['cycles'],
                'metrics': baseline['metrics'], 'source_sha256': baseline['source_sha256'],
                'source_relpath': 'baseline/app/main.c'}
            manifest['baseline_state'] = make_state(baseline['metrics'], args.variant, 1)
            _checkpoint_strategy(run, manifest)

        attempted = {_action_key(row['action_id'], row['action_parameters'])
                     for row in manifest.get('rounds', [])
                     if row.get('action_id') and row.get('action_parameters') is not None}
        for index in range(len(manifest.get('rounds', [])) + 1, args.rounds + 1):
            current = manifest['current']
            state = copy.deepcopy(manifest.get('current_state', manifest['baseline_state']))
            source_path = run / current['source_relpath']
            if not source_path.is_file() or sha(source_path) != current['source_sha256']:
                raise ValueError('当前接受源码缺失或哈希变化，拒绝续跑')
            source = source_path.read_text(encoding='utf-8')
            evidence = metric_context(record, state['metrics'])
            prompt = prompt_for(state, evidence, catalog, actions, attempted,
                                manifest.get('rounds', []), index)
            if prompt is None:
                manifest['stop_reason'] = '策略目录中所有单动作参数组合均已尝试'
                break
            trial = run / f'round-{index:02d}'
            trial.mkdir(exist_ok=True)
            prompt_path = trial / 'prompt.json'
            if prompt_path.is_file() and read_json(prompt_path) != prompt:
                raise ValueError('续跑 prompt 与已保存请求不同，拒绝复用缓存回复')
            reply = llm_edit(args, prompt, trial)
            try:
                proposal = parse_proposal(reply, catalog, actions, attempted)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                row = {'round': index, 'status': 'proposal_rejected',
                       'error': str(error), 'accepted': False}
                manifest['rounds'].append(row)
                write_json(trial / 'round-summary.json', row)
                _checkpoint_strategy(run, manifest)
                print(f'[轮 {index}/{args.rounds}] LLM 提案未通过白名单校验：{error}', flush=True)
                continue
            proposal_path = trial / 'proposal.json'
            if proposal_path.exists() and read_json(proposal_path) != proposal:
                raise ValueError('已保存 proposal 与 LLM 响应不同，拒绝覆盖')
            if not proposal_path.exists():
                write_json(proposal_path, proposal)

            action = actions[proposal['action_id']]
            action_key = _action_key(action['id'], proposal['action_parameters'])
            attempted.add(action_key)
            body = generate_body(action, proposal['action_parameters'])
            candidate = replace_active_body(source, args.variant, body)
            for name, content in (('generated-body.c', body + '\n'), ('candidate.c', candidate)):
                path = trial / name
                if path.exists() and path.read_text(encoding='utf-8') != content:
                    raise ValueError(f'恢复时候选文件与已保存文件不同：{path}')
                if not path.exists():
                    path.write_text(content, encoding='utf-8')

            outcome = measure(args, run, trial, candidate, spec, expected_name, metric_keys)
            trial_status = outcome.get('status')
            if trial_status not in {'measured', 'compile_failed', 'host_compile_failed', 'incorrect'}:
                raise RuntimeError(f'意外测量状态：{trial_status}')
            accepted = False
            row = {'round': index, 'direction_id': action['direction_id'],
                'direction_name': action['direction_name'], 'action_id': action['id'],
                'action_name': action['name_zh'], 'action_parameters': proposal['action_parameters'],
                'hypothesis': proposal['hypothesis'], 'status': trial_status,
                'cycles_before': current['cycles'], 'accepted': False}
            if trial_status == 'measured':
                gain = 1 - outcome['cycles'] / current['cycles']
                accepted = gain > args.min_gain
                row.update(cycles_after=outcome['cycles'], measured_gain=gain, accepted=accepted)
            # A host test compiler failure is inconclusive, not a GPU/compiler
            # action failure label; keep the round in the audit log only.
            if trial_status != 'host_compile_failed':
                row['sample'] = _make_strategy_sample(run, args, index, current, state,
                                                       action, proposal, outcome, accepted)
            if accepted:
                result_id = f'{args.run_id}-r{index}'
                manifest['current'] = {'version_id': result_id, 'cycles': outcome['cycles'],
                    'metrics': outcome['metrics'], 'source_sha256': outcome['source_sha256'],
                    'source_relpath': f'round-{index:02d}/app/main.c'}
                manifest['current_state'] = make_state(outcome['metrics'], args.variant, index + 1,
                    action['id'], action['direction_id'])
            manifest.setdefault('attempted', []).append({'action_id': action['id'],
                'action_parameters': proposal['action_parameters']})
            manifest['rounds'].append(row)
            # Preserve measure()'s raw result.json; save the high-level result separately.
            write_json(trial / 'round-summary.json', {k: v for k, v in row.items() if k != 'sample'})
            _checkpoint_strategy(run, manifest)
            gain_text = f'{row["measured_gain"]:.2%}' if 'measured_gain' in row else '—'
            print(f'[轮 {index}/{args.rounds}] {action["direction_name"]} → {action["name_zh"]}: '
                  f'{trial_status}，周期收益 {gain_text}，{"接纳" if accepted else "保留当前版本"}', flush=True)

        if len(manifest.get('rounds', [])) >= args.rounds and not manifest.get('stop_reason'):
            manifest['stop_reason'] = '达到轮次预算'
        manifest.update(status='complete', rounds_requested=args.rounds,
                        valid_samples=sum('sample' in row for row in manifest.get('rounds', [])))
        _checkpoint_strategy(run, manifest)
        print(f'完成。动作数据：{run / "action_outcomes.jsonl"}\n报告：{run / "分析.md"}', flush=True)
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                        last_error_type=type(error).__name__)
        _checkpoint_strategy(run, manifest)
        print(f'进度已保存。续跑：bash scripts/run_matmul_strategy_loop.sh --run-id {args.run_id} --resume', flush=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    home = Path.home() / 'xsai-work'
    p.add_argument('--run-id', default='matmul-strategy-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    p.add_argument('--variant', type=int, default=69)
    p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--min-gain', type=float, default=.005)
    p.add_argument('--emu-timeout', type=int, default=900)
    p.add_argument('--build-timeout', type=int, default=300)
    p.add_argument('--api-timeout', type=int, default=120)
    p.add_argument('--api-attempts', type=int, default=3)
    p.add_argument('--max-output-tokens', type=int, default=1600)
    p.add_argument('--model-id', default=os.environ.get('MODEL_ID', 'gpt-5.6-sol'))
    p.add_argument('--base-url', default=os.environ.get('MODEL_API_URL', os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')))
    p.add_argument('--api-mode', choices=['chat', 'responses'], default='chat')
    p.add_argument('--chat-token-param', choices=['max_tokens', 'max_completion_tokens'], default='max_tokens')
    p.add_argument('--emu-root', type=Path, default=home / 'xsai-emu')
    p.add_argument('--matmul-root', type=Path, default=home / 'xsai-matmul')
    p.add_argument('--am-root', type=Path, default=home / 'nexus-am')
    p.add_argument('--llvm-root', type=Path, default=home / 'llvm')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--resume', action='store_true', help='从同一 run-id 的清单和缓存响应继续')
    args = p.parse_args()
    args._explicit = {arg.split('=')[0][2:].replace('-', '_')
                      for arg in sys.argv[1:] if arg.startswith('--')}
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) or args.rounds < 1 or args.variant not in range(69, 79):
        p.error('run-id 不得含路径；rounds 为正；variant 只能取 69–78')
    if (not math.isfinite(args.min_gain) or not 0 <= args.min_gain < 1 or
        any(getattr(args, key) < 1 for key in ('rounds', 'emu_timeout', 'build_timeout',
                                               'api_timeout', 'api_attempts', 'max_output_tokens'))):
        p.error('rounds、超时、重试和 token 上限须为正；min-gain 必须在 [0,1)')
    if sys.platform != 'linux': p.error('请在 WSL/Linux 中运行')
    for key in ('emu_root', 'matmul_root', 'am_root', 'llvm_root'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    # 预检必须是真正只读；不要创建 lock、运行目录或请求模型。
    if args.preflight:
        try:
            execute(args)
        except (ValueError, OSError, RuntimeError, KeyError, IndexError) as error:
            raise SystemExit(str(error)) from None
        return
    import fcntl
    lock = ROOT / 'runs/online/.loop.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: p.error('已有 MatMul 在线采集进程，请勿并发启动')
        try: execute(args)
        except (ValueError, OSError, RuntimeError, KeyError, IndexError) as error: raise SystemExit(str(error)) from None


if __name__ == '__main__': main()
