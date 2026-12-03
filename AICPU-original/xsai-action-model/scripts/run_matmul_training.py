#!/usr/bin/env python3
"""一键复用真实 MatMul 日志，训练参数调整收益森林并生成中文对照报告；不运行 emu。"""
import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from experiment_data import read_json, relative, validate_record, validate_samples, write_json

ROOT = Path(__file__).resolve().parents[1]
BATCH = 'matmul16-machinecode-stage1'
TOPK_VERSION = 'ipc-stage1-top14'
# 已审核的共享 C 模板：每个集合仅调整同一宏参数，不把不同 family 自动配成策略。
# single-unroll 的显式版本、loop-order、同时改两个参数的 tile 等均不在白名单内。
SPECS = [
    ('blocked_ijk', [6, 7, 8, 10], [2, 4, 8, 16], 'set_block_size', 'ijk'),
    ('blocked_ikj', list(range(11, 15)), [2, 4, 8, 16], 'set_block_size', 'ikj'),
    ('blocked_kij', list(range(15, 19)), [2, 4, 8, 16], 'set_block_size', 'kij'),
    ('unroll_k_multi', list(range(19, 23)), [2, 4, 8, 16], 'set_unroll_factor', 'ijk'),
    ('unroll_j', list(range(23, 27)), [2, 4, 8, 16], 'set_unroll_factor', 'ikj'),
    ('transpose_b', list(range(33, 37)), [1, 2, 4, 8], 'set_unroll_factor', 'ijk'),
    ('stripmine_i', list(range(69, 79)), list(range(2, 12)), 'set_strip_width', 'ikj'),
    ('stripmine_j', list(range(79, 89)), list(range(2, 12)), 'set_strip_width', 'kij'),
    ('stripmine_k', list(range(89, 99)), list(range(2, 12)), 'set_strip_width', 'kij'),
    ('transpose_strip', list(range(109, 119)), list(range(2, 12)), 'set_strip_width', 'jik'),
    ('panel_strip', list(range(119, 129)), list(range(2, 12)), 'set_strip_width', 'jik'),
]
# 该白名单只适用于已审核的 129 版本源码；其他源码必须重新审核而不是静默套用。
AUDITED_SOURCE_SHA256 = 'c2840e9ac13c27df15f5780fb8e37582beed9838da8fd4b2d82b4c3f89af5ce4'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def check_observation(row, name, dataset_prefix, source_sha, logs, artifacts):
    vid = int(row['variant_id'])
    if row['run_id'] != f'matmul16__v{vid}_{name}__{BATCH}':
        raise ValueError(f'{name}: run_id 不是预期的正式采集批次')
    if row['source_sha256'] != source_sha or row['variant'] != name:
        raise ValueError(f'{name}: 源码哈希或版本名称不一致')
    if row['n'] != '16' or row['repeat'] != '3':
        raise ValueError(f'{name}: 工作负载不是 N=16, REPEAT=3')
    stem = f'v{vid}-{name}'
    full_log = logs / f'{stem}-full.log'
    text = full_log.read_text(encoding='utf-8', errors='replace')
    expected = f'matmul verification passed, variant={name}, id={vid}, N=16, repeat=3, checksum=247'
    if expected not in text or 'HIT GOOD TRAP' not in text or 'verification failed' in text:
        raise ValueError(f'{name}: 缺少完整正确性通过日志')
    roi_file = logs / f'{stem}.json'
    roi = read_json(roi_file)['metadata']
    for key in ('roi_cycles', 'roi_instructions'):
        if number(row[key]) is None or float(row[key]) <= 0 or float(row[key]) != roi[key]:
            raise ValueError(f'{name}: {key} 与 ROI 日志不一致')
    if roi['symbol'] != 'operator_region':
        raise ValueError(f'{name}: ROI 不一致')
    binary = artifacts / stem / 'xsai-matmul-riscv64-xs.bin'
    if sha(binary) != row['binary_sha256']:
        raise ValueError(f'{name}: 存档二进制 SHA-256 不匹配')
    return {'variant': name, 'variant_id': vid, 'run_id': row['run_id'],
            'source_sha256': source_sha, 'binary_sha256': row['binary_sha256'],
            'roi_cycles': roi['roi_cycles'], 'roi_instructions': roi['roi_instructions'],
            'correct': True, 'verification_log': str(full_log), 'verification_log_sha256': sha(full_log),
            'roi_json': str(roi_file), 'roi_json_sha256': sha(roi_file),
            'dataset_prefix': str(dataset_prefix)}


def build_samples(rows, catalog, metric_ids, hashes, evidence):
    by_id = {int(row['variant_id']): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('宽表 variant_id 重复，不能默选某次测量')
    specs = {family: (ids, values, action, order) for family, ids, values, action, order in SPECS}
    # 同机器码的模板合并留出组，防止别名跨训练/测试。
    parents = {family: family for family in specs}

    def find(key):
        while key != parents[key]:
            key = parents[key]
        return key

    hash_families = {}
    for family, ids, _, _, _ in SPECS:
        for vid in ids:
            row = by_id[vid]
            code_hash = hashes[row['variant']]
            if code_hash in hash_families:
                parents[find(family)] = find(hash_families[code_hash])
            hash_families[code_hash] = family
    components = defaultdict(list)
    for family in specs:
        components[find(family)].append(family)
    groups = {family: 'historical-' + '-'.join(sorted(components[find(family)])) for family in specs}
    samples = []
    for family, ids, values, action, order in SPECS:
        for base, current in zip(ids, values):
            before = by_id[base]
            if before['strategy_family'] != family or catalog[base]['name'] != before['variant']:
                raise ValueError(f'{base}: family/catalog 不匹配')
            for target, value in zip(ids, values):
                after = by_id[target]
                if base == target or hashes[before['variant']] == hashes[after['variant']]:
                    continue
                metrics = {key: number(before.get(key)) for key in metric_ids}
                if not any(v is not None for v in metrics.values()):
                    raise ValueError(f'{base}: 所有 Top-K 指标缺失')
                sample = {
                    'operator_id': 'matmul', 'sample_id': f'historical-v{base}-to-v{target}',
                    'record_type': 'retrospective_parameter_transition', 'group_id': groups[family],
                    'base_version_id': f"v{base}_{before['variant']}",
                    'result_version_id': f"v{target}_{after['variant']}", 'topk_version': TOPK_VERSION,
                    'action_id': action, 'action_parameters': {'target_value': value},
                    'state_before': {
                        'metrics': metrics,
                        'static': {'M': 16, 'N': 16, 'K': 16, 'dtype': 'int32', 'repeat': 3,
                                   'template_family': family, 'loop_order': order, 'current_parameter': current,
                                   'transposed_B': family in ('transpose_b', 'transpose_strip'),
                                   'packed_B': family == 'panel_strip'},
                        # 历史观测没有真实多轮轨迹，不伪造 previous_action。
                        'history': {}, 'dynamic': {},
                    },
                    'outcome': {'compile_ok': True, 'correct': True,
                                'cycles_before': float(before['roi_cycles']), 'cycles_after': float(after['roi_cycles'])},
                    'provenance': {'base_run_id': before['run_id'], 'result_run_id': after['run_id'],
                                   'base_code_sha256': hashes[before['variant']], 'result_code_sha256': hashes[after['variant']],
                                   'evidence_file': evidence,
                                   'interpretation': '同模板单参数历史观测配对；不是实际 LLM 单轮试验'},
                }
                samples.append(sample)
    validate_samples(samples)
    return samples


def evaluate(samples, white_manifest, static_manifest):
    """按留出状态等权比较。固定参数仅从相应训练折估计，不窥看测试收益。"""
    white = {r['sample_id']: r for r in white_manifest['gain_oof']}
    static = {r['sample_id']: r for r in static_manifest['gain_oof']}
    if set(white) != {s['sample_id'] for s in samples} or set(white) != set(static):
        raise ValueError('OOF 样本覆盖不完整')
    by_state = defaultdict(list)
    for sample in samples:
        sid = sample['sample_id']
        if white[sid]['fold'] != static[sid]['fold']:
            raise ValueError('两个消融模型的数据划分不同')
        by_state[sample['base_version_id']].append(sample)
    results = []
    for state, candidates in sorted(by_state.items()):
        fold = white[candidates[0]['sample_id']]['fold']
        if any(white[s['sample_id']]['fold'] != fold for s in candidates):
            raise ValueError('同一状态的动作分支跨折，评估泄漏')
        train = [s for s in samples if white[s['sample_id']]['fold'] != fold]
        train_groups = {s['group_id'] for s in train}
        if candidates[0]['group_id'] in train_groups:
            raise ValueError('优化谱系跨训练/测试')
        action = candidates[0]['action_id']
        gains = defaultdict(list)
        for s in train:
            if s['action_id'] == action:
                gains[s['action_parameters']['target_value']].append(1 - s['outcome']['cycles_after'] / s['outcome']['cycles_before'])
        # 所有方法都可选择保持不变；当前参数已是训练选中的参数时无需额外动作。
        fixed_value = max(sorted(gains), key=lambda k: sum(gains[k]) / len(gains[k])) if gains else None
        options = [{'id': 'keep', 'gain': 0., 'speedup': 1., 'white': 0., 'static': 0., 'target': None}]
        for s in candidates:
            sid = s['sample_id']
            speedup = s['outcome']['cycles_before'] / s['outcome']['cycles_after']
            options.append({'id': sid, 'gain': 1 - 1 / speedup, 'speedup': speedup,
                            'white': white[sid]['predicted_gain'], 'static': static[sid]['predicted_gain'],
                            'target': s['action_parameters']['target_value']})
        fixed = next((o for o in options if o['target'] == fixed_value), options[0])
        if fixed_value is not None and sum(gains[fixed_value]) / len(gains[fixed_value]) <= 0:
            fixed = options[0]
        selected = {'keep': options[0], 'fixed': fixed,
                    'static_forest': max(options, key=lambda o: o['static']),
                    'top14_forest': max(options, key=lambda o: o['white']),
                    'oracle': max(options, key=lambda o: o['gain'])}
        result = {'state': state, 'family': candidates[0]['state_before']['static']['template_family'],
                  'group_id': candidates[0]['group_id'], 'fold': fold, 'candidate_count_including_keep': len(options),
                  'random_expected_gain': sum(o['gain'] for o in options) / len(options),
                  'random_expected_speedup': sum(o['speedup'] for o in options) / len(options),
                  'random_expected_log_speedup': sum(math.log(o['speedup']) for o in options) / len(options),
                  'selected': selected}
        results.append(result)
    scores = []
    for method in ('keep', 'random', 'fixed', 'static_forest', 'top14_forest', 'oracle'):
        gains = [r['random_expected_gain'] if method == 'random' else r['selected'][method]['gain'] for r in results]
        speedups = [r['random_expected_speedup'] if method == 'random' else r['selected'][method]['speedup'] for r in results]
        logs = [r['random_expected_log_speedup'] if method == 'random' else math.log(r['selected'][method]['speedup']) for r in results]
        scores.append({'method': method, 'states': len(results), 'mean_cycle_reduction': sum(gains) / len(gains),
                       'mean_speedup': sum(speedups) / len(speedups), 'geomean_speedup': math.exp(sum(logs) / len(logs)),
                       'mean_gain_regret': sum(r['selected']['oracle']['gain'] - gain for r, gain in zip(results, gains)) / len(gains)})
    return {'scores': scores, 'states': results,
            'scope': '历史参数调整、按模板/机器码组留出；Top-K 已使用同批数据标签，结果仅作探索性验证'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    home_work = Path.home() / 'xsai-work'
    p.add_argument('--emu-root', type=Path, default=home_work / 'xsai-emu', help='只读已有日志；不会执行 emu')
    p.add_argument('--matmul-root', type=Path, default=home_work / 'xsai-matmul', help='已审核的历史 129 版本源码及存档目录')
    p.add_argument('--run-id', default='matmul-pilot-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    p.add_argument('--trees', type=int, default=150)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=20261020)
    p.add_argument('--output-root', type=Path, default=ROOT)
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) or args.trees < 1 or args.folds < 2:
        p.error('run-id 只能含字母数字下划线短横线；trees>0，folds>=2')
    try:
        import sklearn, numpy, joblib
    except ImportError:
        raise SystemExit('缺少依赖，请运行 bash scripts/run_matmul_training.sh，或安装 numpy scikit-learn joblib')
    args.output_root = args.output_root.resolve()
    run_dir = args.output_root / 'runs/forest/matmul' / args.run_id
    if run_dir.exists():
        raise SystemExit('run-id 已存在；请使用新编号，已有结果不会被覆盖。')
    source_prefix = args.emu_root / 'results/datasets' / BATCH
    topk_prefix = Path(str(source_prefix) + '-unique-ipc-mrmr-xgb')
    paths = {'wide': Path(str(source_prefix) + '-wide.csv'),
             'unique': Path(str(source_prefix) + '-unique-wide.csv'),
             'topk': Path(str(topk_prefix) + '-llm-input-recommended.csv'),
             'topk_summary': Path(str(topk_prefix) + '-summary.json'),
             'topk_model': Path(str(topk_prefix) + '-recommended-model.json'),
             'source': args.matmul_root / 'main.c', 'catalog': args.matmul_root / 'variants.csv'}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f'缺少真实输入: {path}；脚本不会回退成人工数据或重新训练 Top-K。')
    source_sha = sha(paths['source'])
    if source_sha != AUDITED_SOURCE_SHA256:
        raise SystemExit('历史源码不是已审核的 129 版本文件；请指定正确 --matmul-root，不会擅自推断动作。')
    summary, metrics = read_json(paths['topk_summary']), csv_rows(paths['topk'])
    if summary.get('status') != 'complete' or summary['recommended_selection']['k'] != 14 or len(metrics) != 14:
        raise SystemExit('Top-K 不是预期的正式 Top-14 产物')
    metric_ids = [m['feature_id'] for m in metrics]
    if len(set(metric_ids)) != 14:
        raise SystemExit('Top-K 指标 ID 重复')
    rows, catalog_rows = csv_rows(paths['wide']), csv_rows(paths['catalog'])
    if not rows or any(key not in rows[0] for key in metric_ids):
        raise SystemExit('宽表缺少 Top-14 的完整指标列，不允许用其他字段替代')
    catalog = {int(r['id']): r for r in catalog_rows}
    hashes = {}
    for row in csv_rows(paths['unique']):
        if not re.fullmatch(r'[0-9a-f]{64}', row['operator_code_sha256']):
            raise SystemExit('唯一机器码表缺少合法 SHA-256')
        for alias in row['variant_aliases'].split(';'):
            hashes[alias] = row['operator_code_sha256']
    ids = {vid for _, family_ids, _, _, _ in SPECS for vid in family_ids}
    selected_rows = [r for r in rows if int(r['variant_id']) in ids]
    if len(selected_rows) != len(ids):
        raise SystemExit('正式宽表缺少白名单版本，或版本重复')
    config_keys = ('compiler_profile', 'march', 'opt_level', 'vectorizer', 'extra_cflags', 'actual_isa', 'n', 'repeat', 'source_sha256')
    if len({tuple(r[k] for k in config_keys) for r in selected_rows}) != 1:
        raise SystemExit('历史测量的工作负载或编译配置不一致')
    print('[1/5] 审核真实正确性日志、ROI、二进制哈希与源码模板……', flush=True)
    evidence = [check_observation(r, catalog[int(r['variant_id'])]['name'], source_prefix, source_sha,
                                  args.emu_root / 'results/runs' / BATCH,
                                  args.matmul_root / 'artifacts' / BATCH) for r in selected_rows]
    samples = build_samples(rows, catalog, metric_ids, hashes, 'measurement_evidence.json')
    run_dir.mkdir(parents=True)
    raw = args.output_root / 'data/raw/matmul' / args.run_id
    raw.mkdir(parents=True, exist_ok=False)
    for key, path in paths.items():
        shutil.copy2(path, raw / path.name)
    write_json(raw / 'measurement_evidence.json', evidence)
    dataset = args.output_root / 'data/processed' / f'{args.run_id}.jsonl'
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with dataset.open('x', encoding='utf-8') as handle:
        for sample in samples:
            sample['provenance']['evidence_file'] = str(raw / 'measurement_evidence.json')
            handle.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
    counts = {'measurements': len(evidence), 'unique_machine_codes': len({hashes[r['variant']] for r in selected_rows}),
              'paired_action_rows': len(samples), 'groups': len({s['group_id'] for s in samples}),
              'states': len({s['base_version_id'] for s in samples})}
    manifest = {'status': 'running', 'run_id': args.run_id, 'counts': counts,
                'inputs': {key: {'path': str(path.resolve()), 'sha256': sha(path)} for key, path in paths.items()},
                'versions': {'python': sys.version, 'sklearn': sklearn.__version__, 'numpy': numpy.__version__, 'joblib': joblib.__version__},
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'record_type': 'retrospective_parameter_transition', 'topk_leakage_warning': True}
    manifest['script_sha256'] = {name: sha(ROOT / 'scripts' / name) for name in
                                 ('run_matmul_training.py', 'forest/train_action_forest.py', 'experiment_data.py')}
    write_json(run_dir / 'manifest.json', manifest)
    print(f'[2/5] {len(evidence)} 条真实测量 → {len(samples)} 条历史单参数配对；不是独立新试验。', flush=True)
    trainer = ROOT / 'scripts/forest/train_action_forest.py'
    model_ids = {'white': args.run_id + '-top14', 'static': args.run_id + '-static'}
    try:
        for kind, model_id in model_ids.items():
            cmd = [sys.executable, str(trainer), '--input', str(dataset), '--run-id', model_id,
                   '--trees', str(args.trees), '--folds', str(args.folds), '--seed', str(args.seed),
                   '--gain-only', '--output-root', str(args.output_root)]
            if kind == 'static':
                cmd.append('--without-metrics')
            print(f'[3/5] 训练 {kind} 收益森林，按整个模板组留出……', flush=True)
            subprocess.run(cmd, check=True)
        manifests = {kind: read_json(args.output_root / 'runs/forest/matmul' / model_id / 'manifest.json') for kind, model_id in model_ids.items()}
        evaluation = evaluate(samples, manifests['white'], manifests['static'])
        write_json(run_dir / 'evaluation.json', evaluation)
        model_summaries = {kind: read_json(args.output_root / 'models/forest/matmul' / mid / 'training_summary.json') for kind, mid in model_ids.items()}
        write_report(run_dir / '分析.md', counts, evaluation, model_summaries)
        register_record(args.output_root, raw, paths, metrics, summary, samples, evidence, model_ids, run_dir)
        manifest.update(status='complete', models=model_ids, report='分析.md')
        write_json(run_dir / 'manifest.json', manifest)
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        write_json(run_dir / 'manifest.json', manifest)
        raise
    print('[4/5] 已保存 OOF 预测、每个状态的动作选择和基线对照。', flush=True)
    print(f'[5/5] 完成。中文报告: {run_dir / "分析.md"}', flush=True)
    print((run_dir / '分析.md').read_text(encoding='utf-8'), flush=True)


def register_record(output, raw, paths, metrics, summary, samples, evidence, model_ids, run_dir):
    path = output / 'operators/matmul.json'
    source_record = path if path.is_file() else ROOT / 'operators/matmul.json'
    record = read_json(source_record)
    # 将原相对引用重新定位，便于 --output-root 在独立目录测试。
    if source_record != path:
        record = copy.deepcopy(record)
        for key in ('variant_catalog', 'measurements'):
            if key in record['sources']:
                record['sources'][key] = relative(source_record.parent / record['sources'][key], path.parent)
        for version in record['global_topk']['versions']:
            for key in ('source', 'model', 'summary'):
                if key in version:
                    version[key] = relative(source_record.parent / version[key], path.parent)
    validate_record(record)
    write_json(run_dir / 'operator-record-before.json', record)
    existing = {v['version']: v for v in record['global_topk']['versions']}
    if TOPK_VERSION in existing:
        if existing[TOPK_VERSION].get('source_sha256') != sha(paths['topk']):
            raise ValueError('已登记 Top-K 版本与本次来源不同，拒绝覆盖')
    else:
        model_path = output / 'models/topk/matmul' / TOPK_VERSION / 'model.json'
        if model_path.exists():
            if sha(model_path) != sha(paths['topk_model']):
                raise ValueError('已有 Top-K 模型文件与来源不一致')
        else:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths['topk_model'], model_path)
        record['global_topk']['versions'].append({
            'version': TOPK_VERSION, 'target': summary['target'], 'method': summary['analysis_policy'],
            'status': 'imported_exploratory', 'k': len(metrics), 'metrics': metrics,
            'source': relative(raw / paths['topk'].name, path.parent), 'source_sha256': sha(paths['topk']),
            'summary': relative(raw / paths['topk_summary'].name, path.parent),
            'model': relative(model_path, path.parent), 'validation': summary['recommended_selection'],
        })
    record['global_topk']['active_version'] = TOPK_VERSION
    by_id = {v['version_id']: v for v in record['versions']}
    for e in evidence:
        vid = f"v{e['variant_id']}_{e['variant']}"
        version = by_id[vid]
        if e['run_id'] not in {o['run_id'] for o in version['observations']}:
            version['observations'].append(dict(e, feature_scope=TOPK_VERSION))
        version['status'] = 'observed'
    old_samples = {s['sample_id']: s for s in record['action_outcomes']}
    for sample in samples:
        if sample['sample_id'] not in old_samples:
            record['action_outcomes'].append(sample)
        else:
            old = copy.deepcopy(old_samples[sample['sample_id']])
            new = copy.deepcopy(sample)
            old['provenance'].pop('evidence_file', None)
            new['provenance'].pop('evidence_file', None)
            if old != new:
                raise ValueError('已有动作样本与本次来源不一致，拒绝覆盖')
    for kind, mid in model_ids.items():
        record['forest_models'].append({'version': mid, 'kind': 'gain_only_' + kind,
                                       'topk_version': TOPK_VERSION, 'exploratory': True,
                                       'model': relative(output / 'models/forest/matmul' / mid / 'forest.joblib', path.parent),
                                       'report': relative(run_dir / '分析.md', path.parent)})
    validate_record(record)
    write_json(path, record)


def write_report(path, counts, evaluation, models):
    labels = {'keep': '保持原实现', 'random': '均匀随机选择（精确期望）', 'fixed': '训练折选出的固定参数',
              'static_forest': '静态特征收益森林', 'top14_forest': '静态特征 + Top-14 收益森林', 'oracle': '候选最优（参考上界）'}
    lines = ['# MatMul 一键训练试跑分析', '',
             '本次复用正式 emu 测量，未重新执行模拟器、未调用 LLM。不产生 API 费用。', '',
             f"真实测量 {counts['measurements']} 条，涉及 {counts['unique_machine_codes']} 个唯一机器码；形成 {counts['paired_action_rows']} 条同模板单参数历史配对，{counts['states']} 个起始状态、{counts['groups']} 个留出组。配对数不代表独立实验数。", '',
             '动作范围为调整已有分块大小、展开倍数和 strip 宽度；没有验证从任意实现选择不同优化大类的能力。', '',
             '## 留出状态上的策略选择对照', '',
             '| 方法 | 几何平均加速比 | 平均周期降低 | 平均收益损失 |', '|---|---:|---:|---:|']
    for score in evaluation['scores']:
        lines.append(f"| {labels[score['method']]} | {score['geomean_speedup']:.4f}× | {score['mean_cycle_reduction']:.2%} | {score['mean_gain_regret']:.4f} |")
    lines += ['', '每个起始状态等权；所有方法均可保持不变。固定参数只由训练折确定。随机基线为候选（含保持不变）的精确期望，不依赖一次随机抽样。收益损失为候选最优收益减去所选收益。', '',
              '本数据枚举同模板各参数之间的正反向切换，均匀随机策略的几何平均加速比恰为 1 是对称配对的结果；平均周期降低仍可能为负，不代表随机策略完全没有波动。', '',
              '## 回归误差', '', '| 输入 | OOF MAE（周期收益） | OOF R² |', '|---|---:|---:|']
    for key in ('static', 'white'):
        gain = models[key]['gain']
        lines.append(f"| {'静态特征' if key == 'static' else '静态 + Top-14'} | {gain['oof_mae']:.4f} | {gain['oof_r2']:.4f} |")
    scores = {s['method']: s for s in evaluation['scores']}
    white, static, fixed = (scores[k]['geomean_speedup'] for k in ('top14_forest', 'static_forest', 'fixed'))
    lines += ['', '## 如何解读', '',
              f"本次 Top-14 森林相对静态森林{'更好' if white > static else '没有更好'}，相对固定参数{'更好' if white > fixed else '没有更好'}。判断依据为实际留出状态的几何平均加速比，不以训练拟合分数代替策略收益。", '',
              '- 两个森林使用完全相同的按模板组划分；机器码别名会合并分组。同一状态的所有动作及正反向配对不跨训练/测试。',
              '- Top-14 之前用过本批 128 个样本的 IPC 标签，当前评估存在全局特征筛选信息复用，仅属探索性试跑，不能当独立测试或论文最终结果。',
              '- 只有 16×16 整数 MatMul，模板组少；历史配对高度相关，未报告把每条配对当独立样本的置信区间。',
              '- 全部观测均通过编译和正确性，因此只训练收益回归；成功率模型为空，不伪造失败。',
              '- 这是历史参数调整预测，不是 LLM 实施动作后的因果效果或多轮 Bandit 闭环。',
              '- 后续应在独立的新起点/工作负载上，采集真实单动作生成结果，按固定预算比较选策略效果。', '',
              '## 产物', '', '`evaluation.json` 保存逐状态选择和对照；子运行 manifest 保存折划分和 OOF；data/raw 保存真实输入副本及逐测量审计。models/forest 中分别维护两种输入的收益森林，operators/matmul.json 登记来源、历史配对与模型。', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
