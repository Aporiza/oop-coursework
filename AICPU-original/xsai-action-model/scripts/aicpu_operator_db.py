#!/usr/bin/env python3
"""Build and inspect the XiangShan operator database without running emu."""
import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/aicpu_pairs'
DB_PATH = DATASET / 'operators.sqlite'
RUNS = ROOT / 'runs/online/matmul-strategy'

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS operators (
  operator_id TEXT PRIMARY KEY,
  family TEXT NOT NULL,
  operation TEXT NOT NULL,
  origin TEXT NOT NULL,
  port_status TEXT NOT NULL,
  reference_path TEXT,
  reference_sha256 TEXT
);
CREATE TABLE IF NOT EXISTS workloads (
  workload_id TEXT PRIMARY KEY,
  operator_id TEXT NOT NULL REFERENCES operators(operator_id),
  shape_json TEXT NOT NULL,
  dtype TEXT NOT NULL,
  repeat_count INTEGER NOT NULL CHECK (repeat_count > 0),
  correctness_json TEXT NOT NULL,
  roi_symbol TEXT NOT NULL,
  toolchain_json TEXT NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
  version_id TEXT PRIMARY KEY,
  operator_id TEXT NOT NULL REFERENCES operators(operator_id),
  workload_id TEXT NOT NULL REFERENCES workloads(workload_id),
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  origin_role TEXT NOT NULL CHECK (origin_role IN ('a', 'b')),
  UNIQUE (operator_id, workload_id, source_sha256)
);
CREATE TABLE IF NOT EXISTS measurements (
  measurement_id TEXT PRIMARY KEY,
  version_id TEXT NOT NULL REFERENCES versions(version_id),
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL CHECK (step >= 0),
  status TEXT NOT NULL,
  compile_ok INTEGER NOT NULL CHECK (compile_ok IN (0, 1)),
  correct INTEGER CHECK (correct IN (0, 1)),
  cycles INTEGER CHECK (cycles > 0),
  binary_sha256 TEXT,
  metrics_json TEXT,
  result_path TEXT NOT NULL,
  result_sha256 TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  CHECK (status != 'measured' OR (compile_ok = 1 AND correct = 1 AND cycles IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS transitions (
  transition_id TEXT PRIMARY KEY,
  workload_id TEXT NOT NULL REFERENCES workloads(workload_id),
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL CHECK (step > 0),
  before_measurement_id TEXT NOT NULL REFERENCES measurements(measurement_id),
  after_measurement_id TEXT NOT NULL REFERENCES measurements(measurement_id),
  direction_id TEXT NOT NULL,
  action_id TEXT NOT NULL,
  parameters_json TEXT NOT NULL,
  accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
  provenance TEXT NOT NULL,
  training_status TEXT NOT NULL,
  exclusion_reason TEXT,
  UNIQUE (run_id, step)
);
CREATE TABLE IF NOT EXISTS topk_selections (
  selection_id TEXT PRIMARY KEY,
  operator_id TEXT NOT NULL REFERENCES operators(operator_id),
  workload_id TEXT REFERENCES workloads(workload_id),
  target TEXT NOT NULL,
  method TEXT NOT NULL,
  status TEXT NOT NULL,
  metrics_json TEXT NOT NULL,
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  note TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_versions_operator ON versions(operator_id, workload_id);
CREATE INDEX IF NOT EXISTS idx_measurements_run ON measurements(run_id, step);
CREATE INDEX IF NOT EXISTS idx_transitions_training ON transitions(training_status, workload_id);
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def open_db(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('PRAGMA foreign_keys = ON')
    db.executescript(SCHEMA)
    return db


def _insert_immutable(db, table, key, values):
    columns = tuple(values)
    existing = db.execute(f'SELECT {", ".join(columns)} FROM {table} WHERE {key} = ?', (values[key],)).fetchone()
    expected = tuple(values[column] for column in columns)
    if existing is not None:
        if existing != expected:
            raise ValueError(f'{table} 中的 {values[key]} 已存在但内容不同；拒绝覆盖')
        return
    db.execute(f'INSERT INTO {table} ({", ".join(columns)}) VALUES ({", ".join("?" for _ in columns)})', expected)


def register_catalog(db, dataset=DATASET):
    catalog = json.loads((dataset / 'catalog.json').read_text(encoding='utf-8'))
    for entry in catalog['operators']:
        name = entry['id']
        record = json.loads((dataset / 'operators' / name / 'record.json').read_text(encoding='utf-8'))
        reference = dataset / 'operators' / name / record['reference']['path']
        if sha(reference) != record['reference']['sha256']:
            raise ValueError(f'参考源码哈希变化：{reference}')
        expected = {
            'operator_id': name, 'family': entry['family'], 'operation': entry['operation'],
            'origin': 'tritonbench_semantic_reference',
            'port_status': 'needs_c_reference_and_rtl_validation',
            'reference_path': relative(reference), 'reference_sha256': sha(reference),
        }
        existing = db.execute('SELECT port_status FROM operators WHERE operator_id = ?', (name,)).fetchone()
        if existing and existing[0] == 'rtl_verified':
            expected['port_status'] = 'rtl_verified'
        _insert_immutable(db, 'operators', 'operator_id', expected)


def _copy_source(source, expected_hash, target):
    actual = sha(source)
    if actual != expected_hash:
        raise ValueError(f'源码哈希与原始测量不一致：{source}')
    if target.is_file():
        if sha(target) != actual:
            raise ValueError(f'目标源码内容不同，拒绝覆盖：{target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _register_version(db, source, source_hash, role, workload_id, storage=DATASET):
    version_id = f'xsai_matmul_int32-{source_hash[:24]}'
    destination = storage / 'operators/xsai_matmul_int32' / role / f'{source_hash}.c'
    _copy_source(source, source_hash, destination)
    _insert_immutable(db, 'versions', 'version_id', {
        'version_id': version_id, 'operator_id': 'xsai_matmul_int32',
        'workload_id': workload_id, 'source_path': relative(destination),
        'source_sha256': source_hash, 'origin_role': role,
    })
    return version_id


def _register_measurement(db, run_id, step, result_path, source, role, workload_id, storage):
    result = json.loads(result_path.read_text(encoding='utf-8'))
    source_hash = result.get('source_sha256')
    if not source_hash:
        raise ValueError(f'测量缺少源码哈希：{result_path}')
    version_id = _register_version(db, source, source_hash, role, workload_id, storage)
    status = result.get('status')
    if status != 'measured' and not (step > 0 and status == 'compile_failed'):
        raise ValueError(f'不应导入的测量状态：{result_path}: {status}')
    if status == 'measured' and not (result.get('compile_ok') is True and result.get('correct') is True):
        raise ValueError(f'测量未同时通过编译和正确性：{result_path}')
    evidence = result.get('evidence') or {}
    if status == 'measured':
        binary = result_path.parent / 'app/build/xsai-matmul-riscv64-xs.bin'
        if not binary.is_file() or sha(binary) != result.get('binary_sha256'):
            raise ValueError(f'机器码证据缺失或哈希不符：{binary}')
        for name in ('measurement-full.log', 'measurement.json', 'dataset-wide.csv'):
            item = result_path.parent / name
            if not item.is_file() or sha(item) != evidence.get(name):
                raise ValueError(f'RTL 原始证据缺失或哈希不符：{item}')
    measurement_id = f'{run_id}-m{step}'
    _insert_immutable(db, 'measurements', 'measurement_id', {
        'measurement_id': measurement_id, 'version_id': version_id, 'run_id': run_id,
        'step': step, 'status': status, 'compile_ok': int(result['compile_ok']),
        'correct': None if result.get('correct') is None else int(result['correct']),
        'cycles': result.get('cycles'), 'binary_sha256': result.get('binary_sha256'),
        'metrics_json': packed(result.get('metrics')) if result.get('metrics') is not None else None,
        'result_path': relative(result_path), 'result_sha256': sha(result_path),
        'evidence_json': packed(evidence),
    })
    return measurement_id


def import_matmul(db, runs=RUNS, storage=DATASET):
    operator_folder = storage / 'operators/xsai_matmul_int32'
    operator_folder.mkdir(parents=True, exist_ok=True)
    _insert_immutable(db, 'operators', 'operator_id', {
        'operator_id': 'xsai_matmul_int32', 'family': 'matmul',
        'operation': '16x16 int32 矩阵乘法', 'origin': 'xsai_real_rtl_trials',
        'port_status': 'rtl_verified', 'reference_path': None, 'reference_sha256': None,
    })
    workload_id = 'xsai_matmul16_int32_repeat3'
    _insert_immutable(db, 'workloads', 'workload_id', {
        'workload_id': workload_id, 'operator_id': 'xsai_matmul_int32',
        'shape_json': packed({'M': 16, 'N': 16, 'K': 16}), 'dtype': 'int32',
        'repeat_count': 3, 'correctness_json': packed({'comparison': 'exact', 'host_and_rtl': True}),
        'roi_symbol': 'operator_region',
        'toolchain_json': packed({'compiler_profile': 'llvm-o2-fixed', 'isa_mode': 'scalar'}),
        'status': 'measured',
    })
    original_record = json.loads((ROOT / 'operators/matmul.json').read_text(encoding='utf-8'))
    topk = original_record['global_topk']
    selected = next(item for item in topk['versions'] if item['version'] == topk['active_version'])
    metric_ids = [metric['feature_id'] for metric in selected['metrics']]
    if len(metric_ids) != 14 or len(set(metric_ids)) != 14:
        raise ValueError('已有 MatMul Top-K 不是已审核的 14 个指标')
    topk_source = (ROOT / 'operators' / selected['source']).resolve()
    _insert_immutable(db, 'topk_selections', 'selection_id', {
        'selection_id': f'xsai_matmul_int32-{selected["version"]}',
        'operator_id': 'xsai_matmul_int32', 'workload_id': workload_id,
        'target': selected['target'], 'method': selected['method'],
        'status': selected['status'], 'metrics_json': packed(metric_ids),
        'source_path': relative(topk_source), 'source_sha256': sha(topk_source),
        'note': '历史 128 样本 IPC 筛选；曾复用同批标签，只作探索性白盒证据。',
    })
    count = 0
    for directory in sorted(runs.glob('matmul-strategy-*')):
        manifest_path = directory / 'manifest.json'
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('record_type') != 'hierarchical_llm_codegen_trials' or manifest.get('status') != 'complete':
            continue
        run_id = manifest['run_id']
        if run_id != directory.name or manifest.get('variant') != 69 or manifest.get('topk_version') != 'ipc-stage1-top14':
            raise ValueError(f'运行编号、起点或指标版本不符：{directory}')
        first = _register_measurement(db, run_id, 0, directory / 'baseline/result.json',
                                      directory / 'baseline/app/main.c', 'a', workload_id, storage)
        current = first
        for row in manifest['rounds']:
            step = row['round']
            trial = directory / f'round-{step:02d}'
            measured = _register_measurement(db, run_id, step, trial / 'result.json',
                                             trial / 'app/main.c', 'b', workload_id, storage)
            status = row['status']
            if status not in ('measured', 'compile_failed'):
                raise ValueError(f'需人工审查的运行状态：{trial}: {status}')
            if status == 'compile_failed' and row['action_id'] != 'loop_reordering':
                raise ValueError(f'不能自动把其他编译失败归为已知生成器错误：{trial}')
            training_status = 'legacy_measured_not_controlled' if status == 'measured' else 'excluded_generator_bug'
            _insert_immutable(db, 'transitions', 'transition_id', {
                'transition_id': f'{run_id}-r{step}', 'workload_id': workload_id,
                'run_id': run_id, 'step': step, 'before_measurement_id': current,
                'after_measurement_id': measured, 'direction_id': row['direction_id'],
                'action_id': row['action_id'], 'parameters_json': packed(row['action_parameters']),
                'accepted': int(row['accepted']), 'provenance': 'historical_llm_strategy_selection',
                'training_status': training_status,
                'exclusion_reason': None if status == 'measured' else 'loop_reordering_codegen_undefined_xyz',
            })
            if row['accepted']:
                current = measured
            count += 1
    return count


def register_controlled_pair(db, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete' or manifest.get('record_type') != 'controlled_aicpu_pair':
        raise ValueError('仅导入完成正确性和 RTL 测量的受控 A→B 运行')
    operator_id, run_id = manifest['operator_id'], manifest['run_id']
    catalog = json.loads((DATASET / 'strategy_catalog.json').read_text(encoding='utf-8'))
    actions = {(direction['id'], action['id']): action
               for direction in catalog['directions'] for action in direction['actions']}
    action = actions.get((manifest['direction_id'], manifest['action_id']))
    family = db.execute('SELECT family FROM operators WHERE operator_id = ?', (operator_id,)).fetchone()
    if not family or not action or family[0] not in action['scope']:
        raise ValueError('算子族与单动作目录不匹配')
    workload = manifest['workload']
    workload_id = manifest['workload_id']
    _insert_immutable(db, 'workloads', 'workload_id', {
        'workload_id': workload_id, 'operator_id': operator_id,
        'shape_json': packed(workload['shape']), 'dtype': workload['dtype'],
        'repeat_count': workload['repeat'],
        'correctness_json': packed(workload['correctness']),
        'roi_symbol': workload['roi_symbol'],
        'toolchain_json': packed(manifest['toolchain']), 'status': 'measured',
    })
    measurement_ids = []
    measured_cycles = []
    for step, role in enumerate(('a', 'b')):
        result = manifest['results'][role]
        source = ROOT / result['source_path']
        raw = ROOT / result['result_path']
        if sha(source) != result['source_sha256'] or sha(raw) != result['result_sha256']:
            raise ValueError(f'{role} 源码或测量结果哈希不符')
        content = json.loads(raw.read_text(encoding='utf-8'))
        if content.get('status') != 'measured' or content.get('source_sha256') != result['source_sha256']:
            raise ValueError(f'{role} 缺少有效 RTL 测量')
        if (content.get('compile_ok') is not True or content.get('correct') is not True or
                not isinstance(content.get('cycles'), int) or content['cycles'] <= 0 or
                not isinstance(content.get('instructions'), int) or content['instructions'] <= 0 or
                not content.get('binary_sha256') or not content.get('metrics')):
            raise ValueError(f'{role} 测量字段不完整')
        evidence = content.get('evidence', {})
        required = ('measurement-full.log', 'measurement.json', 'dataset-wide.csv',
                    'dataset-features.csv', 'app/main.c', 'app/build/xsai-operator-riscv64-xs.bin')
        if any(name not in evidence for name in required):
            raise ValueError(f'{role} 缺少必须的 RTL 原始证据')
        for name, digest in evidence.items():
            path = (raw.parent / name).resolve()
            if not path.is_relative_to(raw.parent.resolve()) or not path.is_file() or sha(path) != digest:
                raise ValueError(f'{role} 原始证据已损坏：{name}')
        if (evidence['app/main.c'] != result['source_sha256'] or
                evidence['app/build/xsai-operator-riscv64-xs.bin'] != content['binary_sha256']):
            raise ValueError(f'{role} 源码/机器码证据不一致')
        version_id = f'{operator_id}-{result["source_sha256"][:24]}'
        _insert_immutable(db, 'versions', 'version_id', {
            'version_id': version_id, 'operator_id': operator_id, 'workload_id': workload_id,
            'source_path': result['source_path'], 'source_sha256': result['source_sha256'],
            'origin_role': role,
        })
        measurement_id = f'{run_id}-{role}'
        _insert_immutable(db, 'measurements', 'measurement_id', {
            'measurement_id': measurement_id, 'version_id': version_id, 'run_id': run_id,
            'step': step, 'status': 'measured', 'compile_ok': 1, 'correct': 1,
            'cycles': content['cycles'], 'binary_sha256': content['binary_sha256'],
            'metrics_json': packed(content['metrics']), 'result_path': result['result_path'],
            'result_sha256': result['result_sha256'], 'evidence_json': packed(content['evidence']),
        })
        measurement_ids.append(measurement_id)
        measured_cycles.append(content['cycles'])
    transition = {
        'transition_id': f'{run_id}-a-to-b', 'workload_id': workload_id,
        'run_id': run_id, 'step': 1,
        'before_measurement_id': measurement_ids[0], 'after_measurement_id': measurement_ids[1],
        'direction_id': manifest['direction_id'], 'action_id': manifest['action_id'],
        'parameters_json': packed(manifest['action_parameters']),
        'accepted': int(measured_cycles[1] < measured_cycles[0]),
        'provenance': 'controlled_no_llm_single_action', 'training_status': 'eligible_measured',
        'exclusion_reason': None,
    }
    existing = db.execute(
        'SELECT ' + ', '.join(transition) + ' FROM transitions WHERE transition_id = ?',
        (transition['transition_id'],),
    ).fetchone()
    if existing is not None and tuple(transition.values()) != existing:
        old = dict(zip(transition, existing))
        if old['provenance'] != 'controlled_no_llm_single_action' or old['accepted'] != 0 or any(
                old[key] != value for key, value in transition.items() if key != 'accepted'):
            raise ValueError('已有受控动作边与实测证据冲突，拒绝覆盖')
        db.execute('UPDATE transitions SET accepted = ? WHERE transition_id = ?',
                   (transition['accepted'], transition['transition_id']))
    else:
        _insert_immutable(db, 'transitions', 'transition_id', transition)
    db.execute("UPDATE operators SET port_status = 'rtl_verified' WHERE operator_id = ?", (operator_id,))


def status(db):
    for table in ('operators', 'workloads', 'versions', 'measurements', 'transitions', 'topk_selections'):
        print(f'{table}: {db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]}')
    print('transition statuses:')
    for label, count in db.execute('SELECT training_status, COUNT(*) FROM transitions GROUP BY training_status'):
        print(f'  {label}: {count}')
    ready = db.execute("SELECT COUNT(*) FROM operators WHERE origin = 'tritonbench_semantic_reference' AND port_status = 'rtl_verified'").fetchone()[0]
    print(f'15 个 Triton 来源算子中已完成 RTL 验证 {ready} 个，剩余 {15 - ready} 个待移植/验证；历史 MatMul 不自动纳入受控 A→B 森林训练。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('init', 'import-matmul', 'import-pair', 'status', 'check'))
    parser.add_argument('--db', type=Path, default=DB_PATH)
    parser.add_argument('--manifest', type=Path, help='受控 A→B 运行的 manifest.json')
    args = parser.parse_args()
    if args.command == 'check' and not args.db.is_file():
        parser.error(f'数据库不存在：{args.db}')
    with open_db(args.db) as db:
        if args.command == 'init':
            register_catalog(db)
        elif args.command == 'import-matmul':
            register_catalog(db)
            print(f'已审核并导入 {import_matmul(db)} 条历史 MatMul A→B 记录。')
        elif args.command == 'import-pair':
            if not args.manifest:
                parser.error('import-pair 需要 --manifest')
            register_catalog(db)
            register_controlled_pair(db, args.manifest)
        elif args.command == 'check':
            failures = db.execute('PRAGMA integrity_check').fetchone()[0]
            if failures != 'ok' or db.execute('PRAGMA foreign_key_check').fetchall():
                raise ValueError(f'数据库一致性检查失败：{failures}')
            print('SQLite 完整性及外键检查通过。')
        status(db)


if __name__ == '__main__':
    main()
