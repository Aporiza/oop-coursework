"""共享的记录校验和 state-action 特征契约；仅依赖 Python 标准库。"""
import json
import math
import os
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def relative(path, base):
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} 必须是有限正数')
    return float(value)


def features(sample):
    """只读取动作和执行前状态，不自动把 outcome/版本标识塞进输入。"""
    action = sample.get('action_id')
    if not isinstance(action, str) or not action.strip():
        raise ValueError('action_id 必须是单一非空字符串')
    state = sample.get('state_before')
    if not isinstance(state, dict) or not state.get('metrics'):
        raise ValueError('state_before.metrics 不能为空：需保存动作执行前指标快照')
    result = {'action_id': action}
    # 新版探索样本显式保留父级方向；旧历史参数数据没有该字段，保持兼容。
    direction = sample.get('direction_id')
    if direction is not None:
        if not isinstance(direction, str) or not direction.strip():
            raise ValueError('direction_id 必须是非空字符串')
        result['direction_id'] = direction
    for section in ('metrics', 'static', 'history', 'dynamic'):
        values = state.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f'state_before.{section} 应为字典')
        for key, value in values.items():
            if value is None:
                result[f'{section}.{key}'] = float('nan')
            elif isinstance(value, (str, bool, int, float)):
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f'{section}.{key} 含非有限值；缺失请用 null')
                result[f'{section}.{key}'] = value
            else:
                raise ValueError(f'{section}.{key} 必须是标量')
    parameters = sample.get('action_parameters', {})
    if not isinstance(parameters, dict):
        raise ValueError('action_parameters 应为字典')
    for key, value in parameters.items():
        if not isinstance(value, (str, bool, int, float)):
            raise ValueError(f'action_parameters.{key} 必须是标量')
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'action_parameters.{key} 必须是有限值')
        result[f'action_parameter.{key}'] = value
    return result


def validate_samples(samples, version_ids=None):
    seen = set()
    lineage = {}
    for sample in samples:
        for key in ('sample_id', 'group_id', 'base_version_id', 'result_version_id', 'topk_version'):
            if not isinstance(sample.get(key), str) or not sample[key].strip():
                raise ValueError(f'样本缺少非空 {key}')
        if sample['sample_id'] in seen:
            raise ValueError(f"重复 sample_id: {sample['sample_id']}")
        seen.add(sample['sample_id'])
        if 'direction_id' in sample and (not isinstance(sample['direction_id'], str) or not sample['direction_id'].strip()):
            raise ValueError('direction_id 必须是非空字符串')
        for version in (sample['base_version_id'], sample['result_version_id']):
            if version_ids is not None and version not in version_ids:
                raise ValueError(f'动作结果引用未知版本: {version}')
            if version in lineage and lineage[version] != sample['group_id']:
                raise ValueError(f'{version} 跨 group_id 出现；同一优化谱系必须同组')
            lineage[version] = sample['group_id']
        features(sample)
        outcome = sample.get('outcome', {})
        compile_ok, correct = outcome.get('compile_ok'), outcome.get('correct')
        if type(compile_ok) is not bool or (compile_ok and type(correct) is not bool):
            raise ValueError('outcome.compile_ok/correct 使用 JSON true/false；编译失败时 correct 可为 null')
        if not compile_ok and correct not in (False, None):
            raise ValueError('编译失败不能标记正确性通过')
        positive(outcome.get('cycles_before'), 'cycles_before')
        if compile_ok and correct:
            positive(outcome.get('cycles_after'), 'cycles_after')


def validate_record(obj):
    for field in ('schema_version', 'operator_id', 'operator_family', 'workload', 'global_topk', 'versions', 'action_outcomes'):
        if field not in obj:
            raise ValueError(f'缺少字段: {field}')
    if obj['schema_version'] != 1:
        raise ValueError('不支持的 schema_version')
    ids = [v['version_id'] for v in obj['versions']]
    if len(ids) != len(set(ids)):
        raise ValueError('version_id 重复')
    topk = obj['global_topk']
    topk_ids = [v['version'] for v in topk['versions']]
    if len(topk_ids) != len(set(topk_ids)):
        raise ValueError('Top-K version 重复')
    if topk['active_version'] is not None and topk['active_version'] not in topk_ids:
        raise ValueError('active_version 未登记')
    for version in topk['versions']:
        if version['k'] != len(version['metrics']):
            raise ValueError('Top-K 的 k 与 metrics 数量不匹配')
    validate_samples(obj['action_outcomes'], set(ids))
    for sample in obj['action_outcomes']:
        if sample['topk_version'] not in topk_ids:
            raise ValueError(f"未知 topk_version: {sample['topk_version']}")
