"""分层 LLM 策略闭环的本地测试；不请求 API、不编译、不运行 emu。"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_matmul_strategy_loop as strategy
import run_matmul_loop as measurement
from experiment_data import read_json


def topk_record():
    keys = [f'metric_{index}' for index in range(14)]
    return {'global_topk': {'active_version': strategy.TOPK_VERSION, 'versions': [
        {'version': strategy.TOPK_VERSION, 'metrics': [
            {'feature_id': key, 'rank': index + 1} for index, key in enumerate(keys)]}]}}


class StrategyLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.actions = strategy.load_catalog()

    def proposal(self, action_id='loop_blocking', params=None):
        action = self.actions[action_id]
        if params is None:
            params = {key: values[0] for key, values in action['parameter_options'].items()}
        return {'direction_id': action['direction_id'], 'action_id': action_id,
                'action_parameters': params, 'hypothesis': '检查白盒指标所提示的访存局部性。'}

    def test_hierarchy_contains_directions_actions_and_only_untried_parameter_tuples(self):
        hierarchy = strategy.candidate_hierarchy(self.catalog, self.actions, set())
        self.assertEqual(len(hierarchy), len(self.catalog['directions']))
        self.assertTrue(all(group['actions'] for group in hierarchy))
        action = self.actions['loop_blocking']
        attempted = {strategy._action_key(action['id'], {'tile_size': 2})}
        reduced = strategy.candidate_hierarchy(self.catalog, self.actions, attempted)
        remaining = next(group for group in reduced if group['id'] == action['direction_id'])
        blocked = [option for option in remaining['actions'] if option['action_id'] == action['id']]
        self.assertEqual({item['action_parameters']['tile_size'] for item in blocked}, {4, 8, 16})

    def test_proposal_rejects_wrong_direction_parameter_and_repeated_action(self):
        valid = self.proposal()
        parsed = strategy.parse_proposal(json.dumps(valid), self.catalog, self.actions, set())
        self.assertEqual(parsed, valid)
        with self.assertRaises(ValueError):
            strategy.parse_proposal(json.dumps(valid | {'direction_id': 'loop_overhead'}),
                                    self.catalog, self.actions, set())
        invalid = valid | {'action_parameters': {'tile_size': 3}}
        with self.assertRaises(ValueError):
            strategy.parse_proposal(json.dumps(invalid), self.catalog, self.actions, set())
        with self.assertRaises(ValueError):
            strategy.parse_proposal(json.dumps(valid), self.catalog, self.actions,
                                    {strategy._action_key('loop_blocking', {'tile_size': 2})})

    def test_all_codegen_branches_return_bodies_and_retain_single_action_scope(self):
        expected = {'loop_reordering': 'for (int', 'loop_blocking': 'ii += 2',
                    'local_b_transpose': 'local_b[j][k]', 'register_microtile': 'acc[2]',
                    'k_unrolling': 'k += 2', 'j_unrolling': 'j += 2'}
        for action_id, fragment in expected.items():
            action = self.actions[action_id]
            params = {key: values[0] for key, values in action['parameter_options'].items()}
            body = strategy.generate_body(action, params)
            self.assertIn(fragment, body, action_id)
            self.assertNotIn('matrix_a[0][0] =', body)
        with self.assertRaises(ValueError):
            strategy.generate_body({'codegen': 'unreviewed'}, {})

    def test_preflight_does_not_create_run_or_touch_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            args = SimpleNamespace(run_id='preflight-test', resume=False, preflight=True,
                rounds=20, variant=69, model_id='gpt-5.6-sol', _explicit=set())
            prepared = (self.catalog, self.actions, topk_record(),
                [f'metric_{index}' for index in range(14)], 'int main(void) {}',
                {'family': 'test'}, 'test-variant', {'source_sha256': 'same'},
                {'python': 'test'})
            with (patch.object(strategy, 'ROOT', project),
                  patch.object(strategy, 'required_environment', return_value=prepared),
                  patch.object(measurement, 'require_api', side_effect=AssertionError('API called'))):
                strategy.execute(args)
            self.assertFalse((project / 'runs/online/matmul-strategy/preflight-test').exists())

    def test_mocked_run_records_measurement_and_preserves_raw_result_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            source = 'int source(void) { return 0; }'
            metrics = {f'metric_{index}': index / 10 for index in range(14)}
            prepared = (self.catalog, self.actions, topk_record(),
                [f'metric_{index}' for index in range(14)], source,
                {'family': 'test'}, 'test-variant', {'source_sha256': 'stable'},
                {'python': 'test'})
            args = SimpleNamespace(run_id='mock-run', resume=False, preflight=False,
                rounds=1, variant=69, model_id='gpt-5.6-sol', min_gain=.005,
                _explicit=set(), emu_timeout=1, build_timeout=1, api_timeout=1,
                api_attempts=1, max_output_tokens=100, base_url='https://invalid',
                api_mode='chat', chat_token_param='max_tokens', emu_root=project,
                matmul_root=project, am_root=project, llvm_root=project)
            measured = []

            def fake_measure(args, run, trial, code, *unused):
                trial.mkdir(parents=True, exist_ok=True)
                (trial / 'app').mkdir(exist_ok=True)
                (trial / 'app/main.c').write_text(code, encoding='utf-8')
                cycles = 100 if trial.name == 'baseline' else 90
                result = {'status': 'measured', 'compile_ok': True, 'correct': True,
                    'cycles': cycles, 'metrics': metrics, 'source_sha256': strategy.sha(trial / 'app/main.c'),
                    'binary_sha256': 'binary', 'evidence': {}}
                (trial / 'result.json').write_text(json.dumps(result), encoding='utf-8')
                measured.append(trial.name)
                return result

            with (patch.object(strategy, 'ROOT', project),
                  patch.object(strategy, 'required_environment', return_value=prepared),
                  patch.object(strategy, 'measure', side_effect=fake_measure),
                  patch.object(strategy, 'llm_edit', return_value=json.dumps(self.proposal())),
                  patch.object(strategy, 'replace_active_body', side_effect=lambda text, variant, body: text + '\n' + body),
                  patch.object(measurement, 'require_api')):
                strategy.execute(args)

            run = project / 'runs/online/matmul-strategy/mock-run'
            self.assertEqual(measured, ['baseline', 'round-01'])
            self.assertEqual(read_json(run / 'round-01/result.json')['cycles'], 90)
            self.assertEqual(read_json(run / 'round-01/round-summary.json')['status'], 'measured')
            samples = [json.loads(line) for line in (run / 'action_outcomes.jsonl').read_text().splitlines()]
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]['outcome']['cycles_after'], 90)
            self.assertEqual(samples[0]['direction_id'], 'memory_locality')
            self.assertEqual(read_json(run / 'manifest.json')['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
