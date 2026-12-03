"""Template method for one isolated operator experiment."""

import os
from abc import ABC, abstractmethod

from experiment_data import write_json


class ExperimentRunner(ABC):
    def __init__(self, args, trial, *, host_only):
        self.args = args
        self.trial = trial
        self.app = trial / 'app'
        self.source_path = self.app / 'main.c'
        self.result_path = trial / 'result.json'
        self.host_only = host_only

    def run(self):
        self.trial.mkdir(exist_ok=True)
        self.app.mkdir(exist_ok=True)
        self._stage_source()
        cached = self._load_cached()
        if cached is not None:
            return cached

        result = self._compile()
        if result is None:
            result = self._check_host()
        if result is None:
            result = self._host_result() if self.host_only else self._collect_rtl()
        self._save_result(result)
        return result

    def _toolchain_environment(self, am):
        env = dict(os.environ)
        env.pop('OPENAI_API_KEY', None)
        env.update(AM_HOME=str(am), LLVM_HOME=str(self.args.llvm_root))
        return env

    def _save_result(self, result):
        write_json(self.result_path, result)

    @abstractmethod
    def _stage_source(self):
        """Stage the source, checking the identity of any existing copy."""

    @abstractmethod
    def _load_cached(self):
        """Return an audited previous result or None to continue."""

    @abstractmethod
    def _compile(self):
        """Compile the target. Return a terminal result on recorded failure."""

    @abstractmethod
    def _check_host(self):
        """Validate on the host. Return a terminal result on recorded failure."""

    @abstractmethod
    def _host_result(self):
        """Return the summary for a host-only experiment."""

    @abstractmethod
    def _collect_rtl(self):
        """Run RTL collection, verify its evidence, and return the result."""
