"""One persistent inference process with bounded request waits and no retries."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import uuid

from closed_loop.runtime.config import ROOT
from closed_loop.runtime.worker import RPC_SCHEMA


class ProcessBackend:
    def __init__(self, config, directory):
        self.config=config;self.directory=Path(directory);self.process=None;self.failed=False
        self.replies=queue.Queue();self.lock=threading.Lock();self.log=None

    def _start(self):
        self.directory.mkdir(parents=True,exist_ok=True)
        settings_path=self.directory/'settings.private.json'
        settings_path.write_text(json.dumps(self.config['settings'],allow_nan=False));settings_path.chmod(0o600)
        environment=os.environ.copy()
        environment.update({k:str(v) for k,v in self.config.get('environment',{}).items()})
        environment['PATH']=str(Path(self.config['python']).parent)+os.pathsep+environment.get('PATH','')
        paths=[str(ROOT),*self.config['python_path']]
        environment['PYTHONPATH']=os.pathsep.join(paths+[environment.get('PYTHONPATH','')])
        self.log=(self.directory/'worker.stderr.log').open('ab')
        self.process=subprocess.Popen([self.config['python'],'-m','closed_loop.runtime.worker',
            '--factory',self.config['factory'],'--settings',str(settings_path)],
            cwd=self.config['working_dir'],env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.log,text=True,bufsize=1)
        def read():
            try:
                for line in self.process.stdout:
                    self.replies.put(json.loads(line))
                self.replies.put(RuntimeError('world-model worker exited; see worker.stderr.log'))
            except Exception as exc:self.replies.put(RuntimeError(f'invalid worker response: {exc}'))
        self.reader=threading.Thread(target=read,name='world-model-replies',daemon=True);self.reader.start()

    def request(self, operation, payload):
        with self.lock:
            if self.failed:raise RuntimeError('world-model process failed; create a new pipeline session')
            if self.process is None:self._start()
            request_id=uuid.uuid4().hex
            request={'schema_version':RPC_SCHEMA,'request_id':request_id,'operation':operation,'payload':payload}
            try:
                self.process.stdin.write(json.dumps(request,allow_nan=False)+'\n');self.process.stdin.flush()
                try:response=self.replies.get(timeout=self.config['timeout_s'])
                except queue.Empty:raise TimeoutError(f'world-model {operation} timed out after {self.config["timeout_s"]}s')
                if isinstance(response,Exception):raise response
                if response.get('schema_version') != RPC_SCHEMA or response.get('request_id') != request_id:
                    raise RuntimeError('world-model response does not match pending request')
                if not response.get('ok'):raise RuntimeError(response.get('error','world-model request failed'))
                return response.get('result')
            except Exception:
                self.failed=True;self._terminate();raise

    def _terminate(self):
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=3)
            for stream in (self.process.stdin,self.process.stdout):
                if stream:stream.close()
        if self.log:self.log.close()

    def close(self):
        if self.process is None:return
        if not self.failed and self.process.poll() is None:
            try:self.request('close',{})
            except Exception:pass
        self._terminate()
