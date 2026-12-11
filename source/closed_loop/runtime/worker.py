"""GPU-environment worker. JSON Lines go to stdout; model prints go to stderr."""
from __future__ import annotations
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import traceback

RPC_SCHEMA = 'world_model.rpc.v1'


def serve(factory_spec, settings, input_stream=None, output_stream=None):
    incoming = input_stream or sys.stdin
    protocol_output = output_stream or sys.stdout
    protocol_fd = None
    if output_stream is None:
        # Native CUDA/C++ libraries write to fd 1, bypassing sys.stdout.
        # Keep the RPC pipe on a private descriptor and redirect all library
        # diagnostics to stderr, including extension compilation messages.
        try:
            if protocol_output.fileno() == 1:
                protocol_fd = os.dup(1)
                protocol_output = os.fdopen(os.dup(protocol_fd), 'w', buffering=1)
                os.dup2(2, 1)
        except (AttributeError, OSError, ValueError):
            pass
    # Includes library imports and background Python prints during generation.
    original_stdout = sys.stdout
    sys.stdout = sys.stderr
    backend = None
    try:
        module, factory = factory_spec.split(':',1)
        backend = getattr(importlib.import_module(module),factory)(settings)
        for line in incoming:
            request = None
            try:
                request = json.loads(line)
                if request.get('schema_version') != RPC_SCHEMA:
                    raise ValueError('unsupported RPC schema')
                operation = request['operation']
                if operation == 'reset': result = backend.reset(request['payload'])
                elif operation == 'generate': result = backend.generate(request['payload'])
                elif operation == 'close':
                    if callable(getattr(backend,'close',None)):backend.close()
                    backend=None
                    result = {'closed':True}
                else:raise ValueError('unsupported worker operation')
                response = {'schema_version':RPC_SCHEMA,'request_id':request['request_id'],'ok':True,'result':result}
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = {'schema_version':RPC_SCHEMA,'request_id':request.get('request_id') if isinstance(request,dict) else None,
                            'ok':False,'error':f'{type(exc).__name__}: {exc}'}
            protocol_output.write(json.dumps(response,allow_nan=False)+'\n');protocol_output.flush()
            if request and request.get('operation') == 'close':return
    finally:
        sys.stdout = original_stdout
        # EOF/parent exit must release the loaded model too.
        if backend and callable(getattr(backend,'close',None)):
            backend.close()
        if protocol_fd is not None:
            protocol_output.close()
            os.dup2(protocol_fd, 1)
            os.close(protocol_fd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factory',required=True);parser.add_argument('--settings',type=Path,required=True)
    args=parser.parse_args()
    serve(args.factory,json.loads(args.settings.read_text()))


if __name__=='__main__':main()
