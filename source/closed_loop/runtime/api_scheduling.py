"""Share provider request slots across GPU workers; inference stays independent."""
from contextlib import contextmanager
import fcntl
from functools import wraps
import os
from pathlib import Path
import time


@contextmanager
def provider_slot():
    count=int(os.environ.get('SCENARIO_API_CONCURRENCY','0'))
    if not count:
        yield
        return
    folder=Path(os.environ['SCENARIO_API_SLOT_DIR']);folder.mkdir(parents=True,exist_ok=True)
    streams=[(folder/f'{i}.lock').open('a') for i in range(count)]
    try:
        while True:
            for stream in streams:
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                try:
                    yield
                finally:fcntl.flock(stream,fcntl.LOCK_UN)
                return
            time.sleep(.2)
    finally:
        for stream in streams:stream.close()


def scheduled_request(function):
    @wraps(function)
    def request(*args,**kwargs):
        with provider_slot():
            return function(*args,**kwargs)
    return request
