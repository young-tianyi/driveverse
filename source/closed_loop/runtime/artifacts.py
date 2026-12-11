"""Read and publish JSON rollout artifacts."""
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if path and Path(path).is_file() else {}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path,value):
    """Publish an artifact atomically for concurrent readers."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n', encoding='utf-8');temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)
