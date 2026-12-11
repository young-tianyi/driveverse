"""Local HTTP starter for a policy that returns driving.action.v1 controls."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json


def predict(observation):
    """Replace this body with inference and conversion to driving controls."""
    return {
        'schema_version': 'driving.action.v1',
        'observation_id': observation['observation_id'],
        'valid_for_s': observation['control_period_s'],
        'acceleration_mps2': -0.5,
        'lateral_speed_mps': 0.0,
    }


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ('/reset', '/act'):
            self.send_error(404)
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/reset':
                # Initialize per-episode state from payload['interface'] here.
                result = {}
            else:
                result = {'action': predict(payload['observation'])}
            body = json.dumps(result, allow_nan=False).encode()
        except (ValueError, TypeError, KeyError) as error:
            self.send_error(400, str(error))
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    options = parser.parse_args()
    with HTTPServer(('127.0.0.1', options.port), Handler) as server:
        print(f'Policy service listening on http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()
