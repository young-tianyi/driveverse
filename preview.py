"""Local static preview with HTTP byte-range support for video seeking."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import argparse
class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.byte_range=None
        path=Path(self.translate_path(self.path))
        header=self.headers.get('Range')
        if header and path.is_file():
            size=path.stat().st_size
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
            if match:
                first,last=match.groups()
                if first:
                    start=int(first);end=min(int(last) if last else size-1,size-1)
                else:
                    start=max(0,size-int(last));end=size-1
                if start>=size or start>end:
                    self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return None
                stream=path.open('rb');stream.seek(start);self.byte_range=(start,end)
                self.send_response(206);self.send_header('Content-Type',self.guess_type(str(path)));self.send_header('Content-Range',f'bytes {start}-{end}/{size}');self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes');self.send_header('Cache-Control','no-cache');self.end_headers();return stream
        return super().send_head()
    def copyfile(self,source,outputfile):
        if self.byte_range:
            remaining=self.byte_range[1]-self.byte_range[0]+1
            while remaining>0:
                block=source.read(min(65536,remaining))
                if not block:break
                outputfile.write(block);remaining-=len(block)
        else:super().copyfile(source,outputfile)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766);args=parser.parse_args()
    import functools
    server=ThreadingHTTPServer(('127.0.0.1',args.port),functools.partial(RangeHandler,directory=str(Path(__file__).parent)))
    print(f'DriveVerse: http://127.0.0.1:{args.port}',flush=True)
    server.serve_forever()
