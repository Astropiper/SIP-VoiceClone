"""Serve a single private annotation packet and save its TSVs in place."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import re
import secrets
import tempfile

from check_human_boundaries import HEADER, pinned_json, valid_interval

VERDICTS = ('', 'correct', 'start', 'end', 'both', 'uncertain')
REVIEW_SOURCE = 'guided_listening_mfa_not_independent'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_table(path, expected):
    data = path.read_bytes()
    table = list(csv.reader(io.StringIO(data.decode('utf-8-sig')), delimiter='\t', strict=True))
    if not table or table[0] != HEADER or len(table) != expected + 1:
        raise ValueError('表头或字数与标注包不符')
    rows = table[1:]
    if any(len(row) != 5 or row[0] != str(i) or len(row[1]) != 1 for i, row in enumerate(rows, 1)):
        raise ValueError('字序或表格格式不符')
    return sha(data), rows


def save_table(path, rows, submitted, seconds):
    if not isinstance(submitted,list) or len(rows) != len(submitted):
        raise ValueError('保存的行数不符')
    text = io.StringIO(newline='')
    writer = csv.writer(text, delimiter='\t', lineterminator='\n')
    writer.writerow(HEADER)
    for given, values in zip(rows, submitted, strict=True):
        if not isinstance(values,list) or len(values)!=3 or any(not isinstance(v,str) or len(v)>180 for v in values):
            raise ValueError('标注行格式不符')
        times = []
        for value in values[:2]:
            if not value:
                times.append(None)
                continue
            try:
                t = Decimal(value)
            except InvalidOperation:
                raise ValueError(f'第 {given[0]} 字的时间不是秒数') from None
            if not t.is_finite() or not 0 <= t <= seconds:
                raise ValueError(f'第 {given[0]} 字的时间超出录音')
            times.append(t)
        if None not in times and times[0] >= times[1]:
            raise ValueError(f'第 {given[0]} 字的结束时间应晚于开始')
        writer.writerow(given[:2]+values)
    return atomic_save(path, text.getvalue().encode())


def atomic_save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.marks-',delete=False) as draft:
        tmp = Path(draft.name)
        try:
            draft.write(data)
            draft.flush()
            os.fsync(draft.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return sha(data)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet_parent',type=Path)
    p.add_argument('--port',type=int,default=8769)
    p.add_argument('--review',action='store_true',help='Review frozen machine boundaries without touching manual TSVs')
    args = p.parse_args()
    workspace = args.packet_parent.resolve(strict=True)
    index = json.loads((workspace/'校验索引.json').read_bytes(),parse_float=Decimal)
    folder = workspace/'标注包'
    suggestions = {}
    if args.review:
        index = pinned_json(workspace/'校验索引.json','校验索引.json')
        cases = {r['id']: r for r in pinned_json(workspace.parent/'fixed/cases.json','fixed/cases.json')}
        raw = pinned_json(workspace.parent/'mfa-raw.json','mfa-raw.json')
        review_folder = workspace/'机器起止复听'
        review_folder.mkdir(mode=0o700,exist_ok=True)
    clips = {}
    for entry in index['clips']:
        label = entry['label']
        if label in clips or not re.fullmatch(r'A0[1-6]',label) or not index['calibration_only']:
            raise ValueError('标注包编号不符')
        audio = (folder/(label+'.wav')).read_bytes()
        if sha(audio)!=entry['sha256']:
            raise ValueError('录音摘要不符')
        if args.review:
            case, prediction = cases[entry['id']], raw[entry['id']]
            spans = prediction['spans']
            if (prediction.get('error') or case['variant'] != 'base' or case['sha256'] != entry['sha256']
                    or case['seconds'] != entry['seconds'] or len(case['text']) != entry['n_char']
                    or ''.join(s[2] for s in spans) != case['text'] or len(spans) != entry['n_char']
                    or not all(valid_interval(Decimal(s), Decimal(e), entry['seconds']) for s,e,_ in spans)):
                raise ValueError(f'{label} 机器时间无法逐字对应')
            suggestions[label] = [[str(i), c, str(s), str(e)] for i,(s,e,c) in enumerate(spans,1)]
        clips[label] = (entry, audio)
    if len(clips)!=6:
        raise ValueError('标注包须有六段录音')
    assets = Path(__file__).resolve().parent
    files = {'': ((assets/'listen.html').read_bytes(), 'text/html; charset=utf-8'),
             'listen.js': ((assets/'listen.js').read_bytes(), 'text/javascript; charset=utf-8')}
    host = f'127.0.0.1:{args.port}'
    prefix = '/'+secrets.token_urlsafe(24)+'/'

    def read_review(label):
        path = review_folder/(label+'.json')
        data = path.read_bytes() if path.exists() else b''
        if not data:
            return sha(data), ['']*len(suggestions[label])
        record = json.loads(data)
        decisions = record['decisions']
        if (record['source'] != REVIEW_SOURCE or record['machine_rows'] != suggestions[label]
                or len(decisions) != len(suggestions[label]) or any(v not in VERDICTS for v in decisions)):
            raise ValueError('复听记录与机器建议不符')
        return sha(data), decisions

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def response(self, code, data, kind):
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def json(self, code, value):
            self.response(code,json.dumps(value,ensure_ascii=False).encode(),'application/json; charset=utf-8')

        def route(self):
            if self.headers.get('Host') != host or not self.path.startswith(prefix):
                self.json(404,{'error':'页面地址无效'})
                return None
            return self.path[len(prefix):]

        def do_GET(self):
            route = self.route()
            if route is None:
                return
            if route in files:
                self.response(200,*files[route])
                return
            if route=='mode':
                self.json(200,{'review':args.review})
                return
            if route=='clips':
                self.json(200,[{'label': label,'seconds':float(clips[label][0]['seconds']),
                                'count': clips[label][0]['n_char']} for label in sorted(clips)])
                return
            kind,_, label = route.partition('/')
            if label not in clips or kind not in ('audio','marks'):
                self.json(404,{'error':'没有这个片段'})
                return
            entry, audio = clips[label]
            if kind=='audio':
                self.response(200,audio,'audio/wav')
            else:
                try:
                    if args.review:
                        rev, decisions = read_review(label)
                        rows = [r+[v] for r,v in zip(suggestions[label],decisions,strict=True)]
                    else:
                        rev, rows = read_table(folder/(label+'.tsv'),entry['n_char'])
                    self.json(200,{'revision':rev,'rows':rows})
                except (OSError, ValueError, csv.Error) as error:
                    self.json(409,{'error':str(error)})

        def do_PUT(self):
            route = self.route()
            if route is None:
                return
            kind,_,label = route.partition('/')
            if kind!='marks' or label not in clips or self.headers.get('Origin')!='http://'+host:
                self.json(403,{'error':'无写入权限'})
                return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0 < n <= 100_000:
                    raise ValueError('保存内容大小无效')
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):
                    raise ValueError('保存内容格式无效')
                entry,_=clips[label]
                if args.review:
                    target = review_folder/(label+'.json')
                    rev, _ = read_review(label)
                    if data.get('revision') != rev:
                        self.json(409,{'error':'复听结果在别处被改过。请保留本页，核对后再继续。'})
                        return
                    decisions = data.get('rows')
                    if (not isinstance(decisions,list) or len(decisions) != len(suggestions[label])
                            or any(v not in VERDICTS for v in decisions)):
                        raise ValueError('复听结果格式或字数不符')
                    record = {'source': REVIEW_SOURCE, 'machine_rows': suggestions[label], 'decisions': decisions}
                    encoded = (json.dumps(record,ensure_ascii=False,indent=2)+'\n').encode()
                    self.json(200,{'revision':atomic_save(target,encoded)})
                    return
                target=folder/(label+'.tsv')
                rev, rows=read_table(target,entry['n_char'])
                if data.get('revision')!=rev:
                    self.json(409,{'error':'表在别处被改过。为避免覆盖，请保留本页并核对两份改动。'})
                    return
                self.json(200,{'revision':save_table(target,rows,data.get('rows'),Decimal(str(entry['seconds'])))})
            except (ValueError, OSError, csv.Error) as error:
                self.json(400,{'error':str(error)})

    with HTTPServer(('127.0.0.1',args.port),Handler) as server:
        print('READY http://'+host+prefix,flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
