"""Check independent human boundaries against the frozen MFA timing pilot."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import median


PINS = {
    'fixed/cases.json': '44cef26cfdbc6298fff9f77e349bb2e12d7a0a21331174a3f31a9373adb4d53c',
    'mfa-raw.json': '39840407a7ac43475352b053ba15b091a27d4efccebaaae3e42e9a51ee555e88',
    '校验索引.json': 'fa8ccb87a8c79f8fa59b7d8258d3583ab6b24b6aea173227db1a48d65014d7ca',
}
HEADER = ['字序', '字', '起点_秒', '终点_秒', '备注']
UNRESOLVED = ('不确定', '听不清', '没念', '漏读', '未读', '不清楚')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned_json(path, pin):
    data = path.read_bytes()
    if digest(data) != PINS[pin]:
        raise ValueError(f'校验摘要不匹配：{pin}')
    return json.loads(data, parse_float=Decimal)


def valid_interval(start, end, seconds):
    return start.is_finite() and end.is_finite() and 0 <= start < end <= seconds


def read_marks(data, text, seconds):
    rows = list(csv.reader(io.StringIO(data.decode('utf-8-sig')), delimiter='\t', strict=True))
    if not rows or rows[0] != HEADER or len(rows) != len(text) + 1:
        raise ValueError('表头或字数变化')
    timings = {}
    issues = []
    last_end = Decimal(0)
    for i, (char, row) in enumerate(zip(text, rows[1:], strict=True), 1):
        if len(row) != 5 or row[:2] != [str(i), char]:
            raise ValueError(f'第 {i} 字行格式变化')
        start, end, note = [v.strip() for v in row[2:]]
        if any(term in note for term in UNRESOLVED):
            issues.append({'position': i, 'reason': '人工注明未确定'})
        elif not start or not end:
            issues.append({'position': i, 'reason': '时间未填齐'})
        else:
            try:
                s, e = Decimal(start), Decimal(end)
            except InvalidOperation:
                issues.append({'position': i, 'reason': '时间不是秒数'})
                continue
            if not valid_interval(s, e, seconds):
                issues.append({'position': i, 'reason': '起止相同、倒序或越界'})
            elif s < last_end:
                issues.append({'position': i, 'reason': '与前字重叠'})
            else:
                timings[i] = (s, e)
                last_end = e
    return timings, issues


def boundary_stats(points):
    if not points:
        return None
    ordered = sorted(points)
    n = len(ordered)
    med = median(ordered)
    p90 = ordered[(9*n + 9)//10 - 1]
    return {
        'n': n, 'median_ms': float(med), 'p90_ms': float(p90), 'max_ms': float(ordered[-1]),
        'meets_limit': med <= 40 and p90 <= 100,
    }


def evaluate(packet, clips, cases, raw, automatic_gate):
    results = []
    absolute_errors = [[], []]
    expected, measured = 0, 0
    for item in clips:
        label = item['label']
        case = cases[item['id']]
        text = case['text']
        expected += len(text)
        file = packet/(label+'.tsv')
        audio = packet/(label+'.wav')
        if (item['sha256'] != case['sha256'] or item['n_char'] != len(text)
                or item['seconds'] != case['seconds'] or case['variant'] != 'base'
                or digest(audio.read_bytes()) != case['sha256']):
            raise ValueError(f'{label} 题目或录音不匹配')
        try:
            data = file.read_bytes()
            timing, issues = read_marks(data, text, case['seconds'])
        except (OSError, ValueError, csv.Error) as exc:
            results.append({'label': label, 'expected': len(text), 'measured': 0, 'table_error': str(exc)})
            continue
        prediction = raw[item['id']]
        spans = prediction['spans']
        if (prediction.get('error') or len(spans) != len(text)
                or any(a[2] != c for a, c in zip(spans, text, strict=True))):
            raise ValueError(f'{label} 冻结的机器输出无法逐字匹配')
        per_clip = [[], []]
        for i, (start, end) in timing.items():
            for j, ref in enumerate((start, end)):
                loss = abs(spans[i-1][j] - ref)*1000
                absolute_errors[j].append(loss)
                per_clip[j].append(loss)
        measured += len(timing)
        results.append({'label': label, 'expected': len(text), 'measured': len(timing), 'issues': issues,
                        'table_sha256': digest(data), 'start': boundary_stats(per_clip[0]),
                        'end': boundary_stats(per_clip[1])})
    start, end = map(boundary_stats, absolute_errors)
    if measured != expected:
        status = 'incomplete'
    elif not automatic_gate or not (start['meets_limit'] and end['meets_limit']):
        status = 'blocked'
    else:
        status = 'passed'
    return {'status': status, 'automatic_gate': automatic_gate, 'expected': expected,
            'measured': measured, 'start': start, 'end': end, 'clips': results}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet_parent',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    opts = parser.parse_args()
    work = opts.packet_parent.resolve(strict=True)
    root = work.parent
    index = pinned_json(work/'校验索引.json','校验索引.json')
    cases = pinned_json(root/'fixed/cases.json','fixed/cases.json')
    raw = pinned_json(root/'mfa-raw.json','mfa-raw.json')
    auto = json.loads((root/'mfa-result.json').read_bytes())['automatic_gate'] is True
    if (root/'mfa-run.exit').read_text().strip() != '0' or index.get('calibration_only') is not True:
        raise ValueError('原始试跑或人工题清单未核验')
    result = evaluate(work/'标注包', index['clips'], {r['id']:r for r in cases}, raw, auto)
    with opts.out.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='clips'},ensure_ascii=False,allow_nan=False))
    return {'passed': 0, 'blocked': 2, 'incomplete': 3}[result['status']]


if __name__ == '__main__':
    raise SystemExit(main())
