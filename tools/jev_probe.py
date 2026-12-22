"""선택적으로 설정을 확인하고 원격 평가 요청을 보낸다."""
import argparse
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ('FLYBODY_PYTHON', 'FLYBODY_LAUNCHER', 'FLYBODY_SOURCE', 'FLYBODY_DATA', 'FLYBODY_BRAIN', 'FLYBODY_WALKING_POLICY', 'FLYBODY_FLIGHT_POLICY')


def load_config(path):
    values = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def make_request(config):
    key = config.get('TYPESAFE_API_KEY', '')
    if not key:
        raise ValueError('TYPESAFE_API_KEY 값이 필요합니다.')
    for name in PATH_KEYS:
        value = config.get(name, '')
        path = Path(value)
        if not value or not (path if path.is_absolute() else ROOT / path).exists():
            raise ValueError(f'{name} 경로를 확인하세요.')
    endpoint = config.get('TYPESAFE_ENDPOINT', '')
    if endpoint != 'https://api.typesafe.ai/v1/systemone':
        raise ValueError('공식 접속 주소를 확인하세요.')
    payload = {'model': config.get('TYPESAFE_MODEL', 'jev-latest'), 'state': 'Flybody simulation assets are available locally.', 'questions': {'ready': {'type': 'noul', 'instructions': 'The statement says simulation assets are available.'}}}
    return urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')


def main():
    parser = argparse.ArgumentParser(description='선택적 연결 확인: 실행 시 원격 요청이 발생합니다.')
    parser.add_argument('--send', action='store_true', help='원격 요청을 명시적으로 실행')
    args = parser.parse_args()
    if not args.send:
        parser.error('원격 요청을 실행하려면 --send가 필요합니다.')
    try:
        request = make_request(load_config(ROOT / '.env'))
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
        print('연결 성공. 응답 항목:', ', '.join(data.get('answers', {}).keys()))
    except Exception as exc:
        if isinstance(exc, ValueError):
            print('설정 오류:', str(exc))
        else:
            print('요청 실패. 설정 및 연결 상태를 확인하세요.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
