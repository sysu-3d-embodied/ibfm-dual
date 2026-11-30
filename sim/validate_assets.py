from pathlib import Path
import json,hashlib,argparse
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify(root,full=True):
    manifest=json.loads((root/'assets.json').read_text())
    expected=dict(manifest['files']);m=manifest['checkpoint'];expected[m['path']]=m
    for name,item in expected.items():
        p=root/name
        if not p.is_file() or p.stat().st_size!=item['size']:raise RuntimeError('Missing or incomplete asset: '+name+'; run python3 tools/download_assets.py')
        if full and sha(p)!=item['sha256']:raise RuntimeError('Asset checksum mismatch: '+name)
    print('Assets verified:',len(expected),'files; SHA-256' if full else 'files; sizes',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');a=parser.parse_args()
    verify(Path(__file__).resolve().parents[1],not a.quick)
