"""Download and verify the exact paper-v26 runtime resources (no training data)."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys,tarfile,time,urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from validate_assets import sha,verify

def checked(path,info):
    return path.is_file() and path.stat().st_size==info['size'] and sha(path)==info['sha256']

def download(url,path,info):
    if checked(path,info):return
    tmp=path.with_name(path.name+'.partial')
    if checked(tmp,info):tmp.replace(path);return
    for attempt in range(4):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset>=info['size']:tmp.unlink();offset=0
            req=urllib.request.Request(url,headers={'User-Agent':'ibfm-dual-v26','Range':f'bytes={offset}-'})
            with urllib.request.urlopen(req,timeout=90) as response:
                append=offset>0 and response.status==206
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Invalid download range')
                total=offset if append else 0;last=time.monotonic()
                with tmp.open('ab' if append else 'wb') as f:
                    while data:=response.read(4*1024*1024):
                        f.write(data);total+=len(data)
                        if time.monotonic()-last>10:
                            print(f'{path.name}: {total/1e6:.0f}/{info["size"]/1e6:.0f} MB',flush=True);last=time.monotonic()
            if not checked(tmp,info):
                tmp.unlink();raise RuntimeError('Size/SHA-256 mismatch: '+path.name)
            tmp.replace(path);return
        except Exception:
            if attempt==3:raise
            time.sleep(2*(attempt+1))

def unpack(archive,manifest):
    # Only regular files explicitly listed in our SHA-256 manifest are accepted.
    expected=manifest['files'];seen=set()
    with tarfile.open(archive,'r:gz') as tf:
        for member in tf:
            if member.name not in expected or not member.isfile() or member.name in seen:
                raise RuntimeError('Unexpected archive entry: '+member.name)
            dest=(ROOT/member.name).resolve()
            if not dest.is_relative_to(ROOT):raise RuntimeError('Unsafe resource path')
            seen.add(member.name);dest.parent.mkdir(parents=True,exist_ok=True)
            if checked(dest,expected[member.name]):continue
            tmp=dest.with_name(dest.name+'.partial')
            with tf.extractfile(member) as source,tmp.open('wb') as target:shutil.copyfileobj(source,target)
            if not checked(tmp,expected[member.name]):raise RuntimeError('Resource checksum mismatch: '+member.name)
            tmp.replace(dest)
    if seen!=set(expected):raise RuntimeError('Incomplete resource archive')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,help='Read already-downloaded Release assets from this directory')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();m=json.loads((ROOT/'assets.json').read_text())
    if a.verify_only:verify(ROOT,full=True);return
    if not (ROOT/'repo/ibfm/humanoidverse').is_dir():
        raise SystemExit('Initialize the pinned submodule first: GIT_LFS_SKIP_SMUDGE=1 git submodule update --init')
    cache=a.asset_dir.resolve() if a.asset_dir else ROOT/'.downloads';cache.mkdir(parents=True,exist_ok=True)
    for item in m['downloads']:
        dest=cache/item['name']
        if a.asset_dir:
            if not checked(dest,item):raise RuntimeError('Missing or invalid local asset: '+str(dest))
        else:
            url=f'https://github.com/sysu-3d-embodied/ibfm-dual/releases/download/{m["tag"]}/{item["name"]}'
            download(url,dest,item)
        if item['kind']=='resources':unpack(dest,m)
    final=ROOT/m['checkpoint']['path'];final.parent.mkdir(parents=True,exist_ok=True)
    if not checked(final,m['checkpoint']):
        tmp=final.with_name(final.name+'.partial')
        with tmp.open('wb') as target:
            for item in m['downloads']:
                if item['kind']=='checkpoint_part':
                    with (cache/item['name']).open('rb') as source:shutil.copyfileobj(source,target,8*1024*1024)
        if not checked(tmp,m['checkpoint']):raise RuntimeError('Assembled checkpoint checksum mismatch')
        tmp.replace(final)
    verify(ROOT,full=True)
    print('Runtime assets ready. Download cache can be removed after installation.',flush=True)

if __name__=='__main__':main()
