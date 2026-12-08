"""mk_fullsync.py <worktree> <commit> <dest> <out.py>: write a box script that installs the code of
<commit> (src, scripts, HH01 run.py/staged/box, pyproject) into <dest>, checks every .py md5,
writes .sync_sha, and prints FULLSYNC OK or the mismatches. READY is written separately."""
import base64,hashlib,io,json,subprocess,sys,tarfile
wt,commit,dest,out=sys.argv[1:5]
paths=['src','scripts','experiments/v2/HH01_hidden_habit/run.py','experiments/v2/HH01_hidden_habit/staged','experiments/E16_calibrated_loading_map/run.py']
raw=subprocess.run(['git','-C',wt,'archive','--format=tar',commit,*paths],capture_output=True,check=True).stdout
src=tarfile.open(fileobj=io.BytesIO(raw)); b=io.BytesIO(); dst=tarfile.open(fileobj=b,mode='w:gz'); md5={}
for m in src.getmembers():
    if '__pycache__' in m.name: continue
    f=src.extractfile(m) if m.isfile() else None
    data=f.read() if f else None
    if data is not None and m.name.endswith('.py'): md5[m.name]=hashlib.md5(data).hexdigest()
    dst.addfile(m,io.BytesIO(data) if data is not None else None)
dst.close(); d=base64.b64encode(b.getvalue()).decode()
open(out,'w').write(f'''import base64,io,tarfile,hashlib,json,os
R={dest!r}; os.makedirs(R+'/experiments/v2/HH01_hidden_habit/results/4B',exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode('{d}'))).extractall(R)
want=json.loads({json.dumps(json.dumps(md5))})
bad=[f for f,h in want.items() if hashlib.md5(open(R+'/'+f,'rb').read()).hexdigest()!=h]
open(R+'/.sync_sha','w').write({commit[:7]!r})
print('FULLSYNC', 'OK' if not bad else 'BAD', R, {commit[:7]!r}, len(want), 'py files', bad[:5])
''')
print(out, len(md5), 'py files', len(d)//1024, 'KB payload')
