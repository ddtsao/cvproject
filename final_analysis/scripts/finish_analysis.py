"""Run from project root with the project's CUDA environment."""
import csv,re,sys,json,yaml
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import util
out=Path('final_analysis')
out.mkdir(exist_ok=True)
sets={'LOLv1_full':'LOL-v1','LOLv2_real':'LOL-v2 Real','LOLv2_synthetic':'LOL-v2 Synthetic'}
pairs=['BA','DC','EB']
def logged(ds,m):
    s=(Path('experiments_logs/test')/ds.replace('_full','')/(m+'_test.log')).read_text(encoding='utf8',errors='replace')
    return [dict(re.findall(r'(\S+\.png): ([0-9.e+-]+)',s.split('# Validation # '+k+':')[-1].splitlines()[0])) for k in ('PSNR','SSIM')]
def paths(ds,m,kind='output'):
    return {p.name.split("'")[1]:p for p in (Path('results')/(ds+'_'+m)/'images'/kind).glob('*.png') if "'" in p.name}
def read(p):
    im=cv2.imread(str(p))
    assert im is not None,p
    return im
def metrics(a,b):
    return [util.calculate_psnr(a,b),util.calculate_ssim(a,b)]
def check(ds,m,scores):
    logs=logged(ds,m)
    assert set(scores)==set(logs[0])==set(logs[1]) and len(scores)==(15 if ds=='LOLv1_full' else 100)
    mismatches=[sum(f'{v[i]:.4e}'!=log[k] for k,v in scores.items()) for i,log in enumerate(logs)]
    print(ds,m,np.mean(list(scores.values()),axis=0),mismatches,flush=True)
    return mismatches
def scan():
    cv2.setNumThreads(1)
    for ds in reversed(sets):
        gt=paths(ds,'A','GT')
        for m in 'CEABD':
            files=paths(ds,m)
            with ThreadPoolExecutor(5) as pool:
                scores=dict(pool.map(lambda k:(k,metrics(read(files[k]),read(gt[k]))),logged(ds,m)[0]))
            check(ds,m,scores)
            (out/(ds+m+'.json')).write_text(json.dumps(scores))
if __name__=='__main__' and 'scan' in sys.argv: scan()
