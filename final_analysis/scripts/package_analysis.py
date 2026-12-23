from pathlib import Path
import zipfile,re,csv
from PIL import Image
d=Path(__file__).resolve().parent.parent
def rows(n):return list(csv.DictReader(open(d/(n+'.csv'),encoding='utf-8-sig')))
assert [len(rows(n)) for n in ('paired','summary','audit','regions','alpha')]==[645,18,15,42,3]
for r in rows('summary'):
    vs=[float(p['delta_'+r['metric']]) for p in rows('paired') if p['dataset']==r['dataset'] and p['pair']==r['pair']]
    assert abs(sum(vs)/len(vs)-float(r['mean']))<1e-10
    assert sum(v>0 for v in vs)==int(r['win'])
doc=(d/'index.html').read_text(encoding='utf8')
assert doc.count('<details>')==14 and '@GALLERY' not in doc
files=set(re.findall(r'(?:href|src)="([^"#]+)"',doc))
assert len(files)==19
with zipfile.ZipFile(d/'CSE327_analysis.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(files|{'index.html','README.txt'}):
        if f.endswith('.png'):Image.open(d/f).verify()
        z.write(d/f,f)
    for f in ['analysis_text.html','analysis_report.py','analysis_figures.py','compare_analysis.py','replay_analysis.py','finish_analysis.py','package_analysis.py']:
        z.write(d/'scripts'/f,'scripts/'+f)
with zipfile.ZipFile(d/'CSE327_analysis.zip') as z:
    assert z.testzip() is None and files.issubset(z.namelist())
    print(len(z.namelist()),(d/'CSE327_analysis.zip').stat().st_size)
