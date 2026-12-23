from pathlib import Path
import csv,json
out=Path(__file__).resolve().parent.parent
def rows(n):
    with (out/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
stats=rows('summary')
regions=rows('regions')
pairs=rows('paired')
def table(head,rs):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>' for h in head.split())+'</tr>'+''.join('<tr>'+''.join('<td>'+str(t)+'</td>' for t in row)+'</tr>' for row in rs)+'</table></div>'
def fmt(x,n=5):
    v=float(x)
    return f'{v:+.{n}f}' if abs(v)>=10**-n or v==0 else f'{v:+.2e}'
def summary(metric):
    data=[]
    for r in stats:
        if r['metric']!=metric:continue
        f=lambda k:fmt(r[k],5 if metric=='PSNR' else 8)
        data.append([r['dataset'],r['pair'],r['win']+'/'+r['n']+' · '+format(float(r['win_pct']),'.1f')+'%',r['tie'],r['loss'],f('mean'),f('median'),f('max_delta')+'<br>'+r['max_image'],f('min_delta')+'<br>'+r['min_image'],f('without_extremes')])
    return table('資料集 比較 提升 平手 下降 平均 中位數 最大提升 最大退步 去頭尾平均',data)
def gallery():
    html=''
    for ds,keys in json.loads((out/'cases.json').read_text()).items():
        for i,k in enumerate(keys):
            crops=[r for r in regions if r['image']==k]
            name=crops[0]['dataset']
            if i==0:html+=f'<h3>{name}</h3>'
            tag='、'.join(r['pair']+label for r in stats if r['dataset']==name and r['metric']=='PSNR' for label,key in [(' 最大提升','max_image'),(' 最大退步','min_image')] if r[key]==k) or 'D-C 接近中位數'
            file=ds+'_'+k
            p=[r for r in pairs if r['dataset']==name and r['image']==k]
            html+=f'<details><summary>{k}　{tag}</summary><a href="{file}"><img loading="lazy" src="{file}"></a>'
            html+=table('區域 D平均附加權重 B−A(dB) D−C(dB) E−B(dB)',[['全圖','—']+[fmt(r['delta_PSNR']) for r in p]]+[[label,format(float(r['added']),'.5f')]+[fmt(r[m]) for m in ('B-A','D-C','E-B')] for label,r in zip(['邊界','紋理','暗部' if crops[-1]['region']=='Dark' else '相對暗區'],crops)])
            html+='</details>'
    return html
def publish():
    template=Path(__file__).with_name('analysis_text.html')
    html=(template.read_text(encoding='utf8').replace('@PSNR',summary('PSNR')).replace('@SSIM',summary('SSIM')).replace('@GALLERY',gallery()).replace('@ALPHA',table('資料集 B固定 D聯合學習 E只學係數',[[r['dataset'],'0.100000',format(float(r['D']),'.6f'),format(float(r['E']),'.6f')] for r in rows('alpha')])))
    (out/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':publish()
