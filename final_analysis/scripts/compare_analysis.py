from finish_analysis import *
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def replay(ds,m):
    return 'synthetic' in ds and m in 'CE'
def image(ds,m,k):
    if replay(ds,m): return read(out/(ds+m)/k)
    return read(paths(ds,m)[k])
def scores(ds,m):
    return json.loads((out/(ds+m+('_replay' if replay(ds,m) else '')+'.json')).read_text())
def compare():
    detail=[]; stats=[]; audit=[]; cases={}
    for ds,title in sets.items():
        raw={m:scores(ds,m) for m in 'ABCDE'}
        names=sorted(raw['A'])
        for m,s in raw.items():
            errors=check(ds,m,s)
            assert sum(errors)==0
            p,t=np.mean(list(s.values()),0)
            audit.append(dict(dataset=title,method=m,n=len(s),PSNR=p,SSIM=t,source='replay' if replay(ds,m) else 'saved',mismatch_P=errors[0],mismatch_S=errors[1]))
        cases[ds]=[]
        for a,b in pairs:
            delta=np.array([np.subtract(raw[a][k],raw[b][k]) for k in names])
            for k,(p,t) in zip(names,delta):
                detail.append(dict(dataset=title,image=k,pair=a+'-'+b,PSNR_new=raw[a][k][0],PSNR_ref=raw[b][k][0],delta_PSNR=p,SSIM_new=raw[a][k][1],SSIM_ref=raw[b][k][1],delta_SSIM=t))
            for metric,v in zip(['PSNR','SSIM'],delta.T):
                lo,hi=names[v.argmin()],names[v.argmax()]
                n=len(v)
                stats.append(dict(dataset=title,pair=a+'-'+b,metric=metric,n=n,win=int(sum(v>0)),tie=int(sum(v==0)),loss=int(sum(v<0)),win_pct=100*np.mean(v>0),mean=v.mean(),median=np.median(v),max_delta=v.max(),max_image=hi,min_delta=v.min(),min_image=lo,without_extremes=np.sort(v)[1:-1].mean(),both_win=int((delta>0).all(1).sum())))
                if metric=='PSNR': cases[ds].extend([hi,lo])
                if metric=='PSNR' and a=='D': cases[ds].append(names[np.argmin(abs(v-np.median(v)))])
        cases[ds]=list(dict.fromkeys(cases[ds]))
    write('summary',stats);write('paired',detail);write('audit',audit)
    (out/'cases.json').write_text(json.dumps(cases))
    return cases
if __name__=='__main__':
    cases=compare()
    from replay_analysis import run
    for ds,keys in cases.items(): run(ds,'D',keys)
