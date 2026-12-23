from compare_analysis import *
from PIL import Image,ImageDraw,ImageFont
from replay_analysis import weights
size=64
colors=['#ff865e','#25d7b1','#87aaff']
labels=['Boundary','Texture','Dark']
def rois(gt):
    g=cv2.cvtColor(gt,cv2.COLOR_BGR2GRAY).astype('float32')
    soft=cv2.GaussianBlur(g,(5,5),1)
    x=cv2.Sobel(soft,-1,1,0)
    y=cv2.Sobel(soft,-1,0,1)
    def avg(t):
        return cv2.boxFilter(t,-1,(size,size))[32:g.shape[0]-31:8,32:g.shape[1]-31:8]
    power=avg(x*x+y*y)
    align=np.hypot(avg(x*x-y*y),2*avg(x*y))/(power+1e-5)
    mean=avg(g)
    std=np.sqrt(np.maximum(0,avg(g*g)-mean**2))
    fields=[align*np.sqrt(power),avg(abs(g-soft))*(1-align)*avg((x*x+y*y>225).astype('float32')),-mean-3*std]
    picked=[]
    for field in fields:
        for i in np.argsort(-field.ravel()):
            y0,x0=np.unravel_index(i,field.shape)
            a,b=int(x0*8),int(y0*8)
            if all(max(abs(a-u),abs(b-v))>=size for u,v in picked):
                picked.append((a,b)); break
    return picked
def fig(ds,k,alpha,rows):
    gt=read(paths(ds,'A','GT')[k])
    ims=[read(paths(ds,'A','input')[k])]+[image(ds,m,k) for m in 'ABCDE']+[gt]
    coords=rois(gt)
    z=np.load(out/(ds+'D')/(k+'.npz'))
    s,e,w=[z[n] for n in ['mask','edge','weight']]
    assert np.allclose(w,s+alpha*(1-s)*e,atol=1e-7)
    maps=[s,e,w,w-s]
    h,t=gt.shape[:2]
    full=[cv2.resize(v,(t,h),interpolation=cv2.INTER_LINEAR) for v in maps]
    canvas=Image.new('RGB',(1680,1290),'#101c2b')
    draw=ImageDraw.Draw(canvas)
    def txt(a,b,v,n=23,c='#f3f6fc',bold=False):
        draw.text((a,b),v,font=ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',n),fill=c)
    def paste(im,a,b,width,height,nearest=False):
        canvas.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((width,height),0 if nearest else 2),(a,b))
    txt(30,20,sets[ds]+'    /    '+k,34,bold=True)
    txt(1010,30,f'D   |   alpha = {alpha:.7f}     /     feature grid {s.shape[1]} x {s.shape[0]}',22,'#91e2d6')
    width=min(308,int(t*282/h)); height=int(width*h/t)
    for j,(a,im,title) in enumerate(zip(range(30,1660,330),[gt]+maps,['Reference',"S'   /   SNR",'E   /   Sobel','W   /   fusion',"W - S'   /   added"])):
        txt(a,78,title,22,bold=True)
        factor=.11 if j==4 else 1
        def heat(v):
            return cv2.applyColorMap(np.clip(v*255/factor,0,255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
        if j:
            im=heat(im)
            paste(heat(np.linspace(0,factor,width)[None,:]),a,406,width,9)
            txt(a,418,'0',17);txt(a+width-40,418,str(factor),17)
        paste(im,a,113,width,height)
        for (u,v),c in zip(coords,colors):
            draw.rectangle([a+u*width/t,113+v*height/h,a+(u+size)*width/t,113+(v+size)*height/h],outline=c,width=2)
    for j,name in enumerate(['Input','A    Original','B    Fixed','C    Fine-tuned','D    Joint','E    Alpha only','Reference']):
        txt(30+j*234,453,name,23,bold=True)
    for i,((u,v),c,label) in enumerate(zip(coords,colors,labels)):
        y=491+i*259
        roi=np.s_[v:v+size,u:u+size]
        vals=[util.calculate_psnr(im[roi],gt[roi]) for im in ims[1:-1]]
        row=dict(dataset=sets[ds],image=k,region=label,x=u,y=v,size=size,alpha_D=alpha)
        lum=cv2.cvtColor(gt[roi],cv2.COLOR_BGR2GRAY)
        row.update(gt_mean=lum.mean(),gt_std=lum.std())
        if label=='Dark' and (lum.mean()>85 or lum.std()>10):
            label='Relative only'
            row['region']='Relative'
        row.update({n:float(q[roi].mean()) for n,q in zip(['S','edge','W','added'],full)})
        for j,im in enumerate(ims):
            a=30+234*j
            paste(im[roi],a,y,216,216,True)
            draw.rectangle((a,y,a+216,y+216),outline=c,width=2)
            caption=label if j==0 else f'({u}, {v})' if j==6 else f'{vals[j-1]:.4f} dB'
            txt(a,y+220,caption,21,c)
        row.update(zip('ABCDE',vals))
        for a,b in pairs: row[a+'-'+b]=row[a]-row[b]
        rows.append(row)
    canvas.save(out/(ds+'_'+k))
if __name__=='__main__':
    rows=[];alphas=[]
    for ds,keys in json.loads((out/'cases.json').read_text()).items():
        d,e=[float(weights(ds,m)['alpha_logit'].sigmoid().item()) for m in 'DE']
        alphas.append(dict(dataset=sets[ds],D=d,E=e))
        for k in keys: fig(ds,k,d,rows)
    write('regions',rows);write('alpha',alphas)
