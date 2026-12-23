from finish_analysis import *
from models.Video_base_model4_m import VideoBaseModel
from models.networks import define_G
from data import create_dataset
from types import SimpleNamespace
import torch
def config(ds,m):
    return yaml.safe_load(Path(f'options/test/{ds}_{m}.yml').read_text(encoding='utf8'))
def weights(ds,m):
    p=config(ds,m)['path']['pretrain_model_G']
    if ds=='LOLv2_synthetic' and m=='E':
        p=p.replace('_ft/','_ft_archived_261128-225422/')
    return torch.load(p,map_location='cpu',weights_only=True)
def run(ds,m,keys=None):
    opt=config(ds,m)
    data=create_dataset(dict(opt['datasets']['test'],phase='test',data_type='img'))
    opt['network_G'].setdefault('center',None)
    net=define_G(opt)
    net.load_state_dict(weights(ds,m))
    obj=SimpleNamespace(netG=net.cuda())
    dest=out/(ds+m)
    dest.mkdir(exist_ok=True)
    gt=paths(ds,'A','GT')
    inp=paths(ds,'A','input')
    captured={}
    def trace(frame,event,arg):
        if event=='return' and frame.f_code is net.forward.__code__:
            for n in ['mask','edge','weight']:
                captured[n]=frame.f_locals[n].detach().cpu().numpy().squeeze()
    scores={}
    for i in range(len(data)):
        k=data.data_info['folder'][i]
        if keys and k not in keys: continue
        row=data[i]
        obj.var_L=row['LQs'][None].cuda()
        obj.nf=row['nf'][None].cuda()
        assert np.array_equal(util.tensor2img(row['GT']),read(gt[k]))
        assert np.array_equal(util.tensor2img(row['LQs']),read(inp[k]))
        if keys: sys.setprofile(trace)
        try:
            (VideoBaseModel.test5 if 'synthetic' in ds else VideoBaseModel.test4)(obj)
        finally: sys.setprofile(None)
        im=util.tensor2img(obj.fake_H[0].cpu())
        if keys:
            assert np.array_equal(im,read(paths(ds,m)[k])),k
            np.savez_compressed(dest/(k+'.npz'),**captured)
        else:
            assert cv2.imwrite(str(dest/k),im)
            scores[k]=metrics(im,read(gt[k]))
            if i==0: print(k,scores[k],logged(ds,m)[0][k],flush=True)
    if not keys:
        check(ds,m,scores)
        (out/(ds+m+'_replay.json')).write_text(json.dumps(scores))
if __name__=='__main__':
    for m in sys.argv[1:]: run('LOLv2_synthetic',m)
