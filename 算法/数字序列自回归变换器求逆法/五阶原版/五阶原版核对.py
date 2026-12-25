"""Original LAWT inference. Original files kept unmodified. See LICENSE, README.md.
Load only params, encoder and decoder from the author's best-valid_numeric_beam_acc.pth.
No training, optimizer or training log needed.
"""
from pathlib import Path
import argparse,time,csv,sys
import numpy as np
import torch
from src.envs.numeric import NumericEnvironment
from src.dataset import EnvDataset
from src.model import TransformerModel
root=Path(__file__).resolve().parent
dev=sys.argv[1] if len(sys.argv)>1 else 'cuda'
torch.set_num_threads(4)
torch.set_grad_enabled(False)
d=torch.load(root/'原始求逆参数.pt',map_location='cpu',weights_only=True)
p=argparse.Namespace(**d['params'])
assert p.min_dimension==p.max_dimension==5 and p.operation=='invert_matrix' and p.eval_norm=='d1'
env=NumericEnvironment(p)
def load(key):
    mod=TransformerModel(p,env.id2word,is_encoder=(key=='encoder'),with_output=(key=='decoder'))
    mod.load_state_dict(d[key],strict=True)
    return mod.to(dev).eval()
encoder,decoder=load('encoder'),load('decoder')
def predict(a):
    src=env.input_encoder.encode(a)
    seq=torch.LongTensor([env.word2id[w] for w in src])
    x,l=EnvDataset.batch_sequences(None,[seq],env.pad_index,env.eos_index)
    x,l=x.to(dev),l.to(dev)
    h=encoder('fwd',x=x,lengths=l,causal=False)
    g,_=decoder.generate(h.transpose(0,1),l,max_len=p.max_output_len+2)
    hyp=[env.id2word[i] for i in g[1:,0].tolist()]
    try:
        y=env.output_encoder.decode(hyp)
    except (IndexError,ValueError,OverflowError):
        y=None
    return src,hyp,y
def draw(rng):
    while True:
        result=env.generator.generate(rng,env.gaussian_coeffs,env.output_encoder.limit,None)
        if result is not None:return result
sync=torch.cuda.synchronize if dev=='cuda' else lambda:None
print('device',dev,'shape',p.max_dimension,'layer count',p.n_enc_layers,p.n_dec_layers,'encodings',p.input_encoding,p.output_encoding)
predict(draw(np.random.RandomState(17))[0])
rng=np.random.RandomState(20261224)
rows=[]
for i in range(100):
    a,gi=draw(rng)
    sync();tic=time.perf_counter()
    src,tokens,y=predict(a)
    sync();tm=(time.perf_counter()-tic)*1000.
    if y is None or y.shape!=(5,5) or not np.isfinite(y).all():
        print('invalid',i+1,len(tokens),tokens[:2])
        rows.append([i+1,tm,np.nan,np.nan,np.nan,np.nan,0])
        continue
    # The original metric uses the decoded input. New metrics use original unrounded input.
    dec=env.input_encoder.decode(src)
    d1=env.check_prediction(src,env.output_encoder.encode(gi),tokens)[0]
    assert abs(d1-abs(dec@y-np.eye(5)).sum()/5)<1e-9
    norm=np.linalg.norm
    err=[norm(y-gi)/norm(gi),norm(a@y-np.eye(5))/np.sqrt(5),norm(y@a-np.eye(5))/np.sqrt(5)]
    rows.append([i+1,tm,d1,*err,int(max(err)<=.01)])
    if i in (0,24,49,74,99):print(rows[-1],flush=True)
    if 'quick' in sys.argv:sys.exit()
with (root/'五阶重复核对.csv').open('w',encoding='utf-8-sig',newline='') as f:
    o=csv.writer(f)
    o.writerow(['样本序号','时间毫秒','原版乘积误差','相对误差','左残差','右残差','通过'])
    o.writerows(rows)
print('n',len(rows),'invalid',np.isnan(np.array(rows)[:,2]).sum(),'means of finite values',np.nanmean(rows,axis=0),[(x,(np.array(rows)[:,2]<x).sum()) for x in (.05,.01,.005)])
