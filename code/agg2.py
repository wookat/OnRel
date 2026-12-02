import json,glob,os
import numpy as np
from scipy.stats import wilcoxon
root=os.path.expanduser('.'); os.chdir(root)
MKS=['BE','DE','FR','NP','PJM']; BB=['linear','mlp','tide']; SCS=['real_0.5','real_1.0','real_2.0']

def load(d):
    out={}
    for f in glob.glob(d+'/*.json'):
        x=json.load(open(f)); out[(x['market'],x['backbone'],x['seed'])]=x['grid']
    return out
ogd=load('results_ogd_replay'); onenet=load('results_onenet_replay'); r15=load('results15_replay')

def cell(d,mk,bb,sc,key):
    return float(np.mean([d[(mk,bb,s)][sc][key]/d[(mk,bb,s)][sc]['endo'] for s in range(3)]))

def cluster_ci(dif,dmk,B=10000):
    rng=np.random.RandomState(17); mk={k:[] for k in MKS}
    for v,k in zip(dif,dmk): mk[k].append(v)
    means=[]
    for _ in range(B):
        ks=rng.choice(MKS,len(MKS),replace=True)
        means.append(np.mean(np.concatenate([mk[k] for k in ks])))
    return np.percentile(means,[2.5,97.5])

with open('AGG_C2_REPLAY_STATS.txt','w') as o:
    o.write('C2a REAL-REPLAY scalar aggregators vs OnRel-S (r1)\n')
    o.write('Cells: seed-averaged (seeds 0-2) MSE ratio to the endogenous reference.\n')
    o.write('Blocks: market x backbone x scale; n=45 pooled, n=15 per backbone.\n')
    o.write('r1 reference: same-file r1 for OGD/BOA; results_ogd_replay r1 for OneNet-EGD (no r1 in its files).\n\n')
    for label,d,key,rd in [('Projected-OGD',ogd,'ogd',ogd),('OGD-decay',ogd,'ogd_d',ogd),('OneNet-EGD',onenet,'onenet',ogd),('BOA',r15,'boa',r15),('Fixed-Share',r15,'fs',r15),('FTL',r15,'ftl',r15),('MLpoly',r15,'mlpoly',r15),('OnRel-S(r15)',r15,'r1',r15),('OnRel-S(ogd-file)',ogd,'r1',ogd)]:
        cells=[(cell(d,mk,bb,sc,key),mk,bb,sc) for mk in MKS for bb in BB for sc in SCS]
        o.write(f'{label}:\n')
        for bb in BB:
            a=[c for c in cells if c[2]==bb]; w=max(a)
            o.write(f'  {bb}: worst={w[0]:.4f} ({w[1]},{w[3]}), mean={np.mean([z[0] for z in a]):.4f}\n')
        w=max(cells)
        o.write(f'  pooled: worst={w[0]:.4f} ({w[1]},{w[2]},{w[3]}), mean={np.mean([z[0] for z in cells]):.4f}, median={np.median([z[0] for z in cells]):.4f}, cells>1: {sum(1 for z in cells if z[0]>1)}/45\n')
        if key!='r1':
            dif=np.array([c[0]-cell(rd,c[1],c[2],c[3],'r1') for c in cells]); dmk=[c[1] for c in cells]
            try: W,p=wilcoxon(dif,alternative='greater')
            except Exception as e: W,p=float('nan'),float('nan')
            ci=cluster_ci(dif,dmk)
            o.write(f'  minus OnRel-S: mean={dif.mean():.4f}, median={np.median(dif):.4f}, positive={int(np.sum(dif>0))}/{len(dif)}, Wilcoxon(greater) p={p:.3g}, cluster-market bootstrap 95% CI=[{ci[0]:.4f},{ci[1]:.4f}]\n')
        o.write('\n')
print(open('AGG_C2_REPLAY_STATS.txt').read())

many={}; scal={}
for f in glob.glob('rebut2_jobs/results18_manycov/*.json'): many[int(f.split('_s')[-1].split('.')[0])]=json.load(open(f))
for f in glob.glob('rebut2_jobs/results18_scalars/*.json'): scal[int(f.split('_s')[-1].split('.')[0])]=json.load(open(f))
subset=['noise_sub25_1.0','noise_sub50_1.0','stale_sub25_1.0','stale_sub50_1.0','lag_sub25_24','lag_sub50_24']
allc=list(next(iter(many.values())).keys()); std=[c for c in allc if c not in subset and c!='none_0.0']
methods=[('EWA-only','ewa',scal),('Projected-OGD','ogd',scal),('BOA','boa',scal),('endo(scal-file)','endo',scal),('exodrop(scal-file)','exodrop',scal),('OnRel-S','r1',many),('subset-mask','r5',many),('per-horizon','r3',many),('OnRel-G','r2v2',many),('endo','endo',many),('exodrop','exodrop',many)]
def rat(d,s,c,k):
    return d[s][c][k]/d[s][c]['endo']
with open('AGG_C2_K20_SCALARS.txt','w') as o:
    o.write('C2b K=20 WEATHER (all 20 covariate channels, MLP, seeds 0-2)\n')
    o.write('NOTE: scalar controls (ewa/ogd/boa) from results18_scalars use a faster\n')
    o.write('eval (stride-4 windows) than results18_manycov; ratios to the SAME-FILE\n')
    o.write('endo, so within-file comparisons are exact and cross-file comparisons approximate.\n\n')
    for label,k,d in methods:
        try:
            stdcells=[(float(np.mean([rat(d,s,c,k) for s in range(3)])),c) for c in std if k in d[0][std[0]]]
            subcells=[(float(np.mean([rat(d,s,c,k) for s in range(3)])),c) for c in subset]
            ws=max(float(rat(d,s,c,k)) for s in range(3) for c in std+subset)
        except KeyError: continue
        o.write(f'{label} ({k}): std grid worst={max(stdcells)[0]:.4f} ({max(stdcells)[1]}), mean={np.mean([z[0] for z in stdcells]):.4f}; subset cells worst={max(subcells)[0]:.4f} ({max(subcells)[1]}), mean={np.mean([z[0] for z in subcells]):.4f}; worst single seed={ws:.4f}\n')
    o.write('\nPer-subset-cell seed-averaged ratios (scalar controls vs OnRel-S mask):\n')
    gaps=[]
    for c in subset:
        row=f'  {c}: '
        for lbl,k,d in [('ewa','ewa',scal),('ogd','ogd',scal),('boa','boa',scal),('OnRel-S','r1',many),('subset-mask','r5',many)]:
            row+=f'{lbl}={np.mean([rat(d,s,c,k) for s in range(3)]):.4f} '
        g=min(np.mean([rat(scal,s,c,k) for s in range(3)]) for k in ['ewa','ogd','boa'])-np.mean([rat(many,s,c,'r1') for s in range(3)])
        gaps.append(g); row+=f'best-scalar minus OnRel-S gap={g:+.4f}'
        o.write(row+'\n')
    o.write(f'\nMean gap over subset cells (best scalar - OnRel-S): {np.mean(gaps):+.4f}\n')
print(open('AGG_C2_K20_SCALARS.txt').read())
