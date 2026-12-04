import json, random, re, os, glob
from collections import defaultdict
R='/path/to/mmr1'; O=R+'/outputs/vlm_pairs_3b'
def load(n): return [json.loads(l) for l in open(f'{O}/{n}/predictions.jsonl')]
names=['untrained','untrained_i_see_prompt','answer_only_step10','answer_only_step20','answer_only_step60','grounding_step10','grounding_step20','grounding_step60','grounding_step10_plain_prompt','grounding_step20_plain_prompt','grounding_step60_plain_prompt']
P={}
for n in names:
    rows=load(n); bp=defaultdict(dict)
    for r in rows: bp[r['pair_id']][r['role']]=r
    P[n]=bp
    s=json.load(open(f'{O}/{n}/summary.json'))
    both=[int(bool(p['orig']['correct']) and bool(p['cf']['correct'])) for p in bp.values()]
    img=[int(bool(r['correct'])) for r in rows]
    rng=random.Random(0); ids=list(bp); bs=[]
    for _ in range(2000):
        smp=[rng.choice(ids) for _ in ids]
        bs.append(sum(int(bool(bp[i]['orig']['correct']) and bool(bp[i]['cf']['correct'])) for i in smp)/len(smp))
    bs.sort()
    tok=sum(r['output_tokens'] for r in rows)/len(rows)
    print(n,'pair %.1f [%.1f,%.1f]'%(100*sum(both)/len(both),100*bs[50],100*bs[1949]),'img %.1f'%(100*sum(img)/len(img)),'orig %.1f cf %.1f'%(100*s['orig']['accuracy'],100*s['cf']['accuracy']),
      'foil %.1f/%.1f'%(100*s['orig']['foil_rate'],100*s['cf']['foil_rate']),'see %.3f/%.3f exact %.3f'%(s['orig']['see_f1'],s['cf']['see_f1'],s['orig']['see_exact']),
      'fmt %.3f isee %.3f'%(s['orig']['think_boxed_format'],s['orig']['i_see_format']),'trunc',s['orig']['truncated']+s['cf']['truncated'],'same %.3f'%s['same_answer_both_pictures'],'tok %.0f'%tok,
      'both/origonly/cfonly',s['pair_correct'],s['orig_only'],s['cf_only'])
def pb(a,b):
    A,B=P[a],P[b]; ids=list(A); rng=random.Random(0)
    f=lambda X,i:int(bool(X[i]['orig']['correct']) and bool(X[i]['cf']['correct']))
    d=[f(A,i)-f(B,i) for i in ids]
    bs=sorted(sum(rng.choice(d) for _ in d)/len(d) for _ in range(5000))
    n10=sum(x==1 for x in d); n01=sum(x==-1 for x in d)
    print(a,'-',b,'diff %.1f [%.1f,%.1f] a_only %d b_only %d'%(100*sum(d)/len(d),100*bs[125],100*bs[4874],n10,n01))
pb('grounding_step60','answer_only_step60'); pb('grounding_step20','answer_only_step20'); pb('grounding_step10','answer_only_step10')
pb('answer_only_step60','untrained'); pb('grounding_step60','untrained_i_see_prompt'); pb('grounding_step60','grounding_step60_plain_prompt'); pb('untrained_i_see_prompt','untrained')
print('--- per family both (base, ao60, gr60), n pairs')
fam=defaultdict(lambda: defaultdict(list))
for n in ['untrained','answer_only_step60','grounding_step60']:
    for p in P[n].values():
        fam[p['orig']['family']][n].append(int(bool(p['orig']['correct']) and bool(p['cf']['correct'])))
for f in sorted(fam): print(f, len(fam[f]['untrained']), *[sum(fam[f][n]) for n in ['untrained','answer_only_step60','grounding_step60']])
print('--- see vs correctness, grounding step60')
rows=load('grounding_step60')
for lo,hi in [(0,0.01),(0.01,0.5),(0.5,0.999),(0.999,1.01)]:
    rr=[r for r in rows if lo<=r['see']<hi]; print(lo,hi,len(rr),'acc %.3f'%(sum(bool(r['correct']) for r in rr)/max(1,len(rr))))
print('--- outside')
for m in ['untrained','answer_only_step60','grounding_step60']:
    out=[]
    for b in ['mathvision','mathverse','mathvista']:
        rr=[json.loads(l) for l in open(f'{R}/outside_bench/{m}/{b}_judged.jsonl')]
        out.append('%s %d/%d boxed %d'%(b,sum(r['judge']=='Yes' for r in rr),len(rr),sum('\\boxed{' in r['output'] for r in rr)))
    print(m,*out)
print('--- geo3k'); print(open(R+'/outside_bench/geo3k/summary.json').read())
print('--- train logs')
def g(d,k):
    for kk,v in d.items():
        if isinstance(v,dict):
            r=g(v,k)
            if r is not None: return r
        elif kk==k: return v
for c in ['miata_full_b512','answer_only_retrain_step20']:
    L=[json.loads(l) for l in open(f'{R}/checkpoints/{c}/experiment_log.jsonl')]
    print(c,len(L)); print(json.dumps(L[-1])[:1500])
    for d in L:
        if d.get('step') in (1,5,10,20,30,40,50,60): print(d.get('step'),{k:round(g(d,k),3) for k in ['overall','accuracy','format','see','pair','foil','twin_missing'] if g(d,k) is not None})
