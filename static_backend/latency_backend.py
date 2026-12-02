"""Paired native-grid RoboTwin inference with full-vocabulary heads and original CFG batching."""
from __future__ import annotations

import torch

def diagonal_plan(height,width,diag):
    from xr_u0_flashar.vllm.diagonal import diagonal_list
    positions=diagonal_list(diag,height,width)
    previous=diagonal_list(diag-1,height,width) if diag else []
    lookup={p:i for i,p in enumerate(previous)}
    groups={'horizontal':([],[]),'vertical':([],[]),'both':([],[],[])}
    for target,flat in enumerate(positions):
        row,col=divmod(flat,width)
        if row and col:
            groups['both'][0].append(target)
            groups['both'][1].append(lookup[flat-1])
            groups['both'][2].append(lookup[flat-width])
        elif col:
            groups['horizontal'][0].append(target)
            groups['horizontal'][1].append(lookup[flat-1])
        elif row:
            groups['vertical'][0].append(target)
            groups['vertical'][1].append(lookup[flat-width])
    return {'diag':diag,'count':len(positions),'groups':groups}


def fuse_visual_logits(model,vocab,plan,hhidden,vhidden,hlogits=None,vlogits=None):
    hlogits=model.horizontal_head(hhidden) if hlogits is None else hlogits
    vlogits=model.vertical_head(vhidden) if vlogits is None else vlogits
    if plan['diag']==0:
        gate=model.hv_gate_from_corner(hhidden,hlogits.dtype)
        return gate*hlogits+(1.0-gate)*vlogits
    logits=torch.empty((hhidden.shape[0],plan['count'],vocab),
                       device=hhidden.device,dtype=hlogits.dtype)
    for name,indices in plan['gpu_groups'].items():
        target,left=indices[:2]
        if name=='horizontal':logits[:,target,:]=hlogits[:,left,:]
        elif name=='vertical':logits[:,target,:]=vlogits[:,left,:]
        else:
            up=indices[2]
            gate=model.hv_gate_from_pair(hhidden[:,left,:],vhidden[:,up,:],hlogits.dtype)
            logits[:,target,:]=gate*hlogits[:,left,:]+(1.0-gate)*vlogits[:,up,:]
    return logits


def install_pair(llm, *, head_graphs=True):
    """Cache prompt IDs and graph full-vocabulary heads without changing CFG batching."""
    from native_runtime_hooks import rewrite
    from xr_u0_flashar.vllm import runtime
    rewrite(runtime,'generate_diagonal_batch',[
        ('prompt_ids = self.tokenizer.encode(prompts[i], add_special_tokens=False)',
         'prompt_ids = prompts[i] if isinstance(prompts[i], list) else self.tokenizer.encode(prompts[i], add_special_tokens=False)',1),
        ('uncond_ids = self.tokenizer.encode(uncond_prompts[i], add_special_tokens=False)',
         'uncond_ids = uncond_prompts[i] if isinstance(uncond_prompts[i], list) else self.tokenizer.encode(uncond_prompts[i], add_special_tokens=False)',1),
    ],method=True)
    if not head_graphs:
        return None
    model=llm._wrapper.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
    experiment=PairHeadGraphs(model)
    model.compute_step_logits_from_prev=experiment.compute
    rewrite(runtime,'_step_all_parents_packed',[
        ('cond_h_logits_p = ext.horizontal_head(cond_h_packed)   # (2, K, V)','cond_h_logits_p = None',1),
        ('cond_v_logits_p = ext.vertical_head(cond_v_packed)','cond_v_logits_p = None',1),
        ('prev_h_logits_p = ext.horizontal_head(prev_h_packed)   # (2, sum_N, V)','prev_h_logits_p = None',1),
        ('prev_v_logits_p = ext.vertical_head(prev_v_packed)','prev_v_logits_p = None',1),
        ('cond_h_pre = cond_h_logits_p[:, k:k + 1, :]','cond_h_pre = None',1),
        ('cond_v_pre = cond_v_logits_p[:, k:k + 1, :]','cond_v_pre = None',1),
        ('h_prev_pre = prev_h_logits_p[:, offset:offset + n, :]','h_prev_pre = None',1),
        ('v_prev_pre = prev_v_logits_p[:, offset:offset + n, :]','v_prev_pre = None',1),
        ('st["next_pre_append_tokens"] = sampled.tolist()',
         'tokens = sampled.tolist()\n        st["next_pre_append_tokens"] = tokens',1),
        ('record_sample_summary(st, p["parent_id"], next_diag_idx, sampled)',
         'record_sample_summary(st, p["parent_id"], next_diag_idx, tokens)',1),
        ('"tokens": sampled.tolist(),','"tokens": tokens,',1),
    ])
    def sample_pair(step_logits,state,dump_ctx=None):
        if state['cfg_scale']!=1 or state['temperature']!=0 or step_logits.shape[0]!=2:
            raise ValueError('Paired native optimization requires two greedy CFG1 branches')
        if dump_ctx is not None:
            raise ValueError('Head graphs do not support logits dumping')
        if step_logits is not experiment.last_logits:
            raise RuntimeError('Stale paired head graph output')
        return experiment.last_sample
    runtime.sample_diagonal_logits=sample_pair
    return experiment


class PairHeadGraphs:
    """Original BF16 weights and batch-two GEMMs; native static fusion and argmax."""
    def __init__(self,model):
        from xr_u0_flashar.vllm import runtime
        self.model=model;self.offset=int(model.config.visual_token_offset)
        self.vocab=int(model.config.vocab_size)
        self.graphs={};self.captures=0;self.replays=0;self.plans={}
        device=model.horizontal_head.weight.device
        for diag in range(74):
            plan=diagonal_plan(15,60,diag)
            plan['gpu_groups']={name:tuple(torch.tensor(a,device=device,dtype=torch.long) for a in arrays)
                                for name,arrays in plan['groups'].items() if arrays[0]}
            self.plans[id(runtime.diagonal_tensor(diag,15,60,device))]=plan

    def compute(self,**kwargs):
        if (kwargs['height'],kwargs['width'])!=(15,60):
            raise ValueError('Paired head graphs require native 15x60')
        plan=self.plans[id(kwargs['step_positions'])]
        h=kwargs['prev_h_hidden'] if plan['diag'] else kwargs['cond_horizontal_hidden']
        v=kwargs['prev_v_hidden'] if plan['diag'] else kwargs['cond_vertical_hidden']
        if h.shape[0]!=2:
            raise ValueError('Paired head graphs require original batch-two shape')
        key=plan['diag']
        if key not in self.graphs:
            hbuf=torch.empty_like(h);vbuf=torch.empty_like(v)
            hbuf.copy_(h);vbuf.copy_(v)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            def operation():
                logits=fuse_visual_logits(self.model,self.vocab,plan,hbuf,vbuf)
                logits[:,:, :self.offset]=-float('inf')
                return logits,logits[0].argmax(dim=-1)
            with torch.cuda.stream(stream):
                for _ in range(2):operation()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):logits,sample=operation()
            self.graphs[key]=(graph,hbuf,vbuf,logits,sample);self.captures+=1
        graph,hbuf,vbuf,logits,sample=self.graphs[key]
        hbuf.copy_(h);vbuf.copy_(v);graph.replay();self.replays+=1
        self.last_logits=logits;self.last_sample=sample
        return logits

    def statistics(self):
        return {'active_cfg_branches':2,'full_vocabulary':self.vocab,
                'head_graph_captures':self.captures,'head_graph_replays':self.replays}
