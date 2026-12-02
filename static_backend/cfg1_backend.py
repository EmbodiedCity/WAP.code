"""Process-local conditional-only FlashAR adapter for batch-one greedy CFG=1.

Derive the few pair-specific hooks from the checkpoint-bound runtime. Frozen
source and installed vLLM remain unchanged; a binding change fails explicitly.
"""
from __future__ import annotations

from types import SimpleNamespace
import inspect
import textwrap
import types

import torch
import torch.nn.functional as F

from native_runtime_hooks import rewrite
from latency_backend import diagonal_plan, fuse_visual_logits

from vllm.v1.core.sched.batch_scheduler import Scheduler as PairScheduler
from vllm.v1.core.sched.scheduler import Scheduler as StandardScheduler


class SingleCFG1Scheduler(PairScheduler):
    """Keep diagonal scheduling but update one request through vLLM's standard path."""
    update_from_output=StandardScheduler.update_from_output
    _update_request_with_output=StandardScheduler._update_request_with_output


def install_single_branch():
    import xr_u0_flashar.vllm.runtime as r
    if not r._PACKED_LOGITS:raise ValueError('Single CFG=1 requires the bound packed-logits path')
    from vllm.inputs.preprocess import InputPreprocessor
    from vllm.inputs.data import token_inputs
    def conditional_tokens(self,parsed_content,tokenization_kwargs=None,*,mm_uuids=None):
        if set(parsed_content)!={'prompt_token_ids'} or mm_uuids is not None:
            raise ValueError('Single CFG=1 expects a plain, pretokenized conditional prompt')
        ids=self._truncate_inputs(parsed_content['prompt_token_ids'],tokenization_kwargs)
        return token_inputs(prompt_token_ids=ids)
    InputPreprocessor._process_tokens=conditional_tokens

    rewrite(r,'_capture_prefill_anchors',[
        ('if "cond" not in pending or "uncond" not in pending:', 'if "cond" not in pending:',1),
        ('uncond_aux_last = pending["uncond"]["aux"]','uncond_aux_last = None',1),
        ('uncond_final_last = pending["uncond"]["final"]','uncond_final_last = None',1),
        ('v_anchor = torch.stack([cond_aux_last, uncond_aux_last], dim=0)','v_anchor = cond_aux_last.unsqueeze(0)',1),
        ('h_anchor = torch.stack([cond_final_last, uncond_final_last], dim=0)','h_anchor = cond_final_last.unsqueeze(0)',1),
    ])
    rewrite(r,'_run_vertical_in_context',[
        ('if "cond" not in roles or "uncond" not in roles:', 'if "cond" not in roles:',1),
        ('        if roles["uncond"].shape[0] != N:\n            continue\n','',1),
        ('[roles["cond"], roles["uncond"]], dim=0)','[roles["cond"]], dim=0)',1),
    ])
    rewrite(r,'_step_all_parents_packed',[
        ('if "cond" not in slots or "uncond" not in slots:', 'if "cond" not in slots:',1),
        ('uncond_lo, uncond_hi = slots["uncond"]','uncond_lo, uncond_hi = slots["cond"]',1),
        ('uncond_final = last_final_full[uncond_lo:uncond_hi].unsqueeze(0)','uncond_final = None',1),
        ('cur_h_hidden = torch.cat([cond_final, uncond_final], dim=0)','cur_h_hidden = cond_final',1),
    ])
    rewrite(r,'worker_install_diagonal_decode',[
        ('for prefix in ("0_cfg_", "1_cfg_"):','for prefix in ("0_cfg_",):',1),
    ])
    rewrite(r,'worker_publish_initial_vertical_meta',[
        ('for prefix in ("0_cfg_", "1_cfg_"):','for prefix in ("0_cfg_",):',1),
    ])
    rewrite(r,'generate_diagonal_batch',[
        ('N = len(prompts)',
         'N = len(prompts)\n    if N != 1 or cfg_scale != 1 or temperature != 0 or top_k != 0:\n'
         '        raise ValueError("Single CFG=1 supports batch=1, greedy, top_k=0 only")',1),
        ('uncond_ids = self.tokenizer.encode(uncond_prompts[i], add_special_tokens=False)','uncond_ids = []',1),
        ('request_id=parent_id,','request_id=f"0_cfg_{parent_id}",',1),
        ('"uncond_prompt_token_ids": uncond_ids,','',1),
        ('scheduler, f"1_cfg_{parent_id}")','scheduler, f"0_cfg_{parent_id}")',1),
        ('uncond_req.append_output_token_ids(ids_int)','pass  # Only the conditional request receives tokens.',1),
        ('child_ids = [f"0_cfg_{parent_id}", f"1_cfg_{parent_id}"]','child_ids = [f"0_cfg_{parent_id}"]',2),
    ],method=True)

    def sample_conditional(step_logits,state,dump_ctx=None):
        if state['cfg_scale']!=1 or state['temperature']!=0 or step_logits.shape[0]!=1:
            raise ValueError('Expected one greedy conditional logits branch')
        logits=step_logits[0]
        logits[:,:state['visual_token_offset']]=-float('inf')
        return logits.argmax(dim=-1)
    r.sample_diagonal_logits=sample_conditional


LEVELS=('baseline','cache','heads','static','graph')


class VisualHead(torch.nn.Module):
    def __init__(self,full_weight,offset):
        super().__init__()
        self.register_buffer('weight',full_weight[offset:].detach())

    def forward(self,hidden):
        return F.linear(hidden,self.weight)


def build_dynamic_compute(original_compute):
    source=textwrap.dedent(inspect.getsource(original_compute))
    if source.count('self.config.vocab_size')!=1:
        raise ValueError('Bound visual-logit allocation changed')
    source=source.replace('self.config.vocab_size','self._visual_vocab_size')
    start=source.index('    cond_h_logits = (')
    end=source.index('    step_logits = torch.empty(',start)
    source=source[:start]+'''    if prev_h_hidden is None:
        cond_h_logits = self.horizontal_head(cond_horizontal_hidden)
        cond_v_logits = self.vertical_head(cond_vertical_hidden)
    else:
        cond_h_logits = h_prev_logits_pre
        cond_v_logits = v_prev_logits_pre

'''+source[end:]
    namespace=original_compute.__globals__.copy()
    exec(compile(source,'<visual-head-fusion>','exec'),namespace)
    return namespace['compute_step_logits_from_prev']


class HeadExperiment:
    def __init__(self,model,level):
        from xr_u0_flashar.vllm.model import UNISFlashARForCausalLM
        from xr_u0_flashar.vllm import runtime
        self.model=model;self.level=level
        self.offset=int(model.config.visual_token_offset)
        self.vocab=int(model.config.vocab_size)-self.offset
        self.original_compute=UNISFlashARForCausalLM.compute_step_logits_from_prev
        self.original_heads=(model.horizontal_head,model.vertical_head)
        self.reference=SimpleNamespace(config=model.config,
            horizontal_head=self.original_heads[0],vertical_head=self.original_heads[1],
            hv_gate_from_pair=model.hv_gate_from_pair,hv_gate_from_corner=model.hv_gate_from_corner)
        model.horizontal_head=VisualHead(self.original_heads[0].weight,self.offset)
        model.vertical_head=VisualHead(self.original_heads[1].weight,self.offset)
        model._visual_vocab_size=self.vocab
        self.plans={};self.graphs={};self.captures=0;self.replays=0
        self.audit_enabled=False;self.audit=[];self.last_logits=None;self.last_sample=None
        device=model.horizontal_head.weight.device
        for diag in range(74):
            plan=diagonal_plan(15,60,diag)
            plan['gpu_groups']={name:tuple(torch.tensor(a,device=device,dtype=torch.long) for a in arrays)
                                for name,arrays in plan['groups'].items() if arrays[0]}
            self.plans[id(runtime.diagonal_tensor(diag,15,60,device))]=plan

    def fuse(self,plan,hhidden,vhidden,hlogits=None,vlogits=None):
        return fuse_visual_logits(self.model,self.vocab,plan,hhidden,vhidden,hlogits,vlogits)

    def graph(self,plan,hhidden,vhidden):
        key=plan['diag']
        if key not in self.graphs:
            hbuf=torch.empty_like(hhidden);vbuf=torch.empty_like(vhidden)
            hbuf.copy_(hhidden);vbuf.copy_(vhidden)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            def operation():
                logits=self.fuse(plan,hbuf,vbuf)
                return logits,logits[0].argmax(dim=-1)+self.offset
            with torch.cuda.stream(stream):
                for _ in range(2):operation()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):logits,sample=operation()
            self.graphs[key]=(graph,hbuf,vbuf,logits,sample)
            self.captures+=1
        graph,hbuf,vbuf,logits,sample=self.graphs[key]
        hbuf.copy_(hhidden);vbuf.copy_(vhidden);graph.replay();self.replays+=1
        self.last_logits=logits;self.last_sample=sample
        return logits

    def compute(self,**kwargs):
        from xr_u0_flashar.vllm import runtime
        if (kwargs['height'],kwargs['width'])!=(15,60):raise ValueError('Native 15x60 only')
        plan=self.plans[id(kwargs['step_positions'])]
        h=kwargs['prev_h_hidden'] if plan['diag'] else kwargs['cond_horizontal_hidden']
        v=kwargs['prev_v_hidden'] if plan['diag'] else kwargs['cond_vertical_hidden']
        if self.level=='heads':
            logits=self.model._latency_dynamic_compute(**kwargs)
        elif self.level=='static':
            logits=self.fuse(plan,h,v,kwargs.get('h_prev_logits_pre'),kwargs.get('v_prev_logits_pre'))
        else:
            with runtime._nvtx('head_fusion_argmax_graph'):
                logits=self.graph(plan,h,v)
        if self.audit_enabled and plan['diag'] in (0,1,14,30,59,73):
            original={k:v for k,v in kwargs.items() if not k.endswith('_pre')}
            reference=self.original_compute(self.reference,**original)[...,self.offset:]
            difference=(reference.float()-logits.float()).abs()
            top=reference.topk(2,dim=-1).values.float()
            self.audit.append({'diagonal':plan['diag'],'positions':plan['count'],
                'max_abs_logit_error':float(difference.max().item()),
                'mean_abs_logit_error':float(difference.mean().item()),
                'changed_top1':int((reference.argmax(-1)!=logits.argmax(-1)).sum().item()),
                'minimum_reference_top1_margin':float((top[...,0]-top[...,1]).min().item())})
        return logits

    def statistics(self):
        return {'level':self.level,'visual_vocab':self.vocab,'token_offset':self.offset,
                'head_graph_captures':self.captures,'head_graph_replays':self.replays,
                'head_graphs':len(self.graphs)}


def install(llm,level):
    """Called after loading; all replacements are confined to this process."""
    if level not in LEVELS:raise ValueError(level)
    if level=='baseline':return None
    from xr_u0_flashar.vllm import runtime
    rewrite(runtime,'generate_diagonal_batch',[
        ('prompt_ids = self.tokenizer.encode(prompts[i], add_special_tokens=False)',
         'prompt_ids = prompts[i] if isinstance(prompts[i], list) else self.tokenizer.encode(prompts[i], add_special_tokens=False)',1),
    ],method=True)
    if level=='cache':return None
    model=llm._wrapper.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
    experiment=HeadExperiment(model,level)
    # Keep the original GPU-mask fusion for the heads-only comparison.
    from xr_u0_flashar.vllm.model import UNISFlashARForCausalLM
    model._latency_dynamic_compute=types.MethodType(
        build_dynamic_compute(UNISFlashARForCausalLM.compute_step_logits_from_prev),model)
    model.compute_step_logits_from_prev=experiment.compute
    model._latency_experiment=experiment
    replacements=[
        ('cond_h_logits_p = ext.horizontal_head(cond_h_packed)   # (2, K, V)', 'cond_h_logits_p = None',1),
        ('cond_v_logits_p = ext.vertical_head(cond_v_packed)','cond_v_logits_p = None',1),
        ('cond_h_pre = cond_h_logits_p[:, k:k + 1, :]','cond_h_pre = None',1),
        ('cond_v_pre = cond_v_logits_p[:, k:k + 1, :]','cond_v_pre = None',1),
        ('st["next_pre_append_tokens"] = sampled.tolist()',
         'tokens = sampled.tolist()\n        st["next_pre_append_tokens"] = tokens',1),
        ('record_sample_summary(st, p["parent_id"], next_diag_idx, sampled)',
         'record_sample_summary(st, p["parent_id"], next_diag_idx, tokens)',1),
        ('"tokens": sampled.tolist(),','"tokens": tokens,',1),
    ]
    if level=='graph':
        replacements.extend([
            ('prev_h_logits_p = ext.horizontal_head(prev_h_packed)   # (2, sum_N, V)','prev_h_logits_p = None',1),
            ('prev_v_logits_p = ext.vertical_head(prev_v_packed)','prev_v_logits_p = None',1),
            ('h_prev_pre = prev_h_logits_p[:, offset:offset + n, :]','h_prev_pre = None',1),
            ('v_prev_pre = prev_v_logits_p[:, offset:offset + n, :]','v_prev_pre = None',1),
        ])
    # Do not fold host-copy dedup into heads-only: keep a separate causal stage.
    if level=='heads':replacements=replacements[:4]
    rewrite(runtime,'_step_all_parents_packed',replacements)
    def sample_visual(step_logits,state,dump_ctx=None):
        if state['cfg_scale']!=1 or state['temperature']!=0 or step_logits.shape[0]!=1:
            raise ValueError('One greedy CFG1 branch required')
        if dump_ctx is not None:raise ValueError('Logits dumping not supported by this experiment')
        if level=='graph':
            if step_logits is not experiment.last_logits:raise RuntimeError('Stale graph output')
            return experiment.last_sample
        return step_logits[0].argmax(dim=-1)+experiment.offset
    runtime.sample_diagonal_logits=sample_visual
    return experiment
