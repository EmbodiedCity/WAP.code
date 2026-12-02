"""Process-local integration of official FlashAR vLLM and piecewise CUDA graphs.

Does not edit site-packages, checkpoints, or the shared inference checkout.
Each engine mode must be started in its own process.
"""
from __future__ import annotations
import common


def install(mode='eager', kv_bytes=3*2**30, *, inductor=False, single_cfg1=False):
    if mode not in ('eager','piecewise'):
        raise ValueError('Expected eager or piecewise')
    import xr_u0_flashar.vllm.runtime as runtime
    from xr_u0_flashar.vllm.model import UNISFlashARForCausalLM
    if getattr(runtime,'_small_flashar_backend_installed',False):
        raise RuntimeError('Use a fresh process for each backend configuration')
    runtime._small_flashar_backend_installed=True
    runtime._graph_audit_counts={'captures':0,'replays':0}
    if single_cfg1:
        from cfg1_backend import install_single_branch
        install_single_branch()
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.forward_context import get_forward_context
    original_graph_call=CUDAGraphWrapper.__call__
    def audited_call(self,*args,**kwargs):
        context=get_forward_context()
        if context.cudagraph_runtime_mode==self.runtime_mode:
            entry=self.concrete_cudagraph_entries.get(context.batch_descriptor)
            key='replays' if entry is not None and entry.cudagraph is not None else 'captures'
            runtime._graph_audit_counts[key]+=1
        return original_graph_call(self,*args,**kwargs)
    CUDAGraphWrapper.__call__=audited_call
    original_llm=runtime.LLM
    if mode=='piecewise':
        original_init=UNISFlashARForCausalLM.__init__
        def initialize(self,*,vllm_config,prefix=''):
            original_init(self,vllm_config=vllm_config,prefix=prefix)
            # Compilation/capture happens during LLM construction, before the
            # official worker hooks. Include the auxiliary output from the start.
            self.set_aux_hidden_state_layers((int(self.config.vertical_start_layer),))
        def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None):
            output=self.model(input_ids,positions,intermediate_tensors,inputs_embeds)
            if isinstance(output,tuple):
                final,aux=output;self.last_aux=aux;self.last_final=final;return final
            self.last_aux=None;self.last_final=output;return output
        UNISFlashARForCausalLM.__init__=initialize
        UNISFlashARForCausalLM.forward=forward
    def construct(*args,**kwargs):
        kwargs['kv_cache_memory_bytes']=kv_bytes
        if single_cfg1:
            kwargs['scheduler_cls']='cfg1_backend.SingleCFG1Scheduler'
            kwargs['additional_config']={**kwargs['additional_config'],'cfg_batch_size':1}
        if mode=='piecewise':
            kwargs['enforce_eager']=False
            kwargs['compilation_config']={
                'level':3,'cudagraph_mode':'PIECEWISE',
                # Keep the same vLLM CUDA kernels as the eager reference.
                # Inductor replaces RMSNorm/activation arithmetic by default.
                'use_inductor':inductor,'custom_ops':['all'] if not inductor else [],
                'cudagraph_capture_sizes':list(range(1,17)) if single_cfg1 else list(range(2,33,2)),
                'cudagraph_num_of_warmups':1,
            }
        return original_llm(*args,**kwargs)
    runtime.LLM=construct


def graph_statistics(llm):
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    worker=llm._wrapper.llm.llm_engine.model_executor.driver_worker.worker
    model=worker.model_runner.model
    wrappers=[]
    # Piecewise wrappers live in compiled graph callables, not necessarily in
    # nn.Module.children(). GC is for diagnostics only, outside timed generation.
    import gc
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for obj in gc.get_objects():
            try:
                if isinstance(obj,CUDAGraphWrapper):
                    wrappers.append({'runtime_mode':str(obj.runtime_mode),
                                     'entries':len(obj.concrete_cudagraph_entries)})
            except (ReferenceError,AttributeError):pass
    cfg=worker.model_runner.vllm_config.compilation_config
    from xr_u0_flashar.vllm import runtime
    return {'configured_mode':str(cfg.cudagraph_mode),'compilation_level':cfg.level,'use_inductor':cfg.use_inductor,
            'capture_replay_counts':dict(runtime._graph_audit_counts),'wrappers':wrappers,
            'compiled_backbone_class':type(model.model).__name__}
