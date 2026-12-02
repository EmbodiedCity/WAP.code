"""Rewrite verified, checkpoint-bound native runtime hooks inside one process.

The paired RoboTwin evaluation and conditional-only benchmark use this helper;
it does not import their schedulers or change the frozen runtime source files.
"""
from __future__ import annotations

import inspect
import linecache
import textwrap


def rewrite(runtime, name, replacements, *, method=False):
    owner=runtime.UNISFlashARVLLMWrapper if method else runtime
    source=textwrap.dedent(inspect.getsource(getattr(owner,name)))
    for before,after,count in replacements:
        if source.count(before)!=count:
            raise ValueError(f'Bound native runtime hook changed: {name}: {before!r}')
        source=source.replace(before,after)
    filename=f'<native-runtime-hook:{name}>'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(source,filename,'exec'),runtime.__dict__)
    if method:setattr(owner,name,runtime.__dict__[name])
