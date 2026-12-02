"""Checkpoint IO for the workspace's object-storage filesystem."""
import os
import io
import json
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _write_hf_shard(path, tensors, metadata):
    from safetensors.torch import save
    payload = save(tensors, metadata=metadata)
    # Close the file before publication. save_file() renames an open temporary
    # file and has produced zero-filled files on this workspace's mount.
    with BoundedWriteFile(path) as stream:
        stream.write(payload)
    header_size = struct.unpack_from('<Q', payload)[0] + 8
    with PreadFile(path) as stream:
        if path.stat().st_size != len(payload) or stream.read(header_size) != payload[:header_size]:
            raise OSError('HF shard size/header readback differs from serialized snapshot: ' + str(path))
        view = memoryview(payload)
        for offset in (header_size, (len(payload) + header_size) // 2, max(header_size, len(payload) - 64)):
            count = min(64, len(payload) - offset)
            stream.seek(offset)
            if stream.read(count) != view[offset:offset+count]:
                raise OSError('HF shard payload readback differs from serialized snapshot: ' + str(path))


def save_safetensors_file(tensors, path, *, metadata=None):
    """Write and verify serialized bytes before publishing an object-store file."""
    _write_hf_shard(Path(path), tensors, metadata)


class HFShardWriter:
    """Bound CPU snapshots and serialized buffers while consuming tensor order.

    The schema consists of meta tensors in producer order. Each submitted shard
    owns its independent CPU tensor copies until its closed-file readback passes.
    At most ``workers`` submitted shards plus the current shard are retained.
    """
    def __init__(self, schema, directory, *, max_shard_size='5GB', workers=2):
        from huggingface_hub.serialization._base import parse_size_to_int
        if workers < 1:
            raise ValueError('HF writer workers must be positive')
        self.directory = Path(directory)
        limit = parse_size_to_int(max_shard_size) if isinstance(max_shard_size, str) else max_shard_size
        if not schema or limit <= 0:
            raise ValueError('HF stream requires a nonempty model and a positive shard size')
        groups, current, current_bytes = [], [], 0
        total_bytes = 0
        for name, tensor in schema.items():
            size = tensor.numel() * tensor.element_size()
            total_bytes += size
            if current and current_bytes + size > limit:
                groups.append(current)
                current, current_bytes = [], 0
            current.append(name)
            current_bytes += size
            if current_bytes >= limit:
                groups.append(current)
                current, current_bytes = [], 0
        if current:
            groups.append(current)
        self.weight_map = {}
        for index, names in enumerate(groups, 1):
            filename = ('model.safetensors' if len(groups) == 1 else
                        f'model-{index:05d}-of-{len(groups):05d}.safetensors')
            self.weight_map.update((name, filename) for name in names)
        self.metadata = {'total_size': total_bytes}
        self.is_sharded = len(groups) > 1
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.pending = []
        self.current = {}
        self.filename = None
        self.peak_pending_shards = 0

    def __enter__(self):
        return self

    def _flush(self):
        if not self.current:
            return
        while len(self.pending) >= self.workers:
            self.pending.pop(0).result()
        batch, self.current = self.current, {}
        self.pending.append(self.executor.submit(
            _write_hf_shard, self.directory / self.filename, batch, {'format': 'pt'}))
        self.peak_pending_shards = max(self.peak_pending_shards, len(self.pending))

    def add(self, name, tensor):
        """Accept the next independent contiguous CPU copy in schema order."""
        filename = self.weight_map[name]
        if self.filename is not None and filename != self.filename:
            self._flush()
        self.filename = filename
        self.current[name] = tensor

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self._flush()
                for future in self.pending:
                    future.result()
                if self.is_sharded:
                    index = {'metadata': self.metadata, 'weight_map': self.weight_map}
                    (self.directory / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2) + '\n')
        finally:
            for future in self.pending:
                future.cancel()
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.pending.clear()
            self.current.clear()


def save_hf_shards(state_dict, directory, *, max_shard_size, workers=4):
    """Write independent HF shards concurrently from the immutable CPU snapshot.

    Callers own a fresh .partial directory and publish it after this returns.
    Reuse Hugging Face's tensor normalization, shard layout and metadata.
    """
    from huggingface_hub import split_torch_state_dict_into_shards
    from huggingface_hub.serialization._torch import _clean_state_dict_for_safetensors

    directory = Path(directory)
    metadata = {}
    state = _clean_state_dict_for_safetensors(dict(state_dict), metadata,
        force_contiguous=True, shared_tensors_to_discard=None)
    shards = split_torch_state_dict_into_shards(state, max_shard_size=max_shard_size)
    file_metadata = {"format": "pt", **(metadata if not shards.is_sharded else {})}
    def write_shard(filename, names):
        # safetensors 0.8 save_file renames a still-open tempfile, which leaves
        # zero-filled files on this mount. Write official serialized bytes into
        # the caller's unpublished directory and close before it is renamed.
        _write_hf_shard(directory / filename, {name: state[name] for name in names}, file_metadata)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(write_shard, filename, names)
                   for filename, names in shards.filename_to_tensors.items()]
        try:
            for future in as_completed(pending):
                future.result()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if shards.is_sharded:
        index = {"metadata": {**shards.metadata, **metadata},
                 "weight_map": shards.tensor_to_filename}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def read_file_bytes(path, chunk_size=512 * 1024):
    """Read the declared length with bounded pread calls, without EOF probing."""
    descriptor = os.open(os.fspath(path), os.O_RDONLY)
    try:
        before = os.fstat(descriptor)
        blocks = []
        position = 0
        while position < before.st_size:
            block = os.pread(descriptor, min(chunk_size, before.st_size-position), position)
            if not block:
                raise OSError(f"Unexpected short read: {path} at {position}")
            blocks.append(block)
            position += len(block)
        after = os.fstat(descriptor)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError(f"Input changed while reading: {path}")
        return b"".join(blocks)
    finally:
        os.close(descriptor)


class PreadFile(io.RawIOBase):
    """Seekable read-only stream that never asks the mount to probe EOF.

    This streams large checkpoint tensors without caching an entire rank shard.
    The checkpoint must be immutable for the lifetime of this reader.
    """

    def __init__(self, path, chunk_size=512 * 1024):
        super().__init__()
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.name = os.fspath(path)
        self._descriptor = os.open(self.name, os.O_RDONLY)
        self._size = os.fstat(self._descriptor).st_size
        self._position = 0
        self._chunk_size = chunk_size
        self._cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def fileno(self):
        self._checkClosed()
        return self._descriptor

    def tell(self):
        self._checkClosed()
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        self._checkClosed()
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError("Invalid whence")
        if position < 0:
            raise ValueError("Negative seek position")
        self._position = position
        return position

    def readinto(self, buffer):
        self._checkClosed()
        view = memoryview(buffer).cast("B")
        count = max(0, min(len(view), self._size - self._position))
        copied = 0
        while copied < count:
            # Aligned block reads avoid tiny, unaligned remote requests from
            # pickle/ZIP and reuse nearby headers without re-reading the mount.
            start = self._position // self._chunk_size * self._chunk_size
            block = self._cache.pop(start, None)
            if block is None:
                length = min(self._chunk_size, self._size-start)
                parts = []
                fetched = 0
                while fetched < length:
                    part = os.pread(self._descriptor, length-fetched, start+fetched)
                    if not part:
                        raise OSError(f"Unexpected short read: {self.name} at {start+fetched}")
                    parts.append(part)
                    fetched += len(part)
                block = b"".join(parts)
            self._cache[start] = block
            if len(self._cache) > 8:
                del self._cache[next(iter(self._cache))]
            offset = self._position-start
            length = min(count-copied, len(block)-offset)
            view[copied:copied+length] = memoryview(block)[offset:offset+length]
            copied += length
            self._position += length
        return copied

    def read(self, size=-1):
        self._checkClosed()
        remaining = max(0, self._size-self._position)
        count = remaining if size is None or size < 0 else min(size, remaining)
        value = bytearray(count)
        self.readinto(value)
        return bytes(value)

    def close(self):
        if not self.closed:
            os.close(self._descriptor)
        super().close()


def pread_checkpoint_reader(path):
    """Opt-in PyTorch DCP reader for the object-storage mount."""
    from contextlib import contextmanager
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.filesystem import FileSystem

    class PreadFileSystem(FileSystem):
        @contextmanager
        def create_stream(self, path, mode):
            if mode != "rb":
                raise ValueError(f"Checkpoint reader is read-only, got {mode}")
            with PreadFile(path) as stream:
                yield stream

    reader = FileSystemReader(path)
    reader.fs = PreadFileSystem()
    return reader


class BoundedWriteFile:
    """Pass-through binary writer that limits individual write syscalls."""

    def __init__(self, path, chunk_size=512 * 1024):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self._file = open(path, "wb", buffering=chunk_size)
        self._chunk_size = chunk_size

    def __getattr__(self, name):
        return getattr(self._file, name)

    def fileno(self):
        # DCP calls fsync(fileno()); flush Python buffers before that syscall.
        self._file.flush()
        return self._file.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self._file.__exit__(*exc)

    def write(self, value):
        view = memoryview(value).cast("B")
        position = 0
        while position < len(view):
            count = self._file.write(view[position:position+self._chunk_size])
            if not count:
                raise OSError("Checkpoint write made no progress")
            position += count
        return position


def bounded_checkpoint_writer(path, **kwargs):
    """Bound write requests and release serialized tensor copies between files."""
    from contextlib import contextmanager
    from torch.distributed.checkpoint import FileSystemWriter
    from torch.distributed.checkpoint.filesystem import FileSystem

    class BoundedWriteFileSystem(FileSystem):
        @contextmanager
        def create_stream(self, path, mode):
            if mode != "wb":
                raise ValueError(f"Checkpoint writer expected wb, got {mode}")
            with BoundedWriteFile(path) as stream:
                yield stream

    # PyTorch 2.8 retains every tensor in a file in tensor_dict even for
    # TORCH_SAVE. A rank-sized file therefore retains all CPU copies until
    # close; one tensor per file bounds that temporary storage.
    kwargs.setdefault("single_file_per_rank", False)
    writer = FileSystemWriter(path, **kwargs)
    writer.fs = BoundedWriteFileSystem()
    return writer
