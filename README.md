# lerobot_dataset_goosefs

External [GooseFS](https://cloud.tencent.com/product/goosefs) storage backend plugin and `fsspec` integration for [LeRobot](https://github.com/huggingface/lerobot) datasets.

Built to conform to:

- **LeRobot third-party storage backend discovery ([PR #4576](https://github.com/huggingface/lerobot/pull/4576))**: installs as `lerobot_dataset_goosefs` and registers `"goosefs"` automatically via `lerobot.datasets.storage.register_dataset_reader`.
- **`fsspec` protocol entry points (`[project.entry-points."fsspec.specs"]`)**: registers `gfs://` and `goosefs://` automatically with `fsspec` without any manual import.

## Features

- **Zero-config plugin discovery**: after `pip install`, `LeRobotDataset(repo_id, root="gfs://...")` and `lerobot-train --dataset.root=gfs://...` automatically localize metadata and read Parquet + MP4 shards in place from GooseFS.
- **In-place map-style reads**: reads Parquet shards on demand and decodes MP4 timestamps directly over seekable GooseFS range streams (LRU-cached per `DataLoader` worker, fully picklable for `num_workers > 0`).
- **Native `fsspec` protocol**: `fsspec.core.url_to_fs("gfs://...")` and `StreamingLeRobotDataset(..., data_root="gfs://...")` resolve `GoosefsFsspecFileSystem` automatically.
- **Crash-safe writer & resume (`GoosefsDatasetWriter`)**: local staging + background `RemoteShardUploader`, atomic monotonic commit log (`meta/commits/{version:012d}.json`), `.lerobot_writing` lock fencing (`GoosefsCommitConflictError`), orphan cleanup, and automatic video shard rolling on resume.
- **Reference video mode**: index pre-existing MP4s under `video_root` (`video_mode="reference"`) without re-encoding.
- **Lock-free distributed production (`GoosefsDistributedWriter`)**: `preallocated` (zero-rewrite) and `dynamic` (remap-on-commit) modes for Ray / multiprocessing pipelines.
- **Converter CLI (`lerobot-goosefs-convert`)**: publish any local or Hugging Face Hub LeRobot v3 dataset to GooseFS with zero video re-encoding.

## Installation

```bash
pip install lerobot_dataset_goosefs
```

Optional OpenDAL backend:

```bash
pip install "lerobot_dataset_goosefs[opendal]"
```

## Quick Start

### 1. Read a GooseFS dataset with stock `LeRobotDataset` (no plugin import needed)

```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset(
    "user/my-dataset",
    root="gfs://master.example:9200/datasets/my-dataset",
    storage_options={"goosefs_auth_username": "robot"},
)
sample = dataset[0]
```

And with `lerobot-train`:

```bash
lerobot-train \
  --dataset.repo_id=user/my-dataset \
  --dataset.root=gfs://master.example:9200/datasets/my-dataset \
  --policy.type=act \
  --output_dir=outputs/train/act_goosefs
```

### 2. Stream via `fsspec` entry points

```python
import fsspec
from lerobot.datasets import StreamingLeRobotDataset

fs, path = fsspec.core.url_to_fs("gfs://master.example:9200/datasets/my-dataset")

dataset = StreamingLeRobotDataset(
    "user/my-dataset",
    root="/local/cached/meta/dir",
    data_root="gfs://master.example:9200/datasets/my-dataset",
)
```

### 3. Record and resume datasets on GooseFS

```python
from lerobot_dataset_goosefs import GoosefsDatasetWriter

writer = GoosefsDatasetWriter.create(
    repo_id="user/record-test",
    fps=30,
    features=features,
    root="gfs://master.example:9200/datasets/record-test",
)
for frame in frames:
    writer.add_frame(frame)
writer.save_episode()
writer.finalize()

# Resume later (recovers committed metadata, cleans orphans, rolls shards)
resumed = GoosefsDatasetWriter.resume(
    repo_id="user/record-test",
    root="gfs://master.example:9200/datasets/record-test",
)
```

### 4. Reference video mode (no re-encoding)

```python
from lerobot_dataset_goosefs import ExternalVideoReference, GoosefsDatasetWriter

writer = GoosefsDatasetWriter.create(
    repo_id="user/ref-test",
    fps=30,
    features=features,
    root="gfs://master.example:9200/datasets/ref-test",
    video_mode="reference",
    video_root="gfs://master.example:9200/raw-videos",
)
for frame in frames:  # state/action/task only
    writer.add_frame(frame)
writer.save_episode(
    video_refs={
        "observation.images.front": ExternalVideoReference(
            source_path="front/episode_000000.mp4",
            from_timestamp=0.0,
            to_timestamp=2.0,
        )
    }
)
writer.finalize()
```

### 5. Lock-free distributed production

```python
from lerobot_dataset_goosefs import GoosefsDistributedWriter

writer = GoosefsDistributedWriter(
    "gfs://master.example:9200/datasets/parallel",
    job_id="job-001",
)
writer.init_job(
    repo_id="user/parallel",
    fps=30,
    features=features,
    mode="preallocated",
    tasks=["Grab the black cube"],
    episode_lengths=[100, 100, 100],
)
writer.write_episode(0, frames)
# ... other workers write episodes 1, 2 ...
writer.commit()
```

### 6. Convert an existing LeRobot v3 dataset to GooseFS

```bash
lerobot-goosefs-convert \
  --root /path/to/local/v3/dataset \
  --out gfs://master.example:9200/datasets/my-dataset
```

## License

Apache-2.0
