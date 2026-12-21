"""Read the supplied splits and build causal propagation prefixes."""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import Dataset


LABELS = {"non-rumor": 0, "false": 1, "rumor": 1, "true": 1}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_timestamp(value):
    return float(value) if isinstance(value, (int, float)) or str(value).isdigit() else parsedate_to_datetime(value).timestamp()


def reply_timestamp(value, source_time):
    tz = timezone(timedelta(hours=8))
    if len(value) == 19:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz).timestamp()
    # 32 original Weibo records omit the year and seconds. Use the source year,
    # rolling over only when the month/day precedes the source (minute precision).
    year = datetime.fromtimestamp(source_time, tz).year
    date = datetime.strptime(f"{year} {value}", "%Y %m月%d日 %H:%M").replace(tzinfo=tz)
    if date.timestamp() < source_time - 60:
        date = date.replace(year=year + 1)
    return date.timestamp()


class Corpus:
    def __init__(self, root, name):
        self.root, self.name = Path(root) / name, name
        self.splits = {}
        self.split_hashes = {}
        for split in ("train", "dev", "test"):
            path = self.root / f"{name}_files" / f"{name}.{split}"
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                key, text_label = line.split("\t", 1)
                text, label = text_label.rsplit("\t", 1)
                rows.append((key, text, LABELS[label]))
            self.splits[split] = rows
            self.split_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        ids = [key for rows in self.splits.values() for key, _, _ in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("The supplied splits contain duplicate or overlapping source IDs")
        if name == "pheme":
            self.sources = {p.name: p for group in ("non_romor", "rumor")
                            for p in (self.root / "phemewithreactions" / group).iterdir()}
            csv_path = self.root / "content.csv"
            image_dir = self.root / "pheme_image" / "pheme_images_jpg"
        else:
            self.sources = {p.stem.split("_")[1]: p for p in
                            (self.root / "weibocontentwithimage" / "original-microblog").glob("*.json")}
            csv_path = self.root / "weibocontentwithimage" / "weibo_content.csv"
            image_dir = self.root / "weibo_images" / "weibo_images_all"
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            self.images = {r["mid"]: image_dir / f'{r["imgnum"]}.jpg' for r in csv.DictReader(handle)}
        logger.info("{} fixed splits: {} | SHA256={}", name,
                    {s: len(r) for s, r in self.splits.items()}, self.split_hashes)

    def load(self, row, max_nodes=0):
        key, text, label = row
        source = self.sources[key]
        if self.name == "pheme":
            root = read_json(source / "source-tweet" / f"{key}.json")
            start = parsedate_to_datetime(root["created_at"]).timestamp()
            replies = [read_json(p) for p in sorted((source / "reactions").glob("*.json"))]
            nodes = [(str(r["id"]), r.get("text", ""),
                      str(r.get("in_reply_to_status_id") or key),
                      parsedate_to_datetime(r["created_at"]).timestamp()) for r in replies]
        else:
            root = read_json(source)
            start = source_timestamp(root["time"])
            folder = "rumor-repost" if label else "non-rumor-repost"
            replies = read_json(self.root / "weibocontentwithimage" / folder / source.name)
            nodes = [(str(r["mid"]), r.get("text", ""), str(r.get("parent") or key),
                      reply_timestamp(r["date"], start))
                     for r in replies]
        nodes.sort(key=lambda n: (n[3], n[0]))
        seen = {key: 0}
        texts, parents, times, depths = [text], [0], [0.0], [0]
        repaired = 0
        for node, content, parent, timestamp in nodes:
            if node in seen:
                continue
            if max_nodes and len(texts) >= max_nodes:
                break
            # Missing or not-yet-visible parents attach to the source, never to a future node.
            repaired += int(parent not in seen)
            p = seen.get(parent, 0)
            seen[node] = len(texts)
            texts.append(content or "")
            parents.append(p)
            times.append(max(0.0, (timestamp - start) / 3600))
            depths.append(depths[p] + 1)
        image = self.images.get(key)
        return {"id": key, "label": label, "texts": texts, "parents": parents,
                "times": times, "depths": depths, "image": str(image) if image and image.exists() else None,
                "repaired_parents": repaired}


def make_windows(times, parents, depths, hours=1.0, growth=2.0):
    """Fixed, expanding boundaries (1, 3, 7, ... hours by default), including empty bins."""
    windows = []
    begin, previous, width = 1, 0.0, hours
    while begin < len(times):
        end_time = previous + width
        end = begin
        while end < len(times) and times[end] <= end_time:
            end += 1
        added = list(range(begin, end))
        prefix_depth = depths[:end]
        duration = max(times[:end])
        stats = [math.log1p(end - 1), math.log1p(max(prefix_depth)),
                 math.log1p(sum(prefix_depth) / end), math.log1p(duration)]
        structure = [math.log1p(sum(depths[i] for i in added) / len(added)) if added else 0.0,
                     math.log1p(sum(parents[i] == 0 for i in added))]
        windows.append({"begin": begin, "end": end, "time": end_time, "dt": width,
                        "stats": stats, "structure": structure})
        begin, previous, width = end, end_time, width * growth
    return windows


class FeatureDataset(Dataset):
    def __init__(self, rows, directory, pooling=None, idf_mix=.5, pool_mix=.5, image_mix=0.):
        self.ids = [row[0] for row in rows]
        self.directory = Path(directory)
        self.pooling = pooling
        self.idf_mix=idf_mix
        self.pool_mix=pool_mix
        self.image_mix=image_mix
        manifest=self.directory/'manifest.json'
        self.cached_pooling=json.loads(manifest.read_text(encoding='utf-8')).get('text_pooling','cls') if manifest.exists() else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample = torch.load(self.directory / f"{self.ids[index]}.pt", map_location="cpu", weights_only=True)
        sample.pop("text_prior", None)
        if self.image_mix:
            sample['image_global']=(1-self.image_mix)*sample['image_global'].float()+self.image_mix*sample['flipped_image_global'].float()
            sample['patches']=(1-self.image_mix)*sample['patches'].float()+self.image_mix*sample['flipped_patches'].float()
        if 'token_offsets' in sample:
            offsets=sample.pop('token_offsets').tolist()
            for name in ('tokens','token_mask'):
                sample[name]=torch.nn.utils.rnn.pad_sequence([sample[name][b:e] for b,e in zip(offsets[:-1],offsets[1:])],batch_first=True)
        if "token_indices" in sample:
            indices=sample.pop("token_indices")
            sample['token_groups']=indices
            sample["tokens"]=sample["tokens"][indices]
            sample["token_mask"]=sample["token_mask"][indices]
        cached_global = self.pooling in ('cls', 'mean', 'mean_max', 'cls_mean')
        if cached_global and self.pooling == self.cached_pooling and not (self.pooling == 'cls_mean' and self.pool_mix != .5):
            return sample
        if self.pooling == "cls":
            sample["text_global"] = sample["tokens"][:, 0]
        elif self.pooling == "cls_mean":
            if self.cached_pooling in (None,'mean'):
                mean=sample['text_global'].float()
            else:
                mask=sample['token_mask'].unsqueeze(-1)
                mean=(sample['tokens'].float()*mask).sum(1)/mask.sum(1).clamp_min(1)
            sample["text_global"] = (1-self.pool_mix)*mean+self.pool_mix*sample["tokens"][:, 0].float()
        elif self.pooling == 'mean':
            mask=sample['token_mask'].unsqueeze(-1)
            sample['text_global']=(sample['tokens'].float()*mask).sum(1)/mask.sum(1).clamp_min(1)
        elif self.pooling == 'mean_max':
            mask=sample['token_mask'].unsqueeze(-1)
            tokens=sample['tokens'].float()
            mean=(tokens*mask).sum(1)/mask.sum(1).clamp_min(1)
            maximum=tokens.masked_fill(~mask,-torch.inf).amax(1)
            maximum=maximum.masked_fill(~mask.any(1),0)
            sample['text_global']=.5*(mean+maximum)
        elif self.pooling == 'idf_cls':
            sample['text_global']=(1-self.idf_mix)*sample['text_global'].float()+self.idf_mix*sample['idf_global'].float()
        elif self.pooling == 'cls_max':
            mask=sample['token_mask'].unsqueeze(-1);tokens=sample['tokens'].float()
            mean=(tokens*mask).sum(1)/mask.sum(1).clamp_min(1)
            maximum=tokens.masked_fill(~mask,-torch.inf).amax(1).masked_fill(~mask.any(1),0)
            sample['text_global']=tokens[:,0]+self.pool_mix*(maximum-mean)
        elif self.pooling == 'cls_early':
            sample['text_global']=sample['text_global'].float()+self.pool_mix*sample['early_global'].float()
        elif self.pooling in ('reply_idf','reply_max','reply_early'):
            original=sample['text_global'].float();changed=original.clone()
            if self.pooling=='reply_idf':changed=(1-self.pool_mix)*original+self.pool_mix*sample['idf_global'].float()
            elif self.pooling=='reply_early':changed=original+self.pool_mix*sample['early_global'].float()
            else:
                mask=sample['token_mask'].unsqueeze(-1);tokens=sample['tokens'].float()
                mean=(tokens*mask).sum(1)/mask.sum(1).clamp_min(1)
                maximum=tokens.masked_fill(~mask,-torch.inf).amax(1).masked_fill(~mask.any(1),0)
                changed=original+self.pool_mix*(maximum-mean)
            changed[0]=original[0];sample['text_global']=changed
        elif self.pooling=='reply_context':
            original=sample['text_global'].float()
            changed=(1-self.pool_mix)*original+self.pool_mix*sample['context_global'].float()
            changed[0]=original[0];sample['text_global']=changed
        elif self.pooling in ('cls_late','root_late'):
            original=sample['text_global'].float();changed=(1-self.pool_mix)*original+self.pool_mix*sample['late_global'].float()
            if self.pooling=='root_late':changed[1:]=original[1:]
            sample['text_global']=changed
        return sample


def collate_threads(items):
    return items


def to_device(sample, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
