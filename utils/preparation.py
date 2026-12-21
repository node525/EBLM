"""Real EBLM features with baseline-specific auxiliary views and raw metadata."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn
from loguru import logger
from utils.data import FeatureDataset, read_json, make_windows
from utils.features import FrozenBackbones
from utils.backbones import clean_backbone_text


def participants(corpus, row, max_nodes):
    key, _, label = row
    path = corpus.sources[key]
    if corpus.name == 'pheme':
        raw = [read_json(path / 'source-tweet' / f'{key}.json')]
        raw += [read_json(p) for p in sorted((path / 'reactions').glob('*.json'))]
        users = [str(r.get('user', {}).get('id_str') or r.get('user', {}).get('id') or '') for r in raw]
    else:
        folder = 'rumor-repost' if label else 'non-rumor-repost'
        raw = read_json(corpus.root / 'weibocontentwithimage' / folder / path.name)
        users = [str(r.get('uid') or '') for r in raw]
    # Missing source IDs are omitted, never replaced with a shared fake user.
    return sorted(set(u for u in users if u))


class BaselineBackbones(FrozenBackbones):
    @torch.no_grad()
    def extras(self, thread):
        text = thread['texts'][0]
        batch = self.tokenizer([text], padding='max_length', truncation=True,
                               max_length=self.max_length, return_tensors='pt', return_special_tokens_mask=True)
        special = batch.pop('special_tokens_mask')
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            encoded = self.text(**{k: v.to(self.device) for k, v in batch.items()}, output_hidden_states=True)
        # Three nonoverlapping BERT hierarchy groups, four layers in each.
        hierarchy = torch.stack([torch.stack(encoded.hidden_states[1 + i * 4:5 + i * 4]).sum(0)[0]
                                 for i in range(3)]).cpu().half()
        result = {'hierarchy': hierarchy, 'input_ids': batch['input_ids'][0],
                  'source_mask': (batch['attention_mask'].bool() & ~special.bool())[0]}
        # DCT is computed on actual grayscale pixels, independently of SigLIP.
        pixels = np.zeros((224, 224), dtype=np.float32)
        rgb = np.zeros((224, 224, 3), dtype=np.float32)
        if thread['image']:
            with Image.open(thread['image']) as handle:
                pixels = np.asarray(handle.convert('L').resize((224, 224)), dtype=np.float32) / 255.
                rgb = np.asarray(handle.convert('RGB').resize((224, 224)), dtype=np.float32) / 255.
        blocks = pixels.reshape(28, 8, 28, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
        frequency = dctn(blocks, axes=(-2, -1), norm='ortho').reshape(-1, 64).T
        # MCAN uses 64 frequency channels and a fixed 250-block sequence.
        indices = np.linspace(0, frequency.shape[-1] - 1, 250).astype(int)
        result['dct'] = torch.from_numpy(frequency[:, indices].copy())
        result['pixels'] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()
        sentences = [t.strip() for t in re.split(r'(?<=[.!?。！？])\s*', text) if t.strip()] or ['']
        sentence_features = self.encode(dict(thread, texts=sentences, image=None))
        offsets = sentence_features['token_offsets'].tolist()
        tokens = sentence_features['tokens']
        masks = sentence_features['token_mask']
        result['sentences'] = [tokens[b:e][masks[b:e]] if masks[b:e].any() else tokens[b:b+1]
                               for b, e in zip(offsets[:-1], offsets[1:])]
        return result


def prepare(args, corpus, device):
    settings = {k: getattr(args, k) for k in ('dataset', 'max_length', 'max_nodes', 'text_pooling')}
    settings.update(version=2, split_hashes=corpus.split_hashes, backbone_precision='bfloat16' if device.type == 'cuda' else 'float32')
    for name in ('text_backbone', 'image_backbone'):
        path = Path(getattr(args, name)).resolve()
        weight = path / 'model.safetensors'
        settings[name] = [str(path), hashlib.sha256((path / 'config.json').read_bytes()).hexdigest(),
                          weight.stat().st_size, weight.stat().st_mtime_ns]
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(args.processed_dir) / args.dataset / signature
    directory.mkdir(parents=True, exist_ok=True)
    rows = {s: r[:args.limit] if args.limit else r for s, r in corpus.splits.items()}
    pending = [r for split in rows.values() for r in split if args.rebuild_cache or not (directory / f'{r[0]}.pt').exists()]
    if pending:
        encoder = BaselineBackbones(args.text_backbone, args.image_backbone, device, args.max_length,
                                    args.feature_batch_size, args.text_pooling)
        for index, row in enumerate(pending, 1):
            thread = corpus.load(row, args.max_nodes)
            features = encoder.encode(thread)
            features.update(encoder.extras(thread))
            sample = dict(id=thread['id'], label=thread['label'], parents=torch.tensor(thread['parents']),
                          times=torch.tensor(thread['times']), users=participants(corpus, row, args.max_nodes),
                          windows=make_windows(thread['times'], thread['parents'], thread['depths']), **features)
            torch.save(sample, directory / f'{row[0]}.pt')
            logger.info('Real backbone features {}/{} | {} | nodes={} image={}', index, len(pending), row[0], len(thread['texts']), bool(thread['image']))
        del encoder
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    (directory / 'manifest.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    return rows, directory


def social_graph(datasets, corpus):
    """Unlabeled transductive post-user graph, matching GLAN's global setting."""
    # Supplied post-user relations are the same baseline graph metadata that
    # accompanies the fixed split files; do not reconstruct identity from names.
    mapping_path = corpus.root / f'{corpus.name}_files' / 'user_tweet.json'
    supplied = read_json(mapping_path)
    post_users = {}
    for user, posts in supplied.items():
        for post in posts:
            post_users.setdefault(str(post), []).append(str(user))
    samples = []
    for dataset in datasets.values():
        for i in range(len(dataset)):
            sample = dataset[i]
            samples.append(dict(id=sample['id'], text_global=sample['text_global'][:1].float(),
                                users=post_users.get(sample['id'], [])))
    post_ids = {s['id']: i for i, s in enumerate(samples)}
    user_ids = {u: i + len(samples) for i, u in enumerate(sorted({u for s in samples for u in s['users']}))}
    edges = []
    x = torch.zeros(len(post_ids) + len(user_ids), samples[0]['text_global'].shape[-1])
    counts = torch.zeros(len(x), 1)
    for sample in samples:
        i = post_ids[sample['id']]
        x[i] = sample['text_global'][0].float()
        for user in sample['users']:
            j = user_ids[user]
            edges.extend([(i, j), (j, i)])
            x[j] += x[i]
            counts[j] += 1
    x[len(samples):] /= counts[len(samples):].clamp_min(1)
    edge_index = torch.tensor(edges, dtype=torch.long).T if edges else torch.empty(2, 0, dtype=torch.long)
    return dict(x=x, edge_index=edge_index, post_ids=post_ids)
