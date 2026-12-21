"""Fixed-split feature preparation, training, checkpointing and smoke verification."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from loguru import logger
from tqdm.auto import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from utils.common import set_seed, setup_logger, classification_metrics, format_metrics
from utils.data import Corpus, FeatureDataset, collate_threads, to_device
from utils.layers import ROOT, load_module
from utils.preparation import prepare, social_graph

MODELS = ('QSAN', 'EBGCN', 'GLAN', 'EANN', 'MVAE', 'SAFE', 'SpotFake', 'HMCAN', 'MCAN', 'BMR', 'MFAN', 'GINMCL')


@dataclass
class ModelConfig:
    text_dim: int = 768
    image_dim: int = 768
    hidden_dim: int = 128
    heads: int = 4
    dropout: float = .1
    events: int = 8
    vocab_size: int = 119547
    max_length: int = 128


def get_parsers(model_name, argv=None):
    p = argparse.ArgumentParser(description=f'{model_name}: EBLM split/backbone protocol')
    p.add_argument('--dataset', choices=('pheme', 'weibo'), default='pheme')
    p.add_argument('--mode', choices=('train', 'evaluate', 'prepare'), default='train')
    p.add_argument('--smoke', action='store_true', help='1 epoch, first 4 rows per fixed split, 8 nodes and 32 tokens')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data/row')
    p.add_argument('--processed-dir', type=Path, default=ROOT / 'data/processed/baselines')
    p.add_argument('--text-backbone', type=Path, default=ROOT / 'data/backbone/bert-base-multilingual-cased')
    p.add_argument('--image-backbone', type=Path, default=ROOT / 'data/backbone/siglip2-base-patch16-224')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'data/baselines' / model_name)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--max-nodes', type=int, default=0)
    p.add_argument('--text-pooling', choices=('cls', 'mean', 'cls_mean'), default='cls')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--feature-batch-size', type=int, default=16)
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='auto')
    p.add_argument('--rebuild-cache', action='store_true')
    args = p.parse_args(argv)
    if args.smoke:
        args.epochs, args.limit, args.max_nodes, args.max_length = 1, args.limit or 4, 8, 32
        args.output_dir = args.output_dir / 'smoke'
    if min(args.epochs, args.batch_size, args.hidden_dim, args.heads) < 1 or args.max_length < 5:
        p.error('Epochs, batch size and dimensions must be positive; max length >= 5')
    if args.hidden_dim % args.heads:
        p.error('hidden-dim must be divisible by heads')
    return args


def move_batch(batch, device):
    moved = [to_device(s, device) for s in batch]
    for s in moved:
        s['sentences'] = [t.to(device) for t in s['sentences']]
    return moved


def train(model, loader, optimizer, device, epoch=1):
    model.train()
    total = correct = count = 0
    components, gradient_names = {}, set()
    progress = tqdm(loader, desc=f'Train epoch {epoch}', unit='batch')
    for batch in progress:
        optimizer.zero_grad(set_to_none=True)
        result = model(move_batch(batch, device))
        if not torch.isfinite(result['loss']):
            raise FloatingPointError('Non-finite training loss')
        result['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        gradient_names.update(n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        optimizer.step()
        n = len(batch)
        total += result['loss'].item() * n
        count += n
        correct += sum(int(p == s['label']) for p, s in zip(result['logits'].argmax(-1).tolist(), batch))
        for name, loss in result['losses'].items():
            components[name] = components.get(name, 0.) + float(loss.detach()) * n
        progress.set_postfix(loss=f'{total/count:.4f}', acc=f'{correct/count:.4f}')
    if not gradient_names:
        raise AssertionError('No trainable parameter received a nonzero gradient')
    return dict(loss=total/count, accuracy=correct/count, losses={n: v/count for n, v in components.items()},
                parameters_with_gradient=sorted(gradient_names))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    records, total = [], 0.
    for batch in loader:
        result = model(move_batch(batch, device))
        if not torch.isfinite(result['loss']) or not torch.isfinite(result['logits']).all():
            raise FloatingPointError('Non-finite evaluation output')
        total += result['loss'].item() * len(batch)
        for sample, probabilities in zip(batch, result['logits'].softmax(-1).cpu().tolist()):
            records.append(dict(id=sample['id'], label=sample['label'], probabilities=probabilities,
                                prediction=int(probabilities[1] > probabilities[0])))
    y, pred = [r['label'] for r in records], [r['prediction'] for r in records]
    return dict(loss=total/len(y), weighted_f1=float(f1_score(y, pred, average='weighted', zero_division=0)),
                **classification_metrics(y, pred)), records


def save_row(path, model, dataset, epoch, split, metrics):
    row = dict(model=model, dataset=dataset, epoch=epoch, split=split,
               **{k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if not stream.tell():
            writer.writeheader()
        writer.writerow(row)


class EventDataset(torch.utils.data.Dataset):
    def __init__(self, base, event_map):
        self.base, self.event_map = base, event_map

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        sample['event'] = self.event_map.get(sample['id'], -1)
        return sample


def main(model_name, argv=None):
    args = get_parsers(model_name, argv)
    setup_logger(args.output_dir / 'log', args.dataset)
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    corpus = Corpus(args.data_dir, args.dataset)
    rows, directory = prepare(args, corpus, device)
    if args.mode == 'prepare':
        logger.info('Prepared {}', directory)
        return
    datasets = {s: FeatureDataset(r, directory) for s, r in rows.items()}
    sample = datasets['train'][0]
    checkpoint_path = args.checkpoint or args.output_dir / 'trained' / args.dataset / 'best.pt'
    config = ModelConfig(text_dim=sample['text_global'].shape[-1], image_dim=sample['image_global'].shape[-1],
                         hidden_dim=args.hidden_dim, heads=args.heads, dropout=args.dropout, max_length=args.max_length,
                         vocab_size=json.loads((args.text_backbone / 'config.json').read_text())['vocab_size'])
    context = social_graph(datasets, corpus) if model_name in ('GLAN', 'MFAN', 'GINMCL') else {}
    if model_name == 'EANN':
        # Event labels are not supplied: use label-free content clustering on TRAIN only.
        x = torch.stack([datasets['train'][i]['text_global'][0].float() for i in range(len(datasets['train']))]).numpy()
        config.events = min(8, len(x))
        if args.mode == 'evaluate':
            event_map = {}
        else:
            clusters = KMeans(n_clusters=config.events, random_state=args.seed, n_init=10).fit_predict(x)
            event_map = {r[0]: int(c) for r, c in zip(rows['train'], clusters)}
        datasets = {s: EventDataset(ds, event_map if s == 'train' else {}) for s, ds in datasets.items()}
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s == 'train' and args.mode == 'train',
                             collate_fn=collate_threads) for s, ds in datasets.items()}
    module = load_module(ROOT / model_name / 'model/model.py', f'baseline_{model_name}')
    if args.mode == 'evaluate':
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if checkpoint['split_hashes'] != corpus.split_hashes:
            raise ValueError('Checkpoint split hashes differ from the supplied EBLM splits')
        if checkpoint['feature_cache'] != str(directory):
            raise ValueError('Checkpoint features differ: use the original max-length/max-nodes/pooling/backbones')
        config = ModelConfig(**checkpoint['config'])
        context = checkpoint.get('context', context)
    set_seed(args.seed)
    model = module.Model(config, context).to(device)
    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    history = []
    if args.mode == 'train':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best = -1.
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, args.epochs + 1):
            training = train(model, loaders['train'], optimizer, device, epoch)
            dev, _ = evaluate(model, loaders['dev'], device)
            logger.info('{} {} epoch {} dev | {}', model_name, args.dataset, epoch, format_metrics(dev))
            save_row(args.output_dir / 'results.csv', model_name, args.dataset, epoch, 'dev', dev)
            history.append(dict(epoch=epoch, train=training, dev=dev))
            if dev['macro_f1'] > best:
                best = dev['macro_f1']
                checkpoint = dict(model=model.state_dict(), config=asdict(config), split_hashes=corpus.split_hashes,
                                  context=context, epoch=epoch, model_name=model_name, feature_cache=str(directory),
                                  selection_protocol='maximum dev macro-F1; test excluded from selection', smoke=args.smoke)
                torch.save(checkpoint, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    dev, _ = evaluate(model, loaders['dev'], device)
    test, predictions = evaluate(model, loaders['test'], device)
    changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach().cpu())]
    if args.mode == 'train' and not changed:
        raise AssertionError('Optimizer did not change any parameter')
    # Check serialized weights restore the same predictions in eval mode.
    restored = module.Model(config, context).to(device)
    restored.load_state_dict(checkpoint['model'])
    repeat, repeated_predictions = evaluate(restored, loaders['test'], device)
    first_probabilities = torch.tensor([r['probabilities'] for r in predictions])
    restored_probabilities = torch.tensor([r['probabilities'] for r in repeated_predictions])
    reload_error = float((first_probabilities-restored_probabilities).abs().max())
    if [r['prediction'] for r in predictions] != [r['prediction'] for r in repeated_predictions] or not torch.allclose(
            first_probabilities, restored_probabilities, atol=1e-6, rtol=1e-5):
        raise AssertionError(f'Fresh model predictions differ after checkpoint reload: max error={reload_error}')
    result = dict(model=model_name, dataset=args.dataset, smoke=args.smoke, checkpoint=str(checkpoint_path),
                  epoch=checkpoint['epoch'], split_hashes=corpus.split_hashes,
                  full_split_sizes={s: len(r) for s, r in corpus.splits.items()},
                  used_split_sizes={s: len(r) for s, r in rows.items()}, feature_cache=str(directory),
                  config=asdict(config), dev_metrics=dev, test_metrics=test, predictions=predictions,
                  parameters_changed=len(changed), checkpoint_reload_passed=True, checkpoint_reload_max_error=reload_error, history=history)
    result_path = checkpoint_path.parent / ('results.json' if args.mode == 'train' else 'evaluation.json')
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    save_row(args.output_dir / 'results.csv', model_name, args.dataset, checkpoint['epoch'], 'test', test)
    logger.info('{} {} {} | {} | result={}', model_name, args.dataset, 'SMOKE PASS' if args.smoke else 'test', format_metrics(test), result_path)
    return result
