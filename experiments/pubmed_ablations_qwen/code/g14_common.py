"""G27Q copy of dpgrape_g25_pubmed_diag_claude_20261215/code/qwen (2026-12-18): only ROOT and the run-id prefix differ. G19 Qwen constants and result validation, adapted from G17's G14 helpers."""
import hashlib, json, math, re
from pathlib import Path
import torch

if not __debug__:   # the privacy and isolation checks are asserts
    raise SystemExit('G19 code must not run with python -O')

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'dpgrape_g19_qwen_claude_20261210'
MODEL = SOURCE / 'materials/models/qwen2.5-0.5b'
EOS = 151643
TASKS = ('TGPP', 'PMC', 'SST2', 'MNLI')
CORE_METHODS = ('adam', 'lora', 'grape', 'feps')
PLUGINS = ('adam_feps', 'lora_feps', 'grape_feps')
METHODS = CORE_METHODS + PLUGINS


# Privacy contract per task, identical to the RoBERTa rows of Table 1 (same N, q, T, delta, C; sigma from the same accounting).
# PMC: PLD accounting (G13 receipts); SST2 / MNLI: Opacus RDP (G9 receipts records/accounting_G9_*).
PRIVACY = {
    'PMC': dict(N=1024, q=.25, T=256, delta=1e-5, C=.5,
                sigma={1: 15.021154046058655, 3: 5.692702765576543, 8: 2.5442207491604103}, accountant='PLD'),
    'SST2': dict(N=64005, q=1024 / 64005, T=188, delta=1 / (2 * 64005), C=.5,
                 sigma={1: 1.314393958559836, 3: .8314595889193571, 8: .5833288389582743}, accountant='RDP'),
    'MNLI': dict(N=388716, q=1024 / 64005, T=1125, delta=1 / (2 * 388716), C=10.,
                 sigma={1: 2.5673870442821025, 3: 1.1634100443487945, 8: .7514326329662675}, accountant='RDP'),
}
BETAS = (.9 ** 4, .999 ** 4)   # the project's Adam constants (all RoBERTa rows of Table 1 and Table 3), eps 1e-8, no weight decay


def read_json(p):
    return json.loads(Path(p).read_text())


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def load_model():
    from transformers import Qwen2ForCausalLM
    net = Qwen2ForCausalLM.from_pretrained(str(MODEL), local_files_only=True, torch_dtype=torch.float32, attn_implementation='eager').cuda()
    for p in net.parameters():
        p.requires_grad_(False)
    if net.lm_head.weight is not net.model.embed_tokens.weight:
        raise ValueError('Qwen input/output word embeddings must be tied')
    return net


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)


def check_run_id(rid):
    """Run IDs also name result and log paths."""
    if not re.fullmatch(r'G27Q_[A-Za-z0-9_.+-]+', rid):
        raise SystemExit(f'bad run id {rid!r}')


def config_sha(r):
    """sha256 of the full config row (sorted keys); the user's approval of a restricted run is bound to it."""
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()


PRIVACY['TGPP'] = dict(PRIVACY['PMC'])

EVAL_SIZE = {('TGPP', 'public_select'): 256, ('TGPP', 'explore_dev'): 1024, ('PMC', 'public_select'): 256, ('PMC', 'confirmation'): 1024, ('SST2', 'public_select'): 256, ('SST2', 'explore_dev'): 2000,
             ('SST2', 'glue_dev'): 872, ('MNLI', 'public_select'): 384, ('MNLI', 'explore_dev'): 2000, ('MNLI', 'glue_dev'): 9815}
EVAL_FIELDS = {'TGPP': ('document_mean_loss', 'token_accuracy', 'documents', 'target_tokens'), 'PMC': ('document_mean_loss', 'token_accuracy', 'documents', 'target_tokens'), 'SST2': ('accuracy', 'loss', 'records'),
               'MNLI': ('accuracy', 'loss', 'records')}


def valid_commits(row, events, steps):
    if len(events) != 2 * steps:
        return False
    for step, (update, commit) in enumerate(zip(events[::2], events[1::2]), 1):
        if 'event' in update or update.get('step') != step or update.get('gaussian_events') != 1:
            return False
        if commit != dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma']):
            return False
    return True


def result_ok(r, results=ROOT / 'results'):
    """True if results/<run_id> is a complete run of exactly row r:
      - config.json equals r and metrics.json says complete;
      - events.jsonl is exactly step 1, its accountant commit (same q, sigma), step 2, ..., step T, its commit, with T = the steps the
        row asks for, and metrics steps = accountant_events = T;
      - one evaluation per eval split, with every required field present and finite, EVAL_SIZE records, and the summary equal to its
        recomputation from the per-record lines (accuracy / token accuracy, document-mean loss).
    A missing events or evaluation file makes the result incomplete (False), so the queue lists it.
    Used by the queue (skip / final check) and by the learning-rate selection (score)."""
    d = results / r['run_id']
    if not (d / 'metrics.json').exists():
        return False
    files = [d / 'config.json', d / 'events.jsonl'] + [d / f'evaluation_{s}.jsonl' for s in r['eval_splits']]
    if not all(f.exists() for f in files):
        return False
    m = read_json(d / 'metrics.json'); steps = r['T'] if r['max_steps'] is None else r['max_steps']
    ev = [json.loads(line) for line in (d / 'events.jsonl').open()]
    if (read_json(d / 'config.json') != r or m['status'] != 'complete' or not valid_commits(r, ev, steps)
            or not m['steps'] == m['accountant_events'] == steps):
        return False
    if sorted(m['evaluations']) != sorted(r['eval_splits']):
        return False
    for split, e in m['evaluations'].items():
        if any(f not in e or not math.isfinite(e[f]) for f in EVAL_FIELDS[r['task']]):
            return False
        n = e['documents'] if r['task'] in ('PMC', 'TGPP') else e['records']
        rec = [json.loads(x) for x in (d / f'evaluation_{split}.jsonl').open()]
        if n != EVAL_SIZE[(r['task'], split)] or len(rec) != n:
            return False
        if r['task'] in ('PMC', 'TGPP'):
            again = (sum(x['correct'] for x in rec) / sum(x['tokens'] for x in rec), sum(x['loss'] for x in rec) / n)
            if abs(again[0] - e['token_accuracy']) > 1e-12 or abs(again[1] - e['document_mean_loss']) > 1e-9 or sum(x['tokens'] for x in rec) != e['target_tokens']:
                return False
        elif (any(x['prediction'] != max(range(len(x['logits'])), key=x['logits'].__getitem__) for x in rec)
              or abs(sum(x['prediction'] == x['label'] for x in rec) / n - e['accuracy']) > 1e-12):
            return False
    return True
