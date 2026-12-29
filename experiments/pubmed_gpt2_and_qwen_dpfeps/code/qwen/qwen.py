"""Qwen public data, geometry, fixed plans and the approved-run entry points."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata

import torch
from torch.nn import functional as F

from g14_common import (ROOT, SOURCE, MODEL, EOS, PRIVACY, METHODS, PLUGINS, read_json, dump,
                        tokenizer, load_model, config_sha, result_ok, EVAL_SIZE, check_run_id)
from g14_model import QwenDP, batch
from g14_dp import Trainer, evaluate

DG = ROOT.parent
G17 = DG / "dpgrape_g17_plugins_large_claude_20261207"
G14 = DG / "dpgrape_g14_gpt2_table1_claude_20261203"
G12 = DG / "dpgrape_g12_gpt2_pubmed_claude_20261127"
PUBLIC = ("public_basis", "public_train", "public_select", "explore_dev")
CAUSAL = ("TGPP", "PMC")
WORDS = {"SST2": (" terrible", " great"), "MNLI": (" Yes", " Maybe", " No")}
LABELS = ("entailment", "neutral", "contradiction")
RATIO = 3.16227766
CORE_LR = {
    "TGPP": (1.6e-3, 4e-3, 2.4e-3, 1e-3),
    "PMC": (2e-4, 2e-3, 7.5e-5, 2.5e-4),
    "SST2": (4e-4, 2e-3, 6e-4, 2e-3),
    "MNLI": (4e-4, 2e-3, 1.2e-3, 5e-4),
}
TAIL_LR = {
    "TGPP": (1e-4 / RATIO, 1e-3, 1e-3 / RATIO),
    "PMC": (2.5e-4, 2.5e-4, 2.5e-4),
    "SST2": (2e-3 / RATIO, 2e-4, 2e-3),
    "MNLI": (5e-4 * RATIO, 5e-4, 5e-4),
}
AUTH = ROOT / "records/authorization_g25.json"


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def public_splits(task):
    return PUBLIC[:3] if task == "PMC" else PUBLIC


def load(task, split):
    rows = read_json(SOURCE / "data" / task / f"{split}.json")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{task}/{split}: duplicate record IDs")
    if any(r["task"] != task or not 1 <= len(r["input_ids"]) <= 128 for r in rows):
        raise ValueError(f"{task}/{split}: invalid record")
    return rows


def label_ids(task):
    encoded = [tokenizer().encode(word, add_special_tokens=False) for word in WORDS[task]]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != len(encoded):
        raise ValueError(f"{task}: label words are not distinct single tokens: {encoded}")
    return [ids[0] for ids in encoded]


def causal_record(tok, task, rid, text):
    return {"task": task, "id": rid, "input_ids": [EOS] + tok.encode(text, add_special_tokens=False, truncation=True, max_length=127)}


def sst_record(tok, rid, text, label):
    suffix = tok.encode(" It was", add_special_tokens=False)
    body = tok.encode(text.strip(), add_special_tokens=False)
    return {"task": "SST2", "id": rid, "input_ids": [EOS] + body[:127-len(suffix)] + suffix,
            "label": int(label)}


def mnli_record(tok, rid, premise, hypothesis, label):
    a = tok.encode(premise.strip(), add_special_tokens=False)
    b = tok.encode(" Question: " + hypothesis.strip(), add_special_tokens=False)
    suffix = tok.encode(" Answer:", add_special_tokens=False)
    while len(a) + len(b) > 127 - len(suffix):
        (a if len(a) >= len(b) else b).pop()
    return {"task": "MNLI", "id": rid, "input_ids": [EOS] + a + b + suffix, "label": int(label)}


def pmc_texts(wanted):
    texts = {}
    source = G12 / "materials/pubmed/abstracts.jsonl"
    with source.open() as stream:
        for line in stream:
            identifier = re.search(r'"id"\s*:\s*"?(\d+)"?', line).group(1)
            if identifier in wanted:
                texts[identifier] = json.loads(line)["text"]
    if set(texts) != set(wanted):
        raise ValueError("PubMed public source records are missing")
    return texts


def tgpp_texts(rows):
    import pyarrow.parquet as pq
    source = DG / "dpgrape_g10_threshold_extension_20261113/downloads/N15"
    wanted = defaultdict(dict)
    for row in rows:
        _, identifier, shard, index = row["id"].rsplit("/", 3)
        wanted[shard][int(index)] = (identifier, row["id"])
    texts, offset = {}, 0
    for path in sorted(source.glob("tcc_*.parquet")):
        file = pq.ParquetFile(path)
        for group in range(file.num_row_groups):
            end = offset + file.metadata.row_group(group).num_rows
            entries = sorted((i, v) for i, v in wanted[path.stem].items() if offset <= i < end)
            if entries:
                table = file.read_row_group(group, columns=["identifier", "collection", "license", "language", "text"])
                for (_, (identifier, rid)), record in zip(entries, table.take([i-offset for i, _ in entries]).to_pylist()):
                    if (record["identifier"].strip(), record["collection"], record["license"], record["language"]) != (
                            identifier, "3GPP-TSG", "3GPP TDoc (free redistribution)", "English"):
                        raise ValueError(f"3GPP source mismatch: {rid}")
                    texts[rid] = " ".join(record["text"].split())
            offset = end
    if len(texts) != len(rows):
        raise ValueError("3GPP source documents are missing")
    return texts


def prepare_public():
    tok = tokenizer()
    if tok.eos_token_id != EOS:
        raise ValueError("Unexpected Qwen EOS")
    tgpp = {s: read_json(G17 / f"tgpp/data/TGPP/roberta-base/{s}.json") for s in PUBLIC}
    texts = tgpp_texts([r for rows in tgpp.values() for r in rows])
    for task in PRIVACY:
        (ROOT / "data" / task).mkdir(exist_ok=True)
    for split, rows in tgpp.items():
        dump(ROOT / f"data/TGPP/{split}.json", [causal_record(tok, "TGPP", r["id"], texts[r["id"]]) for r in rows])
    pmc = {s: read_json(G17 / f"gpt2/data/PMC/{s}.json") for s in public_splits("PMC")}
    texts = pmc_texts({r["id"] for rows in pmc.values() for r in rows})
    for split, rows in pmc.items():
        dump(ROOT / f"data/PMC/{split}.json", [causal_record(tok, "PMC", r["id"], texts[r["id"]]) for r in rows])
    for task in WORDS:
        print(task, "label IDs", label_ids(task), flush=True)
        for split in PUBLIC:
            source = read_json(G17 / f"gpt2/data/public_src/{task}/{split}.json")
            if task == "SST2":
                rows = [sst_record(tok, r["id"], r["source_text"], r["label"]) for r in source]
            else:
                rows = [mnli_record(tok, r["id"], r["premise"], r["hypothesis"], LABELS.index(r["semantic_label"])) for r in source]
            dump(ROOT / f"data/{task}/{split}.json", rows)
    for task in PRIVACY:
        for split in public_splits(task):
            rows = load(task, split)
            print(task, split, len(rows), "tokens", min(len(r["input_ids"]) for r in rows),
                  max(len(r["input_ids"]) for r in rows), flush=True)


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare_private(task, approval):
    if task not in ("PMC", "SST2", "MNLI"):
        raise ValueError("Private data task must be PMC, SST2 or MNLI")
    if approval is None or not approval.strip():
        raise ValueError("Pass the user's explicit private-data approval")
    tok = tokenizer()
    public = [r for split in public_splits(task) for r in load(task, split)]
    pub_ids = {r["id"] for r in public}
    if task == "PMC":
        for split in ("private_train", "confirmation"):
            old = read_json(G14 / f"data/PMC/{split}.json")
            texts = pmc_texts({r["id"] for r in old})
            rows = [causal_record(tok, task, r["id"], texts[r["id"]]) for r in old]
            assert not pub_ids & {r["id"] for r in rows}
            assert not {tuple(r["input_ids"]) for r in rows} & {tuple(r["input_ids"]) for r in public}
            dump(ROOT / f"data/{task}/{split}.json", rows)
    else:
        import pyarrow.parquet as pq
        raw = G17 / "gpt2/data/raw" / task.lower()
        train = pq.read_table(raw / "train-00000-of-00001.parquet").to_pylist()
        dev_file = "validation-00000-of-00001.parquet" if task == "SST2" else "validation_matched-00000-of-00001.parquet"
        dev = pq.read_table(raw / dev_file).to_pylist()
        source = [r for split in PUBLIC for r in read_json(G17 / f"gpt2/data/public_src/{task}/{split}.json")]
        rows = []
        if task == "SST2":
            pub_text = {norm(r["source_text"]) for r in source}
            for r in train:
                rid = f"SST2:train:{int(r['idx'])}"
                if rid not in pub_ids and norm(r["sentence"]) not in pub_text:
                    rows.append(sst_record(tok, rid, r["sentence"], r["label"]))
            dev_rows = [sst_record(tok, f"SST2:validation:{int(r['idx'])}", r["sentence"], r["label"]) for r in dev]
        else:
            pub_pairs = {(norm(r["premise"]), norm(r["hypothesis"])) for r in source}
            for r in train:
                rid = f"MNLI:train:{int(r['idx'])}"
                pair = norm(r["premise"]), norm(r["hypothesis"])
                if rid not in pub_ids and all(pair) and pair not in pub_pairs:
                    rows.append(mnli_record(tok, rid, r["premise"], r["hypothesis"], r["label"]))
            dev_rows = [mnli_record(tok, f"MNLI:validation_matched:{int(r['idx'])}", r["premise"], r["hypothesis"], r["label"]) for r in dev]
        assert len(rows) == PRIVACY[task]["N"] and not pub_ids & {r["id"] for r in rows}
        assert not {tuple(r["input_ids"]) for r in public} & {tuple(r["input_ids"]) for r in rows}
        dump(ROOT / f"data/{task}/private_full.json", rows)
        dump(ROOT / f"data/{task}/glue_dev.json", dev_rows)
    print(task, "private tokenization complete", time.strftime("%Y-%m-%d %H:%M:%S %Z"), flush=True)


def formulas():
    c = read_json(MODEL / "config.json")
    h, layers, v = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    ff = c["intermediate_size"]
    shapes = [(h,h), (kv,h), (kv,h), (h,h), (ff,h), (ff,h), (h,ff)]
    word = v*h
    bias = layers*(h+2*kv)
    norms = (2*layers+1)*h
    linears = layers*sum(o*i for o,i in shapes)
    full = word+bias+norms+linears
    lora = layers*8*(h+h+h+kv)
    grape = word+bias+norms+layers*16*sum(max(o,i) for o,i in shapes)
    frozen = bias+layers*sum(o+i for o,i in shapes)
    return {"adam":full, "lora":lora, "grape":grape, "frozen":frozen, "feps":frozen+32,
            "adam_feps":full-word+32, "lora_feps":lora+32, "grape_feps":grape-word+32}


def _g19_row(task, method, eps=3, *, seed, smoke=False, microbatch=1):
    p = PRIVACY[task]
    core = method.removesuffix("_feps")
    index = ("adam","lora","grape","feps").index(core)
    lr = CORE_LR[task][index]
    has_tail = method == "feps" or method in PLUGINS
    tail = None
    if method == "feps":
        tail = lr * (1. if task == "TGPP" else RATIO)
    elif method in PLUGINS:
        tail = TAIL_LR[task][("adam_feps","lora_feps","grape_feps").index(method)]
    geo = Path("data") / task / "geometry"
    scale = read_json(SOURCE / geo / "metadata.json")["scale"] if has_tail else None
    stage = "smoke" if smoke else "formal"
    rid = f"{'SMOKE' if smoke else 'G19'}_{task}_{method}_e{eps}_R{seed}"
    train = "private_train" if task == "PMC" else "private_full"
    evals = ["confirmation"] if task == "PMC" else ["public_select","glue_dev"]
    if smoke:
        train, evals = "public_train", ["public_select"]
    elif task == "TGPP":
        train, evals = "public_train", ["public_select","explore_dev"]
    return dict(run_id=rid, task=task, model="qwen2.5-0.5b", method=method, stage=stage,
                eps=eps, sigma=p["sigma"][eps], N=p["N"], q=p["q"], T=p["T"],
                delta=p["delta"], C=p["C"], seed=seed, init_seed=seed, learning_rate=lr,
                tail_learning_rate=tail, p_lr_multiplier=4. if task=="MNLI" and method=="feps" else 1.,
                tail_scale=scale, geometry_dir=str(geo) if has_tail else None,
                microbatch=microbatch, eval_batch=1, max_steps=2 if smoke else None,
                train_split=train, eval_splits=evals)


def build(config):
    setup()
    labels = label_ids(config["task"]) if config["task"] in WORDS else None
    m = QwenDP(config["method"], config["task"], config, labels)
    actual = sum(m.counts().values())
    if actual != formulas()[config["method"]]:
        raise SystemExit(f"STOP coordinate mismatch: {config['method']} code {actual} formula {formulas()[config['method']]}")
    return m


def geometry(task):
    setup()
    net = load_model()
    net.eval()
    w = net.model.embed_tokens.weight
    w.requires_grad_(True)
    labels = label_ids(task) if task in WORDS else None
    rows = load(task, "public_basis")
    if len(rows) != 64:
        raise ValueError("Geometry requires exactly 64 public records")

    def gradient(record):
        ids = torch.tensor(record["input_ids"], device=w.device)[None]
        logits = net(input_ids=ids, use_cache=False).logits[0]
        loss = F.cross_entropy(logits[:-1], ids[0,1:]) if task in CAUSAL else F.cross_entropy(
            logits[-1,labels][None], torch.tensor([record["label"]], device=w.device))
        g, = torch.autograd.grad(loss, (w,))
        return g.detach().double()

    acc = torch.zeros(w.shape, dtype=torch.float64, device=w.device)
    for record in rows:
        acc.add_(gradient(record))
    acc.div_(len(rows))
    eigenvalues, vectors = torch.linalg.eigh(acc.T @ acc)
    indexes = eigenvalues.argsort(descending=True)[:8]
    eig, right = eigenvalues[indexes], vectors[:,indexes]
    pivots = right.abs().argmax(0)
    right = right * right[pivots,torch.arange(8,device=w.device)].sign()
    q = (acc @ right / eig.sqrt()[None]).float().contiguous()
    r = right[:,:4].float().contiguous()
    errors = [float((x.double().T@x.double()-torch.eye(x.shape[1],device=w.device)).abs().max()) for x in (q,r)]
    if max(errors)>1e-5 or not bool((eig>0).all()):
        raise ValueError(f"Public geometry failed: {errors}")
    del acc
    norms = [float((q.double().T @ gradient(record) @ r.double()).norm()) for record in rows]
    q90 = float(torch.quantile(torch.tensor(norms,dtype=torch.float64),.9,interpolation="linear"))
    out = ROOT / "data" / task / "geometry"
    out.mkdir()
    torch.save(q.cpu(),out/"public_left_q8.pt")
    torch.save(r.cpu(),out/"public_right_r4.pt")
    dump(out/"metadata.json",dict(task=task,model="qwen2.5-0.5b",accessed_split="public_basis",
                                 records=64,scale=.1*PRIVACY[task]["C"]/q90,
                                 q90_tail_norm=q90,orthonormality_error=errors,top_eigenvalues=eig.tolist()))
    print(task, "geometry", errors, "scale", .1*PRIVACY[task]["C"]/q90, flush=True)


def restricted(config):
    return bool(set([config["train_split"],*config["eval_splits"]]) & {"private_full","private_train","confirmation","glue_dev"})


def approved(config):
    return AUTH.exists() and read_json(AUTH)["config_sha256"].get(config["run_id"]) == config_sha(config)


def read_plan(path):
    plan = read_json(ROOT / path)
    for config in plan["rows"]:
        if read_json(ROOT / "configs" / config["stage"] / f"{config['run_id']}.json") != config:
            raise ValueError("Plan differs from config")
    return plan["rows"]


def authorize(path, words):
    if not words.strip():
        raise ValueError("Pass the user's explicit approval")
    rows = read_plan(path)
    record = read_json(AUTH) if AUTH.exists() else {"approvals":[],"config_sha256":{}}
    for config in rows:
        record["config_sha256"][config["run_id"]] = config_sha(config)
    record["approvals"].append({"time":time.strftime("%Y-%m-%d %H:%M:%S %Z"),"plan":path,"user_words":words})
    dump(AUTH,record)


def row(candidate, seed, learning_rate, tail_scale, tail_learning_rate):
    mb = read_json(SOURCE / "records/speed.json")["PMC:feps"]["microbatch"]
    config = _g19_row("PMC", "feps", seed=seed, smoke=True, microbatch=mb)
    rid = f"G25_{candidate}_PMC_feps_lr{learning_rate}_s{tail_scale}_tlr{tail_learning_rate}_R{seed}"
    config.update(run_id=rid, candidate=candidate, learning_rate=learning_rate, tail_scale=tail_scale,
                  tail_learning_rate=tail_learning_rate, max_steps=config["T"])
    return config


def formal_row(method, eps, seed):
    lr = {"feps": 6.25e-5, "adam": 5e-5, "lora": 5e-4, "grape": 7.5e-5}[method]
    mb = read_json(SOURCE / "records/speed.json")[f"PMC:{method}"]["microbatch"]
    config = _g19_row("PMC", method, eps, seed=seed, microbatch=mb)
    config["learning_rate"] = lr
    if method == "feps":
        config.update(tail_scale=1., tail_learning_rate=lr * RATIO)
        tag = f"Q3_PMC_feps_formal_e{eps}_lr{lr}_s1_tlr{lr * RATIO}"
    else:
        tag = f"Qwen_PMC_{method}_formal_e{eps}_lr{lr}"
    config["run_id"] = f"G25_{tag}_R{seed}"
    return config


def validate(path, two_steps=False):
    return validate_row(read_json(path), two_steps)


def validate_row(config, two_steps):
    p = PRIVACY["PMC"]
    check_run_id(config["run_id"])
    assert (config["N"],config["q"],config["sigma"],config["delta"],config["C"],config["T"]) == (
        p["N"],p["q"],p["sigma"][config["eps"] if config["stage"] == "formal" else 3],p["delta"],p["C"],p["T"])
    if config["stage"] == "formal":
        expected = formal_row(config["method"], config["eps"], config["seed"])
    else:
        expected = row(config["candidate"], config["seed"], config["learning_rate"],
                       config["tail_scale"], config["tail_learning_rate"])
    if config != expected or (two_steps and config["stage"] == "formal"):
        raise ValueError(f"{config['run_id']}: inconsistent G25 config or formal two-step run")
    if two_steps:
        config.update(max_steps=2, run_id=config["run_id"] + "_2steps")
    return config


def run(path, two_steps=False):
    config = read_json(path)
    if restricted(config) and not approved(config):
        raise SystemExit(f"{config['run_id']}: G25 authorization missing or mismatched")
    config = validate_row(config, two_steps)
    task, rid = config["task"], config["run_id"]
    train = load(task,config["train_split"])
    assert len(train) == config["N"]
    if config["stage"] == "formal":
        public = [r for split in public_splits(task) for r in load(task, split)]
        assert (not {r["id"] for r in train} & {r["id"] for r in public}
                and not {tuple(r["input_ids"]) for r in train} & {tuple(r["input_ids"]) for r in public})
    evals = {s:load(task,s) for s in config["eval_splits"]}
    if any(len(records)!=EVAL_SIZE[task,split] for split,records in evals.items()):
        raise ValueError("Evaluation split sizes differ")
    out = ROOT/"results"/rid
    out.mkdir()
    dump(out/"config.json",config)
    model = build(config)
    trainer = Trainer(model,config)
    steps = config["T"] if config["max_steps"] is None else config["max_steps"]
    start = time.perf_counter()
    with (out/"events.jsonl").open("x") as stream:
        for step in range(1,steps+1):
            tick=time.perf_counter()
            info=trainer.step([train[i] for i in trainer.sample(len(train))])
            torch.cuda.synchronize()
            stream.write(json.dumps(dict(step=step,seconds=time.perf_counter()-tick,**info))+"\n")
            stream.write(json.dumps(dict(event="accountant_commit",step=step,q=config["q"],sigma=config["sigma"]))+"\n")
            stream.flush()
    seconds=time.perf_counter()-start
    evaluations={s:evaluate(model,records,config["eval_batch"],out/f"evaluation_{s}.jsonl") for s,records in evals.items()}
    dump(out/"metrics.json",dict(status="complete",run_id=rid,steps=steps,accountant_events=steps,
                                 training_seconds=seconds,mean_step_seconds=seconds/steps,
                                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                 coordinates=model.counts(),evaluations=evaluations))
    if not result_ok(config):
        raise ValueError("Result validation failed")
    print("DONE",rid,evaluations,flush=True)


def plans():
    speed=read_json(ROOT/"records/speed.json")
    for stage,task in enumerate(("TGPP","PMC","SST2","MNLI"),1):
        rows=[_g19_row(task,m,eps,seed=13,microbatch=speed[f"{task}:{m}"]["microbatch"]) for m in METHODS[:4] for eps in (1,3,8)]
        rows += [_g19_row(task,m,seed=13,microbatch=speed[f"{task}:{m}"]["microbatch"]) for m in PLUGINS]
        rows.sort(key=lambda r:(speed[f"{task}:{r['method']}"]["mean_step_seconds"],r["eps"]))
        for config in rows:
            dump(ROOT/"configs/formal"/f"{config['run_id']}.json",config)
        estimates={}
        for cards in (3,4):
            hours=[0.]*cards
            for config in rows:
                card=min(range(cards),key=lambda i:hours[i])
                hours[card]+=speed[f"{task}:{config['method']}"]["estimated_run_hours"]
            estimates[str(cards)]=max(hours)
        resources={method:{key:speed[f"{task}:{method}"][key] for key in (
            "microbatch","mean_step_seconds","estimated_run_hours","peak_process_gib","slots")}
            for method in METHODS}
        dump(ROOT/"records"/f"stage_{stage}_{task}.json",dict(stage=stage,task=task,rows=rows,
             resources=resources,estimated_hours_one_run_per_gpu=estimates,
             estimated_gpu_hours=sum(speed[f"{task}:{r['method']}"]["estimated_run_hours"] for r in rows)))
        print(task,len(rows),"formal configs",flush=True)


def queue(plan, gpus, capacity):
    rows=read_plan(plan)
    if any(restricted(r) and not approved(r) for r in rows):
        raise SystemExit("Queue contains private configurations without authorization")
    speed=read_json(ROOT/"records/speed.json")
    pending=[r for r in rows if not result_ok(r)]
    pids={"queue_pid":os.getpid(),"plan":plan,"workers":{}}
    pid_path=ROOT/"records"/f"queue_pid_{os.getpid()}.json"
    dump(pid_path,pids)
    running={}
    while pending or running:
        for rid,(process,gpu,weight,r) in list(running.items()):
            if process.poll() is not None:
                if process.returncode or not result_ok(r):
                    raise SystemExit(f"Worker failed: {r['run_id']}")
                del running[rid]
        for r in list(pending):
            loads={gpu:sum(weight for _,card,weight,_ in running.values() if card==gpu) for gpu in gpus}
            gpu=min(gpus,key=lambda card:loads[card])
            info=speed[f"{r['task']}:{r['method']}"]
            weight=info["slots"]
            if weight>capacity:
                raise ValueError(f"{r['run_id']} exceeds the queue capacity")
            if loads[gpu]+weight>capacity:
                continue
            utilization,memory=map(int,subprocess.check_output(
                ["timeout","10","nvidia-smi","-i",str(gpu),"--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],text=True).split(","))
            if (loads[gpu]==0 and utilization>20) or memory+info["peak_process_gib"]*1024>30*1024:
                continue
            with (ROOT/"logs"/f"{r['run_id']}.log").open("a") as output:
                process=subprocess.Popen([sys.executable,__file__,"run",str(ROOT/"configs/formal"/f"{r['run_id']}.json")],
                                         env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=output,stderr=subprocess.STDOUT)
            running[r["run_id"]]=process,gpu,weight,r
            pending.remove(r)
            pids["workers"][r["run_id"]]={"pid":process.pid,"gpu":gpu}
            dump(pid_path,pids)
        time.sleep(15)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("public","private","geometry","plans","run","authorize","queue"))
    parser.add_argument("args",nargs="*")
    parser.add_argument("--two-steps", action="store_true")
    parser.add_argument("--approval")
    parser.add_argument("--capacity",type=float,default=4.)
    args=parser.parse_args()
    if args.mode=="public":
        prepare_public()
    elif args.mode=="private":
        prepare_private(args.args[0],args.approval)
    elif args.mode=="geometry":
        geometry(args.args[0])
    elif args.mode=="plans":
        plans()
    elif args.mode=="run":
        run(args.args[0], args.two_steps)
    elif args.mode=="authorize":
        authorize(args.args[0]," ".join(args.args[1:]))
    else:
        queue(args.args[0],[int(x) for x in args.args[1].split(",")],args.capacity)


if __name__=="__main__":
    main()
