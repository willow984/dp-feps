"""Model, data, objective dispatch per (task, model): RoBERTa (base/large) uses the audited phase-16 task code for
PM / SST2 / MNLI; BERT-base-uncased is PubMed only (phase-21 adapter)."""
from settings import model as roberta_model
import phase16_tasks
import phase21_bert as bert


def is_bert(name):
    return name == 'bert-base-uncased'


def _bert_task(task):
    if task != 'PM':
        raise ValueError('BERT-base-uncased is PubMed only')


def load(name, seed):
    return bert.load(seed) if is_bert(name) else roberta_model(seed, model_name=name)


def data(task, name, split):
    if is_bert(name):
        _bert_task(task); return bert.data(split)
    return phase16_tasks.data(task, name, split)


def relative_data(task, name, split):
    if is_bert(name):
        _bert_task(task); return bert.relative_data(split)
    return phase16_tasks.relative_data(task, name, split)


def loss_fn(task, name):
    if is_bert(name):
        _bert_task(task); return bert.loss_fn
    return phase16_tasks.loss_fn(task)


def logits(task, name, net, record):
    return bert.logits(net, record) if is_bert(name) else phase16_tasks.logits(net, record, task)


def evaluate(task, name, net, rows, path):
    return bert.evaluate(net, rows, path=path) if is_bert(name) else phase16_tasks.evaluate(net, rows, task, path)


def word_weight(name, net):
    return net.bert.embeddings.word_embeddings.weight if is_bert(name) else net.roberta.embeddings.word_embeddings.weight
