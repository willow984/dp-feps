"""Model, data, objective and carrier dispatch per unit (RoBERTa-large reuses the audited RoBERTa code)."""
from settings import model as roberta_model
import phase16_tasks
import phase21_bert as bert
from phase19_engine import RankCarrier


def is_bert(model_name):
    return model_name == 'bert-base-uncased'


def load(model_name, seed):
    return bert.load(seed) if is_bert(model_name) else roberta_model(seed, model_name=model_name)


def data(model_name, split):
    return bert.data(split) if is_bert(model_name) else phase16_tasks.data('PM', model_name, split)


def relative_data(model_name, split):
    return bert.relative_data(split) if is_bert(model_name) else phase16_tasks.relative_data('PM', model_name, split)


def loss_fn(model_name):
    return bert.loss_fn if is_bert(model_name) else phase16_tasks.loss_fn('PM')


def logits(model_name, net, record):
    return bert.logits(net, record) if is_bert(model_name) else phase16_tasks.logits(net, record, 'PM')


def evaluate(model_name, net, rows, path):
    return bert.evaluate(net, rows, path=path) if is_bert(model_name) else phase16_tasks.evaluate(net, rows, 'PM', path)


def carrier_class(model_name):
    return bert.BertRankCarrier if is_bert(model_name) else RankCarrier


def word_weight(model_name, net):
    return net.bert.embeddings.word_embeddings.weight if is_bert(model_name) else net.roberta.embeddings.word_embeddings.weight
