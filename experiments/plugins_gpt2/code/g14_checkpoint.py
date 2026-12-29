"""Save MNLI DP-Adam at a committed step when the operator requests a pause."""
import torch

from g14_common import read_json


PAUSED_EXIT = 75
CHECKPOINT = 'checkpoint.pt'


def supports_pause(row):
    return row['task'] == 'MNLI' and row['method'] == 'adam' and row['stage'] in ('formal', 'smoke')


def checkpoint_ready(row, out):
    return (supports_pause(row) and (out / CHECKPOINT).is_file()
            and read_json(out / 'metadata.json')['status'] == 'paused')


def save_checkpoint(out, trainer, training_seconds, peak_allocated_gib):
    snapshot = dict(step=trainer.steps_done, theta=trainer.m.theta, adam=trainer.state,
                    training_seconds=training_seconds, peak_allocated_gib=peak_allocated_gib)
    temporary = out / 'checkpoint.tmp'
    torch.save(snapshot, temporary)
    temporary.replace(out / CHECKPOINT)


@torch.no_grad()
def restore_checkpoint(trainer, snapshot):
    step = snapshot['step']
    if trainer.m.theta.keys() != snapshot['theta'].keys() or trainer.state.keys() != snapshot['adam'].keys():
        raise ValueError('Checkpoint parameter names differ from MNLI DP-Adam')
    for name, param in trainer.m.theta.items():
        saved = snapshot['adam'][name]
        if saved['count'] != step:
            raise ValueError(f'{name}: Adam counter differs from checkpoint step')
        state = trainer.state[name]
        for dst, src in ((param, snapshot['theta'][name]), (state['m'], saved['m']), (state['v'], saved['v'])):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise ValueError(f'{name}: checkpoint tensor shape or dtype differs')
            dst.copy_(src)
        state['count'] = step
    trainer.steps_done = step
