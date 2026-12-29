"""Adapt an existing H/R/L reference carrier to a shared trainable small A.

No original experiment module is modified. Construct the reference carrier,
call install_implicit_word_tail(carrier), then construct its carrier Adam.
"""
import types

import torch
from shared_vocabulary import projected_embedding, projected_linear

WORD = 'roberta.embeddings.word_embeddings.weight'
COORDINATES = 'tail_vocabulary_coordinates'
LEFT = 'tail_vocabulary_left_basis'
RIGHT = 'tail_vocabulary_right_basis'


def install_implicit_word_tail(carrier):
    model = carrier.model
    if hasattr(model, COORDINATES):
        raise RuntimeError('Implicit vocabulary adapter is already installed')
    blocks = [b for b in carrier.blocks if b['name'] == WORD]
    if len(blocks) != 1:
        raise RuntimeError('Expected exactly one canonical word carrier block')
    block = blocks[0]
    projector = carrier.projectors[WORD]
    if not hasattr(projector, 'left_basis') or not hasattr(projector, 'right_basis'):
        raise ValueError('Adapter requires a fixed two-axis word projector')
    embedding = model.roberta.embeddings.word_embeddings
    decoder = model.lm_head.decoder
    base = embedding.weight
    if base is not decoder.weight or model.lm_head.bias is not decoder.bias:
        raise RuntimeError('Canonical tied vocabulary or output bias was broken')
    if block['parameter'] is not base or not base.requires_grad or not block['projected']:
        raise RuntimeError('Expected an active dense reference word block')
    shape = (projector.left_basis.shape[1], projector.right_basis.shape[1])
    if tuple(block['shape']) != shape or block['end']-block['start'] != shape[0]*shape[1]:
        raise RuntimeError('Carrier slice does not match its two-axis basis')
    # Preserve the pretrained/shared weight object. Buffers move and serialize
    # with the model; one root parameter owns A for BOTH forward paths.
    model.register_buffer(LEFT, projector.left_basis.detach().to(base).clone())
    model.register_buffer(RIGHT, projector.right_basis.detach().to(base).clone())
    coordinates = torch.nn.Parameter(torch.zeros(*shape,device=base.device,dtype=base.dtype))
    model.register_parameter(COORDINATES, coordinates)
    base.requires_grad_(False)

    def embedding_forward(module, input_ids):
        return projected_embedding(input_ids,module.weight,getattr(model,LEFT),
            getattr(model,COORDINATES),getattr(model,RIGHT),padding_idx=module.padding_idx)

    def decoder_forward(module, hidden):
        return projected_linear(hidden,module.weight,getattr(model,LEFT),
            getattr(model,COORDINATES),getattr(model,RIGHT),module.bias)

    embedding.forward = types.MethodType(embedding_forward, embedding)
    decoder.forward = types.MethodType(decoder_forward, decoder)
    # The A gradient is ALREADY Q.T G R. The original carrier loop must neither
    # project it twice nor decode its Adam direction before adding to A.
    block['parameter'] = coordinates
    block['projected'] = False
    block['actual_parameter_name'] = COORDINATES
    block['projection_implemented_in_forward'] = True
    block['frozen_base_parameter_name'] = WORD
    carrier.active_blocks = [b for b in carrier.blocks if b['parameter'].requires_grad]
    carrier.active = [b['parameter'] for b in carrier.active_blocks]
    if len(carrier.active) != len({id(p) for p in carrier.active}):
        raise RuntimeError('Duplicate active canonical parameter')
    carrier.frozen_versions[WORD] = base._version
    return dict(mode='implicit shared two-axis word parameterization',
        semantic_block_name=WORD,actual_parameter_name=COORDINATES,
        coordinates_shape=list(shape),base_canonical_shared=True,
        output_bias_canonical_shared=True,base_requires_grad=False,
        changed_carrier_coordinates=False,
        checkpoint_rule='Install the same adapter/bases before loading its state dict')
