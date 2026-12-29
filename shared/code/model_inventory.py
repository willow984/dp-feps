"""Architecture-derived independent inventory for canonical RoBERTa MLM."""
def roberta_inventory(net):
    c=net.config
    h,v,i,l,p,t=map(int,(c.hidden_size,c.vocab_size,c.intermediate_size,c.num_hidden_layers,c.max_position_embeddings,c.type_vocab_size))
    if len(net.roberta.encoder.layer)!=l:raise RuntimeError('Layer count differs')
    if net.roberta.embeddings.word_embeddings.weight is not net.lm_head.decoder.weight or net.lm_head.bias is not net.lm_head.decoder.bias:
        raise RuntimeError('Shared vocabulary aliases broken')
    full=l*(4*h*h+2*h*i+9*h+i)+v*h+p*h+t*h+5*h+h*h+v
    grape=l*((4*h+2*i)*16+9*h+i)+v*h+p*h+t*h+5*h+h*h+v
    actual=list(net.named_parameters())
    if sum(x.numel() for _,x in actual)!=full or len(actual)!=16*l+10:raise RuntimeError('Canonical MLM inventory differs')
    for layer in net.roberta.encoder.layer:
        for name,shape in [('query',(h,h)),('key',(h,h)),('value',(h,h))]:
            if tuple(getattr(layer.attention.self,name).weight.shape)!=shape:raise RuntimeError('Attention shape differs')
        for matrix,shape in [(layer.attention.output.dense,(h,h)),(layer.intermediate.dense,(i,h)),(layer.output.dense,(h,i))]:
            if tuple(matrix.weight.shape)!=shape:raise RuntimeError('Encoder Linear shape differs')
    return dict(full_coordinates=full,grape_coordinates=grape,blocks=16*l+10,projected_blocks=6*l,
        H32_coordinates=l*(11*h+3*i)+v+3*h+32,lora_coordinates=4*l*h*8,lora_blocks=4*l)

