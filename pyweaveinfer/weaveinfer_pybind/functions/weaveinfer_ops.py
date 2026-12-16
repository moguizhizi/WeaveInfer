import pyweaveinfer

def embedding(inputs: pyweaveinfer.Tensor, embedding_weights:pyweaveinfer.Tensor):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.embedding(inputs, embedding_weights, output)
    return output

def rms_norm(inputs:pyweaveinfer.Tensor, weights: pyweaveinfer.Tensor, eps: float=1e-5):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.rms_norm(inputs, weights, eps, output)
    return output

def layer_norm(inputs: pyweaveinfer.Tensor,
               gamma: pyweaveinfer.Tensor,
               beta: pyweaveinfer.Tensor,
               axis:int=-1 ):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.layer_norm(inputs, gamma, beta,axis, output)
    return output

def linear(inputs: pyweaveinfer.Tensor,
           weights: pyweaveinfer.Tensor,
           bias: pyweaveinfer.Tensor=None):
    output = pyweaveinfer.Tensor()
    # print(weights)
    if not bias:
        bias = pyweaveinfer.Tensor()

    pyweaveinfer.linear(inputs, weights, bias, output)
    return output

def matmul(inputs0: pyweaveinfer.Tensor,
           inputs1: pyweaveinfer.Tensor,
           alpha: pyweaveinfer.Tensor):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.matmul(inputs0, inputs1, alpha, output)
    return output

def attention(q: pyweaveinfer.Tensor,
              k: pyweaveinfer.Tensor,
              v: pyweaveinfer.Tensor,
              mask: pyweaveinfer.Tensor,
              group: int,
              scale: float,
              attentionType:int = 0):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.attention(q, k, v, mask, group, scale, attentionType, output)
    return output

def activation(inputs: pyweaveinfer.Tensor, axis=-1, activate_type="silu"):
    assert activate_type in ("softmax", "silu", "gelu", "swiglu")
    func = getattr(pyweaveinfer, activate_type)

    output = pyweaveinfer.Tensor()
    if activate_type == "softmax":
        func(inputs, axis, output)
    else:
        func(inputs, output)
    return output

def cat_(inputs, cur_data, axis=1):
    pyweaveinfer.cat_direct(inputs, cur_data, axis)

def mul(inputs: pyweaveinfer.Tensor, v: int):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.mul(inputs, v, output)
    return output

def add(input0: pyweaveinfer.Tensor, input1: pyweaveinfer.Tensor, v:int=1.0):
    output = pyweaveinfer.Tensor()
    output = pyweaveinfer.add(input0, input1, v)
    return output

def permute(inputs: pyweaveinfer.Tensor, dims=None):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.permute(inputs, dims, output)
    # pyweaveinfer.permute_(inputs, dims)
    return output

def split(inputs: pyweaveinfer.Tensor, axis:int, start:int, end:int):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.split(inputs, axis, start, end, output)
    return output

def topk(logits:pyweaveinfer.Tensor, axis:int = 1):
    output = pyweaveinfer.Tensor()
    pyweaveinfer.topk(logits, axis, output)
    return output

def load(filepath):
    state_dict = pyweaveinfer.WeightMap()
    state_dict.load(filepath)
    return state_dict

def AttentionMask():
    pass

def AlibiMask():
    pass

def RotatePosition2D(data, pos_id, sin_data, cos_data, rotary_dim):
    return pyweaveinfer.rotateposition2D(data, pos_id, sin_data, cos_data, rotary_dim)

def NearlyRotatePosition2D(data, pos_id, sin_data, cos_data, rotary_dim):
    return pyweaveinfer.nearlyrotateposition2D(data, pos_id, sin_data, cos_data, rotary_dim)

def LlamaRotatePosition2D():
    pass

def RepeatPenalty():
    pass
