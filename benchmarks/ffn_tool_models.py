"""Equivalent FFN-only Stories110M adapters for two public model stacks."""
import ctypes as ct
import math
import struct
from ffn_apple import native, WEIGHTS, require, mx
import torch
import torch.nn.functional as F


def llama_loss(embed,att,q,k,v,o,norm,final):
    from mlx_lm.models.llama import Model,ModelArgs
    args = ModelArgs(model_type="llama",hidden_size=768,num_hidden_layers=12,
                     intermediate_size=2048,num_attention_heads=12,num_key_value_heads=12,
                     rms_norm_eps=1e-5,vocab_size=32000,rope_traditional=True,
                     rope_theta=10000.,tie_word_embeddings=True)
    net = Model(args)
    net.model.embed_tokens.weight = embed
    net.model.norm.weight = final
    for i,layer in enumerate(net.model.layers):
        layer.input_layernorm.weight = att[i]
        layer.post_attention_layernorm.weight = norm[i]
        a = layer.self_attn
        a.q_proj.weight,a.k_proj.weight,a.v_proj.weight,a.o_proj.weight = q[i],k[i],v[i],o[i]

    def loss(params,ids):
        for i,layer in enumerate(net.model.layers):
            m = layer.mlp
            m.gate_proj.weight,m.down_proj.weight,m.up_proj.weight = params[3*i:3*i+3]
        logits = net(ids[None,:-1])[0]
        selected = mx.take_along_axis(logits,ids[1:,None],axis=1).squeeze(1)
        return mx.mean(mx.logsumexp(logits,axis=1)-selected)
    return loss


class MPS:
    """Eager torch, FP32, packed QKV and gate/up, causal SDPA and fused Adam."""
    def __init__(self):
        require(torch.backends.mps.is_available(),"MPS device unavailable")
        self.windows=[]
        for i in range(12):
            ids=(ct.c_uint16*257)()
            native.nf_tokens(i,ids)
            self.windows.append(torch.tensor(list(ids),device="mps",dtype=torch.long))
        with WEIGHTS.open("rb") as f:
            d,h,l,heads,kv,vocab,ctx=struct.unpack("<7i",f.read(28))
            require((d,h,l,heads,kv,vocab,ctx)==(768,2048,12,12,12,32000,1024),"Bad checkpoint")
            def read(*shape):
                buf=bytearray(math.prod(shape)*4)
                require(f.readinto(buf)==len(buf),"Truncated checkpoint")
                return torch.frombuffer(buf,dtype=torch.float32).reshape(*shape).to("mps")
            self.embed=read(vocab,d)
            self.att=read(l,d)
            q,k,v,self.o=[read(l,d,d) for _ in range(4)]
            self.qkv=torch.cat((q,k,v),dim=1)
            self.norm=read(l,d)
            w1,w2,w3=read(l,h,d),read(l,d,h),read(l,h,d)
            self.initial=[w for a,b,c in zip(w1,w2,w3) for w in (torch.cat((a,c)),b)]
            self.final=read(d)
        phase=torch.outer(torch.arange(256,dtype=torch.float32),10000.**(-torch.arange(32)/32.))
        self.cos=phase.cos().to("mps")
        self.sin=phase.sin().to("mps")
        torch.mps.synchronize()

    def rope(self,x):
        a,b=x[...,::2],x[...,1::2]
        return torch.stack((a*self.cos-b*self.sin,a*self.sin+b*self.cos),dim=-1).flatten(-2)

    def loss(self,params,i):
        ids=self.windows[i]
        x=F.embedding(ids[:-1],self.embed)
        for j in range(12):
            z=F.rms_norm(x,(768,),self.att[j],1e-5)
            q,k,v=F.linear(z,self.qkv[j]).view(256,3,12,64).permute(1,2,0,3).unbind(0)
            a=F.scaled_dot_product_attention(self.rope(q)[None],self.rope(k)[None],v[None],
                                              is_causal=True)
            x=x+F.linear(a.transpose(1,2).reshape(256,768),self.o[j])
            z=F.rms_norm(x,(768,),self.norm[j],1e-5)
            gate,up=F.linear(z,params[2*j]).chunk(2,dim=-1)
            x=x+F.linear(F.silu(gate)*up,params[2*j+1])
        logits=F.linear(F.rms_norm(x,(768,),self.final,1e-5),self.embed)
        return F.cross_entropy(logits,ids[1:])

    def prepare(self):
        # Fresh weights and zero moments before the clock, as for MLX.
        params=[torch.nn.Parameter(p.clone()) for p in self.initial]
        opt=torch.optim.Adam(params,lr=1e-5,betas=(0.9,0.999),eps=1e-8,fused=True)
        for p in params:
            opt.state[p]={"step":torch.zeros((),device="mps"),"exp_avg":torch.zeros_like(p),
                          "exp_avg_sq":torch.zeros_like(p)}
        return params,opt

    def run(self,state):
        params,opt=state
        pending=[]
        for i in range(12):
            opt.zero_grad(set_to_none=True)
            val=self.loss(params,i)
            val.backward()
            opt.step()
            pending.append(val.detach())
        torch.mps.synchronize()
        return params,pending

    @staticmethod
    def unpack(params):
        for w13,w2 in zip(params[::2],params[1::2]):
            a,b=w13.chunk(2)
            yield from (a,w2,b)

    def gradients(self,packed,i):
        # Copy the MLX trajectory only for the accuracy audit, never for timing.
        params=[torch.frombuffer(bytearray(memoryview(w)),dtype=torch.float32)
                .view(*w.shape).to("mps").requires_grad_() for w in packed]
        grads=torch.autograd.grad(self.loss(params,i),params)
        return [mx.array(g.cpu().numpy()) for g in self.unpack(grads)]

    def copy(self,params):
        for j,w in enumerate(self.unpack(params)):
            raw=w.detach().cpu().contiguous().numpy().tobytes()
            native.nf_copy_ffn(j,raw,len(raw))
