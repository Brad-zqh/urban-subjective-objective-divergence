"""Executed MM-GTGNNWR operators; use make_model to set actual video width."""
import numpy as np
import torch
from torch import nn

VARIANTS={"MM_no_D":"x_no_d","MM_no_video":"x_no_video","MM_video_coverage_only":"x_coverage","MM_no_2020_fill":"x_no_fill"}

def distance(xyz, n):
    space = torch.cdist(xyz[:, :2], xyz[:n, :2]) / 1000
    time = (xyz[:, 2:3] - xyz[:n, 2]).abs()
    return space, time

class Regression(nn.Module):
    def __init__(self, n, p, channels, arm):
        super().__init__()
        self.arm = arm
        self.magnitude = .05
        self.proximity = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(),
                                       nn.Dropout(.1), nn.Linear(4, 1))
        self.weight = nn.Sequential(nn.Linear(n, 64), nn.BatchNorm1d(64), nn.PReLU(),
                                    nn.Dropout(.1), nn.Linear(64, p))
        self.source_score = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        self.source_map = nn.Sequential(nn.Linear(10, 12), nn.GELU(), nn.Linear(12, 8))
        self.fusion = nn.Sequential(nn.Linear(channels*9 + 11, 32), nn.GELU(), nn.Linear(32, 24))
        self.correct = nn.Sequential(nn.Linear(24*5 + 3 + p, 48), nn.LayerNorm(48),
                                     nn.GELU(), nn.Linear(48, p))
        for branch in (self.weight, self.correct):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def output(self, x, distances, st, context, video, pairs, rel_sizes, n, anchor, fit):
        q = n if fit else len(x)
        coef = anchor[:q] if anchor.ndim == 2 else anchor.expand(q, -1)
        if self.arm != "MM_no_GTNNWR":
            ref = self.proximity(distances[:q].reshape(-1, 2)).reshape(q, n)
            logits = self.weight(ref)
            correction = self.magnitude * logits.tanh()
            coef = coef * (1 + correction)
        if self.arm != "GTNNWR":
            gate = torch.sigmoid(self.source_score(context[:, :, 10:11])) * context[:, :, 11:12]
            local = torch.cat((self.source_map(context[:, :, :10])*gate, gate),dim=2)
            z = self.fusion(torch.cat((local.flatten(1),video),dim=1))
            messages = []
            for relation in pairs.split(rel_sizes, dim=0):
                dst, sender, strength = relation[:,0].long(),relation[:,1].long(),relation[:,2:3]
                if self.arm == "MM_no_GTGNN":
                    messages.append(torch.zeros_like(z))
                    continue
                num = z.new_zeros(z.shape).index_add_(0, dst, z[sender]*strength)
                den = z.new_zeros((len(z),1)).index_add_(0, dst, strength)
                messages.append(num / den.clamp_min(1e-8))
            h = torch.cat((z, *messages, st, x),dim=1)
            coef = coef + self.magnitude * self.correct(h[:q]).tanh()
        return (x[:q]*coef).sum(1), coef

def normalized_moments(block, field, key, w, held_only):
    data, n, _ = block
    x, fit = data[field], data[field][:n].double()
    if held_only:
        x = x[n:]
    space, time = w.distance(data["xyz"], n)
    if held_only:
        space, time = space[n:], time[n:]
    width = min(n, max(x.shape[1] + 2, int(np.ceil(n * key[0]))))
    separation = torch.hypot(space, key[1] * time)
    bw = separation.kthvalue(width, dim=1).values.clamp_min(1e-6)
    weights = torch.exp(-0.5 * (separation / bw[:, None]).square())
    if not held_only:
        i = torch.arange(n, device=fit.device)
        weights[i, i] = 0
    weights /= weights.sum(1, keepdim=True)
    moments = torch.cat(((fit[:, :, None] * fit[:, None, :]).flatten(1), fit * data["y_fit"][:, None]), dim=1)
    p = fit.size(1)
    aggregated = weights @ moments
    return aggregated[:, :p*p].reshape(-1, p, p), aggregated[:, p*p:, None], x

def solve(moments, penalties):
    gram, rhs, _ = moments
    p = gram.size(-1)
    regularizer = torch.eye(p, dtype=gram.dtype, device=gram.device)
    regularizer[0, 0] = 0
    return [torch.linalg.solve(gram + a * regularizer, rhs).squeeze(-1) for a in penalties]

def prepare(block, field, key, penalty, w):
    data, n, _ = block
    x = data[field]
    st = data["xyz"].float()
    st = (st - st[:n].mean(0)) / st[:n].std(0, unbiased=False).clamp_min(1.)
    s, t = w.distance(data["xyz"], n)
    distances = torch.stack((s / s[:n].std().clamp_min(1.), t / t[:n].std().clamp_min(1.)), dim=2).float()
    solution, = solve(normalized_moments(block, field, key, w, held_only=False), (penalty,))
    assert x.is_cuda and st.is_cuda and distances.is_cuda and solution.is_cuda and solution.isfinite().all()
    return st, distances, solution.float()

def make_model(data,name,recipe,source,mm):
    if not name.startswith("MM"):raise ValueError("External baseline adapter required for this model")
    field=mm.VARIANTS.get(name,'x');x=data['native_x'] if field=='x' else data[field]
    block={k:v for k,v in data.items() if isinstance(v,torch.Tensor)};block['x']=x;block['xyz']=block['xyz'].double()
    st,dist,anchor=prepare((block,data['n'],data['relation_sizes']),'x',(.5,.5),1.,mm)
    av=data['video_auxiliary'].clone()
    if name in ['MM_no_video','MM_video_coverage_only']:
        av.zero_()
        if name=='MM_video_coverage_only':av[:,-1]=data['video_auxiliary'][:,-1]
    model=mm.Regression(data['n'],x.shape[1],data['context'].shape[1],name)
    model.fusion[0]=torch.nn.Linear(data['context'].shape[1]*9+av.shape[1],32)
    model=model.cuda();model.magnitude=recipe['magnitude'];optimizer=torch.optim.AdamW(model.parameters(),lr=recipe['lr'],weight_decay=.01)
    args=(x,dist,st,data['context'],av,data['pairs'],data['relation_sizes'],data['n'],anchor)
    def predict(ids):
        if isinstance(ids,str) and ids=='fit':return model.output(*args,fit=True)
        yp,beta=model.output(*args,fit=False);return yp[ids],beta[ids]
    return model,optimizer,predict
