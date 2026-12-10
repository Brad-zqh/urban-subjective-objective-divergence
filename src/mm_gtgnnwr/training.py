"""Exact finite-checkpoint training loop used for the study MM arms."""
import gc,time
from types import SimpleNamespace
import numpy as np
import torch
from . import model
w=SimpleNamespace(make_model=model.make_model,MM_MODELS=["MM","MM_no_GTGNN","MM_no_GTNNWR","MM_no_D","MM_no_video","MM_video_coverage_only","MM_no_2020_fill"])

def train(data,name,recipe,epochs,source,mm_source,seed,tuning):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
    model,opt,predict=w.make_model(data,name,recipe,source,mm_source);n=data['n'];logs=[];best=float('inf');best_epoch=0;checked=False;steps=0
    generator=torch.Generator().manual_seed(seed);start=time.perf_counter();stopped=None
    def state():return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    def evaluate():
        model.eval();pred=[];coef=[]
        with torch.no_grad():
            for begin in range(n,len(data['full_x']),256):
                yp,beta=predict(slice(begin,begin+256));pred.append(yp.cpu().numpy());coef.append(beta.cpu().numpy())
        return np.concatenate(pred),np.concatenate(coef)
    initial,_=evaluate();assert np.isfinite(initial).all(),'Initial prediction invalid; stop for review.'
    safe=state();safe_epoch=0;best_state=safe
    if tuning:best=float(np.sqrt(np.mean((initial-data['y_valid'])**2)));assert np.isfinite(best)
    for epoch in range(1,epochs+1):
        model.train();loss_sum=torch.zeros((),device='cuda',dtype=torch.float64)
        if name in w.MM_MODELS:batches=['fit']
        else:batches=[torch.tensor(a,device='cuda') for a in np.array_split(torch.randperm(n,generator=generator).numpy(),max(1,int(np.ceil(n/128))))]
        for batch_index,ids in enumerate(batches):
            opt.zero_grad(set_to_none=True);yp,_=predict(ids);y=data['y_fit'] if isinstance(ids,str) else data['y_fit'][ids]
            loss=((yp-y)/10).square().mean();assert loss.is_cuda;loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            assert all(p.is_cuda for p in model.parameters()) and grads and all(g.is_cuda for g in grads);checked=True
            finite=torch.cat([loss.detach().reshape(1),*[g.detach().reshape(-1) for g in grads]]).isfinite().all()
            if not bool(finite):
                stopped=dict(reason='nonfinite_loss_or_gradient',attempted_epoch=epoch,batch_index=batch_index,optimizer_step_refused=True);break
            opt.step();steps+=1;loss_sum.add_(loss.detach().double()*(n if isinstance(ids,str) else len(ids)))
        if stopped:break
        if epoch%8==0 or epoch==epochs:
            yp,_=evaluate();snapshot=state()
            if not np.isfinite(yp).all() or not all(torch.isfinite(v).all() for v in snapshot.values()):
                stopped=dict(reason='nonfinite_scheduled_checkpoint',attempted_epoch=epoch);break
            safe=snapshot;safe_epoch=epoch
            if tuning:
                rmse=float(np.sqrt(np.mean((yp-data['y_valid'])**2)));assert np.isfinite(rmse)
                logs.append(dict(epoch=epoch,train_mse_scaled=float(loss_sum)/n,inner_rmse_pp=rmse))
                if rmse<best-1e-4:best=rmse;best_epoch=epoch;best_state=snapshot
                if epoch>=64 and epoch-best_epoch>=64:break
    if tuning:model.load_state_dict(best_state);actual=best_epoch
    elif stopped:model.load_state_dict(safe);actual=safe_epoch
    else:actual=epochs
    yp,beta=evaluate();assert np.isfinite(yp).all() and np.isfinite(beta).all();torch.cuda.synchronize()
    result=dict(seed=seed,epochs_run=epoch if epochs else 0,best_epoch=actual,actual_checkpoint_epoch=actual,nominal_epoch_budget=epochs,
        best_inner_rmse=best if tuning else None,seconds=time.perf_counter()-start,logs=logs,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),all_training_devices_cuda=checked,completed_optimizer_steps=steps,
        cap_active=bool(tuning and not stopped and epoch==epochs and best_epoch>epochs-64) if epochs else False,recipe=recipe,
        numerical_stop=stopped,checkpoint_policy='v5: inner minimum validation loss; refit latest finite scheduled epoch upon divergence.',
        outer_targets_opened=False,performance_backend='Combined per-batch CUDA finite reduction; exact parity when no numerical stop')
    cpu=state();del model,opt,predict,best_state,safe;gc.collect();torch.cuda.empty_cache()
    return result,yp,beta,cpu
