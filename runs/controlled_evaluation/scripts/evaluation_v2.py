"""Batched scoring, feedback tuning, and one-tick command delay."""
from pathlib import Path
import sys,json,time,hashlib,argparse,datetime,gc
import numpy as np
import torch
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'src'),str(ROOT/'runs/candidate_evaluation/scripts'),str(ROOT/'runs/operator_models/src')]
import candidate_replay as legacy
from candidate_replay import (load_population,truth_pulse,next_truth,fixed_forecasts,feedback_forecasts,
    candidates,BurgersHorizonCUDA,QMAX_HEAT,project_box_slew,restrict_field,
    _schedule,_sensor_at,_image_at,_obs_for_tick,nominal_lqr_action)
from candidate_objectives import score as objective,fixed_unique_count
from batch_objective import batch_score
from tuned_linear import nominal_lqr_action as tuned_b0
from candidate_control.design import full_state_b0_action
from pdno.evaluation.closed_loop import load_controller
from pdno.training.confirmatory import _Observer
from pdno.models.encoders import load_state_with_normalizer_defaults
from pdno.training.fit import _grid
OBS_KEYS=('sensor_value','sensor_mask','sensor_age','instrument_image','image_mask','goal_coefficients','material_context','previous_applied_action','applied_action_history','image_age','image_valid')
MODEL=None
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def observation_batch(obs):
    return {k:torch.as_tensor(np.stack([o[k] for o in obs]),device='cuda') for k in OBS_KEYS}

@torch.no_grad()
def predictor_forecasts(cell,observations,states,actions,pde,materials,H,solver):
    kind=cell['predictor']
    if kind in ('B0','B0-tuned','B0-learned'):return np.zeros((len(states),actions.shape[1],H,128),np.float32)
    if kind=='RS-true':return fixed_forecasts(states,actions,pde,materials,H,solver)
    obs=observation_batch(observations)
    if kind=='RS-learned':
        x=torch.arange(256,device='cuda',dtype=torch.float32)/256 if pde=='burgers' else torch.arange(1,257,device='cuda',dtype=torch.float32)/257
        initial=MODEL.predict_initial(obs,x).cpu().numpy()
        return fixed_forecasts(initial,actions,pde,materials,H,solver)
    x,tau=_grid(pde,torch.device('cuda'))
    if H!=8:raise ValueError('Learned models are evaluated only on the original H8 horizon')
    return MODEL(obs,torch.as_tensor(actions,device='cuda'),x,tau).cpu().numpy()

def evaluate_chunk(data: dict, indices: np.ndarray, pde: str, cell: dict,
                   full384_baseline: bool = False) -> dict:
    K, H = int(cell["K"]), int(cell["H"])
    B = len(indices)
    parent_ids = data["parent_id"][indices].astype(str)
    states = data["state_true"][indices, 0].astype(np.float32).copy()
    if pde == "burgers":
        materials = np.stack([np.array([float(data["nu"][i]), -1, 1, .15, .02, .16, 1.2, 128], np.float32)
                              for i in indices])
        goals = np.zeros((B, 256), dtype=np.float32)
        qmax = 1.2
        low, high, slew = -1., 1., .15
        nudata = np.array([float(v) for v in materials[:, 0]], dtype=np.float64)
        forecast_solver = BurgersHorizonCUDA(nudata, K) if cell['predictor'].startswith('RS') else None
        plant_solver = BurgersHorizonCUDA(nudata, 1)
    else:
        materials = np.stack([np.array([float(data["kappa"][i]), float(data["decay"][i]), 0, 1, .1, .02, .16, 128], np.float32)
                              for i in indices])
        goals = data["goal"][indices].astype(np.float32)
        qmax = QMAX_HEAT
        low, high, slew = 0., 1., .10
        forecast_solver = None
        plant_solver = None
    goals_after = data.get("goal_step_field", data.get("goal"))[indices].astype(np.float32) if pde == "heat" else goals
    step_ticks = data.get("goal_step_tick", np.full(len(data["parent_id"]), -1))[indices] if pde == "heat" else np.full(B, -1)
    schedules = [_schedule(str(pid), 200, str(data.get("role", np.array(["locked_nominal"]))[idx]) == "locked_delay_dropout")
                 for pid, idx in zip(parent_ids, indices)]
    sensors = [np.zeros((200, 16), np.float32) for _ in range(B)]
    images = [[None] * 200 for _ in range(B)]
    actions_history = [[] for _ in range(B)]
    pulses = [truth_pulse(int(data["disturbance_seed"][i])) for i in indices]
    state_history = np.empty((B, 201, 256), np.float32)
    state_history[:, 0] = states
    applied_history = np.empty((B, 200, 2), np.float32)
    goal_history = np.empty((B, 200, 256), np.float32)
    choice_history = np.full((B, 200), -1, np.int16)
    unique_history = np.zeros((B, 200), np.int16)
    costs = np.zeros(B, dtype=np.float64)
    ticks = int(cell.get('ticks', 200))
    assert 1 <= ticks <= 200
    sum_sq = np.zeros(B, dtype=np.float64)
    action_change = np.zeros(B, dtype=np.float64)
    prev = np.stack([np.zeros(2, np.float32) if pde == "burgers" else np.full(2, .4, np.float32) for _ in range(B)])
    pending_proposal=prev.copy()
    requested_history=np.empty((B,ticks,2),np.float32)
    for tick in range(ticks):
        observations, nominal, candidates_by_b = [], [], []
        targets = np.where(((step_ticks >= 0) & (tick >= step_ticks))[:, None], goals_after, goals)
        for b in range(B):
            schedules_b = schedules[b]
            sensors[b][tick] = _sensor_at(states[b], pde, schedules_b["sensor_noise"][tick])
            if not schedules_b["image_drop"][tick]:
                images[b][tick] = _image_at(states[b], pde, schedules_b, tick)
            obs, previous = _obs_for_tick(actions_history[b], tick, pde, materials[b], targets[b],
                                          schedules_b, sensors[b], images[b])
            observations.append(obs)
            nominal.append(tuned_b0(obs, pde, previous,modes=cell['B0_modes'],input_weight=cell['B0_R']) if cell['predictor']=='B0-tuned' else nominal_lqr_action(obs, pde, previous))
        if cell['predictor']=='B0-learned':
            with torch.no_grad():
                x=torch.arange(256,device='cuda',dtype=torch.float32)/256 if pde=='burgers' else torch.arange(1,257,device='cuda',dtype=torch.float32)/257
                qhat=MODEL.predict_initial(observation_batch(observations),x).cpu().numpy()
            nominal=[full_state_b0_action(qhat[b],pde,materials[b],targets[b],observations[b]['previous_applied_action']) for b in range(B)]
        nominal = np.asarray(nominal, dtype=np.float32)
        for b in range(B):
            candidates_by_b.append(candidates(pde, prev[b], nominal[b], K))
        candidate_actions = np.stack(candidates_by_b)
        previous = prev.copy()
        futures = predictor_forecasts(cell, observations, states, candidate_actions, pde, materials, H, forecast_solver)
        unique_history[:, tick] = [fixed_unique_count(a) for a in candidate_actions]
        goal_score = np.zeros((B, 128), np.float32) if pde == "burgers" else np.stack(
            [restrict_field(row, "heat") for row in targets])
        candidate_costs = np.empty((B, K + int(cell["feedback_rollout"])), dtype=np.float64)
        candidate_costs[:, :K] = batch_score(futures, goal_score, candidate_actions, previous, qmax, pde, cell['score'])
        feedback_actions = None
        if cell["feedback_rollout"]:
            ff, feedback_actions = feedback_forecasts(states, nominal, pde, materials, targets, H,
                                                      previous, qmax, plant_solver)
            for b in range(B):
                candidate_costs[b, K] = objective(ff[b], goal_score[b], feedback_actions[b, 0],
                                                   previous[b], qmax, pde, mode=cell['score'],
                                                   sequence=feedback_actions[b] if cell.get('feedback_full_cost', False) else None)
        chosen = np.argmin(candidate_costs, axis=1)
        proposal = np.stack([feedback_actions[b, 0] if chosen[b] == K else candidate_actions[b, chosen[b]] for b in range(B)])
        if cell['predictor'] in ('B0','B0-tuned','B0-learned'):
            proposal = nominal.copy(); chosen[:] = K-1
        requested_history[:,tick]=proposal
        if cell.get('delay_ticks',0)==1:
            old_pending=pending_proposal.copy();pending_proposal=proposal.copy();proposal=old_pending
        elif cell.get('delay_ticks',0)!=0:raise ValueError('Only zero or one tick delay supported')
        assert np.isfinite(proposal).all()
        applied = np.stack([project_box_slew(proposal[b], previous[b], low, high, slew) for b in range(B)])
        nxt = next_truth(states, applied, pde, materials, tick, parent_ids, pulses, plant_solver)
        error = (nxt - targets).astype(np.float64)
        effort = .01 * np.sum(applied.astype(float) ** 2, axis=1)
        slew_term = .05 * np.sum((applied.astype(float) - previous.astype(float)) ** 2, axis=1)
        if pde == "burgers":
            violation = np.maximum(np.abs(nxt) - qmax, 0) ** 2
        else:
            violation = np.maximum(-nxt, 0) ** 2 + np.maximum(nxt - qmax, 0) ** 2
        costs += np.mean(error ** 2, axis=1) + effort + slew_term + 10 * np.mean(violation, axis=1)
        sum_sq += np.sum(error ** 2, axis=1)
        action_change += np.mean(np.abs(applied - previous), axis=1)
        for b in range(B):
            actions_history[b].append(applied[b].copy())
        assert np.isfinite(nxt).all(), (pde, tick, cell)
        states = nxt
        state_history[:, tick + 1] = states
        applied_history[:, tick] = applied
        goal_history[:, tick] = targets
        choice_history[:, tick] = chosen
        prev = applied
    return {
        "parent_id": parent_ids,
        "action_requested": requested_history,
        "episode_control_cost": costs,
        "tracking_rmse": np.sqrt(sum_sq / (ticks * 256)),
        "unique_candidate_count": unique_history[:, :ticks],
        "selected_candidate_index": choice_history[:, :ticks],
        "action_applied": applied_history[:, :ticks],
        "state_true": state_history[:, :ticks+1],
        "goal": goal_history[:, :ticks],
        "mean_abs_action_change": action_change / ticks,
    }

