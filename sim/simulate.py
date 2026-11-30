"""Portable entry point for the frozen paper-v26 controller."""
from pathlib import Path
import argparse,inspect,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',default='run0_013',help='One of the 300 archived scene IDs')
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--goal',nargs=2,type=float,metavar=('X','Y'),help='Optional world XY goal in meters; changes the benchmark scene')
    parser.add_argument('--output',default='outputs/demo',help='Relative to repository root, or absolute')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--fps',type=int,default=25)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    a=parser.parse_args()
    if not 0<a.seconds<=600:parser.error('--seconds must be in (0, 600]')
    if not 1<=a.fps<=50:parser.error('--fps must be between 1 and 50')
    out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((Path(__file__).with_name('cases.json')).read_text())
    case=next((x for x in cases if x['id']==a.case),None)
    if case is None:parser.error('Unknown scene ID: '+a.case)
    if a.goal is not None:case['target_box_m'][:2]=a.goal
    trial=out/(case['id']+'_ours')
    if trial.exists():parser.error('Output already exists; choose a new --output directory')
    from validate_assets import verify
    verify(ROOT,full=False)
    import benchmark as b
    import trial_control
    b.torch.set_num_threads(1);b.torch.set_num_interop_threads(1)
    if not b.torch.cuda.is_available():raise RuntimeError('CUDA GPU required for the validated v26 execution path')
    b.Coordinator=trial_control.Coordinator
    p=b.FrozenDualPolicy();stack=b.load_official()
    # Cache only the compiled geometry; each trial still resets all dynamic state.
    common=b.EXP/'shared_model.mjb'
    if not common.exists():
        env=b.make_env(case,'ours');b.mujoco.mj_saveModel(env.model,str(common));del env
    # The archived evaluator used this same instrumentation around run_case.
    # These insertions record outputs and change scoring only, not control.
    code=inspect.getsource(b.run_case)
    old="    (out/'result.tmp').write_text"
    new="""    result.update(legacy_contact_score=result['success'],
        success=bool(horizon_reached and not e.numerical_failure and final_error<.20),
        success_terminal20=bool(horizon_reached and not e.numerical_failure and final_error<.20),
        scoring_rule='terminal_60s_3d_lt_0.20' if horizon==60 else 'custom_horizon_terminal_3d_lt_0.20',
        last_stage=c.stage if c else 'initialization_failed',controller_revision='paper-v26')
    np.savez_compressed(out/'trajectory.npz',qpos=np.asarray(qposes),time=np.asarray(times))
    (out/'diagnostics.json').write_text(json.dumps(rows))
    (out/'result.tmp').write_text"""
    assert code.count(old)==1
    scope=dict(b.__dict__);exec(compile(code.replace(old,new),str(b.__file__),'exec'),scope)
    result=scope['run_case'](case,'ours',p,stack,out,horizon=a.seconds)
    (out/'latest.json').write_text(json.dumps({'output':str(trial),'result':result},indent=2))
    if a.render:
        from render import render
        render(trial,fps=a.fps,width=a.width,height=a.height)
    print('OUTPUT',trial,flush=True)

if __name__=='__main__':main()
