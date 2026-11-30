"""Run the archived nominal cases with terminal-60s/20cm scoring and resumable results."""
from pathlib import Path
import argparse,json,math,statistics,subprocess
R=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='outputs/nominal');a=p.parse_args()
    out=(R/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((R/'sim/cases.json').read_text());results=[]
    for case in cases:
        f=out/(case['id']+'_ours')/'result.json'
        if not f.exists():subprocess.run(['bash',str(R/'run.sh'),'--case',case['id'],'--output',str(out)],check=True)
        result=json.loads(f.read_text())
        if result.get('controller_revision')!='paper-v26' or result.get('actual_horizon_setting_seconds')!=60:
            raise RuntimeError('Incompatible saved result: '+str(f))
        if result.get('case')!=case['id'] or result.get('target_m')!=case['target_box_m']:
            raise RuntimeError('Saved result has a different scene/goal: '+str(f))
        results.append(result)
        groups=[]
        for batch in range(3):
            group=[r for r in results if r['case'].startswith(f'run{batch}_')]
            groups.append({'batch':batch,'completed':len(group),'successes':sum(r['success_terminal20'] for r in group),
                'success_rate_pct':100*sum(r['success_terminal20'] for r in group)/len(group) if group else None})
        rates=[g['success_rate_pct'] for g in groups if g['completed']==100]
        report={'criterion':'60s terminal 3D error < 0.20 m','completed':len(results),
                'successes':sum(r['success_terminal20'] for r in results),'batches':groups,
                'completed_batch_mean_pct':statistics.mean(rates) if rates else None,
                'completed_batch_std_pp':statistics.stdev(rates) if len(rates)>1 else None}
        tmp=out/'live_summary.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/'live_summary.json')
        print(json.dumps(report),flush=True)
if __name__=='__main__':main()
