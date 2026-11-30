"""Execute all lesson cells in fresh project and standalone IPython processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'Build_Mini_AlphaZero_Step_by_Step.ipynb'


def worker(mode,write_outputs):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import nbformat
    sys.path.insert(0,str(Path.cwd()))
    notebook=json.loads(NOTEBOOK.read_text())
    shell=InteractiveShell.instance()
    count=0
    log=[]
    start=time.perf_counter()
    for index,cell in enumerate(notebook['cells']):
        if cell['cell_type']!='code':continue
        with capture_output() as captured:
            result=shell.run_cell(cell['source'],store_history=True)
        error=result.error_before_exec or result.error_in_exec
        if error:raise RuntimeError(f'Cell {index+1}: {error}\n{captured.stdout}\n{captured.stderr}')
        count+=1
        cell['execution_count']=count
        cell['outputs']=[]
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value:
                cell['outputs'].append({'output_type':'stream','name':name,'text':value})
                log.append(value)
        for output in captured.outputs:
            cell['outputs'].append({'output_type':'display_data','data':output.data,'metadata':output.metadata})
    marker='Package cross-check passed' if mode=='project' else 'Standalone notebook:'
    assert marker in '\n'.join(log)
    assert shell.user_ns['trainer'].iteration==6
    assert len(shell.user_ns['evaluation_rows'])==4
    board=shell.user_ns['notebook_game']
    board.move(4)
    assert board.state.board[4]==1 and sum(x!=0 for x in board.state.board)==2
    before=board.state
    board.inspect()
    assert board.state==before
    board.reset()
    assert board.state==board.game.initial_state()
    nbformat.validate(nbformat.from_dict(notebook))
    if write_outputs:NOTEBOOK.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    return {'mode':mode,'status':'passed','code_cells':count,
            'explanation_cells':sum(c['cell_type']=='markdown' for c in notebook['cells']),
            'svg_outputs':sum('image/svg+xml' in o.get('data',{}) for c in notebook['cells'] for o in c.get('outputs',[])),
            'widget_callbacks':'move, inspect and reset passed','schema_validation':'passed',
            'seconds':round(time.perf_counter()-start,2),'python':sys.version.split()[0],
            'execution':'Fresh IPython process; Jupyter server/kernel transport not tested'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=('project','standalone'),help=argparse.SUPPRESS)
    parser.add_argument('--write-outputs',action='store_true')
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker,args.write_outputs)));return
    records=[]
    with tempfile.TemporaryDirectory(prefix='miniaz_notebook_') as tmp:
        for mode,cwd in [('project',ROOT),('standalone',Path(tmp))]:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',mode]
            if mode=='project' and args.write_outputs:cmd.append('--write-outputs')
            result=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,timeout=600)
            if result.returncode:raise RuntimeError(f'{mode}:\n{result.stdout}\n{result.stderr}')
            report=json.loads(result.stdout.strip().splitlines()[-1])
            records.append(report)
            print(json.dumps(report),flush=True)
    (ROOT/'benchmarks/notebook_validation.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':main()
